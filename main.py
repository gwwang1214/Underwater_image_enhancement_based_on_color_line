import os
import warnings

import cv2
import numpy as np
from beijingguang import beijingguang
from guidedfilter import guidedfilter
from newtchazhi import newtchazhi
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import cg
from sklearn.linear_model import RANSACRegressor

warnings.filterwarnings('ignore', category=UserWarning, module='sklearn.metrics._regression')

EPS = 1e-8

# =========================================================
# 参数区：后增强 2.0（历史最强综合版）
# =========================================================
PARAMS = {
    # -----------------------------  
    # 白平衡 / 颜色轻修正
    # -----------------------------  
    "wb_max_shift": 0.08,
    "wb_low_v": 0.08,
    "wb_high_v": 0.93,
    "wb_max_s": 0.82,

    # -----------------------------  
    # 残差颜色分支
    # -----------------------------  
    "clahe_clip": 2.5,
    "clahe_grid": (8, 8),
    "luma_clahe_gain": 0.26,
    "luma_stretch_gain": 0.16,
    "luma_local_contrast_gain": 0.10,
    "luma_detail_contrast_gain": 0.06,
    "luma_shadow_lift": 0.032,

    "chroma_gain": 0.16,
    "chroma_detail_gain": 0.070,
    "sat_gain": 0.085,
    "sat_cyan_extra": 0.055,
    "warm_r_gain": 0.032,
    "warm_b_reduce": 0.016,

    # -----------------------------  
    # 原图细节注入（Residual Branch）
    # -----------------------------  
    "detail_micro_gain": 0.11,
    "detail_meso_gain": 0.09,
    "detail_local_contrast_gain": 0.12,
    "detail_edge_gain": 0.085,
    "detail_lap_gain": 0.018,

    # -----------------------------  
    # base 锚定
    # -----------------------------  
    "preserve_base": 0.11,
    "preserve_extra": 0.18,

    # -----------------------------  
    # LAB 限幅
    # -----------------------------  
    "limit_L_flat": 5.6,
    "limit_L_edge_extra": 8.8,
    "limit_AB_flat": 4.2,
    "limit_AB_edge_extra": 6.2,

    # -----------------------------  
    # LCE 分支（UIQM / 局部对比）
    # -----------------------------  
    "lce_clip": 2.8,
    "lce_grid": (8, 8),
    "rayleigh_alpha": 0.38,
    "lce_detail_gain": 0.13,
    "lce_local_gain": 0.12,
    "lce_shadow_gain": 0.040,

    # -----------------------------  
    # 融合权重
    # -----------------------------  
    "fusion_w_global": 1.0,
    "fusion_w_local": 1.22,
    "fusion_w_exposed": 0.95,
    "fusion_levels": 5,

    # -----------------------------  
    # 最终微调
    # -----------------------------  
    "final_local_contrast_gain": 0.050,
    "final_sharp_alpha": 1.05,
    "final_sharp_beta": -0.05,
    "final_sat_touch": 0.035,

    # -----------------------------  
    # 极小保底残差
    # -----------------------------  
    "min_luma_residual": 0.0025,
}


# =========================================================
# 工具函数
# =========================================================
def clip01(x):
    return np.clip(x, 0.0, 1.0)


def normalize_percentile(x, p_low=1, p_high=99):
    x = x.astype(np.float32)
    lo = np.percentile(x, p_low)
    hi = np.percentile(x, p_high)
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo + 1e-8), 0.0, 1.0)


def safe_read(path):
    return cv2.imread(path)


def cyclic_hue_mask(h, center, radius):
    d = np.abs(h - center)
    d = np.minimum(d, 180.0 - d)
    return clip01(1.0 - d / (radius + 1e-6))


def mean_abs_diff(a, b):
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def max_abs_diff(a, b):
    return int(np.max(np.abs(a.astype(np.int16) - b.astype(np.int16))))


# =========================================================
# 轻量白平衡
# =========================================================
def mild_adaptive_white_balance(img, params):
    img_f = img.astype(np.float32) / 255.0

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    s = hsv[:, :, 1] / 255.0
    v = hsv[:, :, 2] / 255.0

    mask = (
        (v > params["wb_low_v"]) &
        (v < params["wb_high_v"]) &
        (s < params["wb_max_s"])
    )

    if np.count_nonzero(mask) < 0.03 * mask.size:
        return img.copy()

    b, g, r = cv2.split(img_f)

    mb = float(np.mean(b[mask]))
    mg = float(np.mean(g[mask]))
    mr = float(np.mean(r[mask]))

    target = (mb + mg + mr) / 3.0

    gains = np.array([
        target / (mb + 1e-6),
        target / (mg + 1e-6),
        target / (mr + 1e-6)
    ], dtype=np.float32)

    gains = np.clip(
        gains,
        1.0 - params["wb_max_shift"],
        1.0 + params["wb_max_shift"]
    )

    out = clip01(img_f * gains[None, None, :])
    return (out * 255.0).astype(np.uint8)


# =========================================================
# 区域图
# detail_conf 给细节用
# color_conf  给色彩 / UCIQE 用
# =========================================================
def get_region_maps(original, base):
    gray_o = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray_b = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    gray_o_dn = cv2.bilateralFilter(gray_o, d=7, sigmaColor=0.08, sigmaSpace=7)
    gray_b_dn = cv2.bilateralFilter(gray_b, d=7, sigmaColor=0.08, sigmaSpace=7)

    gx_o = cv2.Sobel(gray_o_dn, cv2.CV_32F, 1, 0, ksize=3)
    gy_o = cv2.Sobel(gray_o_dn, cv2.CV_32F, 0, 1, ksize=3)
    grad_o = np.sqrt(gx_o * gx_o + gy_o * gy_o)

    gx_b = cv2.Sobel(gray_b_dn, cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(gray_b_dn, cv2.CV_32F, 0, 1, ksize=3)
    grad_b = np.sqrt(gx_b * gx_b + gy_b * gy_b)

    edge_o = cv2.GaussianBlur(normalize_percentile(grad_o, 2, 98), (0, 0), 1.0)
    edge_b = cv2.GaussianBlur(normalize_percentile(grad_b, 2, 98), (0, 0), 1.0)
    edge = clip01(0.60 * edge_o + 0.40 * edge_b)

    base_blur = cv2.GaussianBlur(gray_o_dn, (0, 0), 3.0)
    texture = np.abs(gray_o_dn - base_blur)
    texture = cv2.GaussianBlur(normalize_percentile(texture, 2, 98), (0, 0), 1.0)

    canny_o = cv2.Canny((gray_o_dn * 255).astype(np.uint8), 40, 120).astype(np.float32) / 255.0
    canny_b = cv2.Canny((gray_b_dn * 255).astype(np.uint8), 40, 120).astype(np.float32) / 255.0
    canny = cv2.GaussianBlur(0.55 * canny_o + 0.45 * canny_b, (0, 0), 1.0)

    detail_conf = clip01(0.42 * edge + 0.22 * texture + 0.36 * canny)

    hsv = cv2.cvtColor(base, cv2.COLOR_BGR2HSV).astype(np.float32)
    s = hsv[:, :, 1] / 255.0
    v = hsv[:, :, 2] / 255.0

    low_sat = 1.0 - s
    flat = 1.0 - clip01(0.75 * edge + 0.25 * texture)
    mid_v = clip01(1.0 - np.abs(v - 0.55) / 0.55)
    non_highlight = 1.0 - clip01((v - 0.90) / 0.10)

    color_conf = clip01(0.45 * low_sat + 0.35 * flat + 0.20 * mid_v) * non_highlight

    return edge, texture, detail_conf, color_conf


# =========================================================
# 残差颜色分支
# =========================================================
def build_color_residual(base_img, color_conf, params):
    wb = mild_adaptive_white_balance(base_img, params)
    wb_f = wb.astype(np.float32) / 255.0

    lab = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0] / 255.0
    a = lab[:, :, 1]
    b = lab[:, :, 2]

    clahe = cv2.createCLAHE(
        clipLimit=params["clahe_clip"],
        tileGridSize=params["clahe_grid"]
    )
    L_clahe = clahe.apply((L * 255).astype(np.uint8)).astype(np.float32) / 255.0
    L_stretch = normalize_percentile(L, 1, 99)

    local_mean = cv2.GaussianBlur(L, (0, 0), 7.0)
    detail_mean = cv2.GaussianBlur(L, (0, 0), 2.0)

    local_contrast = np.clip(L - local_mean, -0.08, 0.08)
    detail_contrast = np.clip(L - detail_mean, -0.06, 0.06)

    shadow = clip01((0.56 - L) / 0.56)
    highlight_suppress = 1.0 - clip01((L - 0.86) / 0.14)

    L_new = (
        L
        + params["luma_clahe_gain"] * (L_clahe - L)
        + params["luma_stretch_gain"] * (L_stretch - L)
        + params["luma_local_contrast_gain"] * local_contrast
        + 0.7 * params["luma_detail_contrast_gain"] * detail_contrast
        + params["luma_shadow_lift"] * shadow * highlight_suppress
    )
    L_new = clip01(L_new)

    a0 = a - 128.0
    b0 = b - 128.0
    chroma = np.sqrt(a0 * a0 + b0 * b0)
    chroma_norm = normalize_percentile(chroma, 5, 99)
    low_sat = 1.0 - chroma_norm

    chroma_blur = cv2.GaussianBlur(chroma_norm, (0, 0), 3.0)
    chroma_deficit = clip01(0.65 * low_sat + 0.35 * (1.0 - chroma_blur))

    hsv0 = cv2.cvtColor((wb_f * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    h0 = hsv0[:, :, 0]
    s0 = hsv0[:, :, 1] / 255.0
    v0 = hsv0[:, :, 2] / 255.0

    cyan_mask = cyclic_hue_mask(h0, center=92.0, radius=28.0)
    non_highlight = 1.0 - clip01((v0 - 0.88) / 0.12)

    chroma_gain = (
        1.0
        + params["chroma_gain"] * chroma_deficit
        + params["chroma_detail_gain"] * color_conf * chroma_deficit
        + params["sat_cyan_extra"] * cyan_mask * (1.0 - s0) * non_highlight
    )
    chroma_gain = np.clip(chroma_gain, 1.0, 1.30)

    a_new = 128.0 + a0 * chroma_gain
    b_new = 128.0 + b0 * chroma_gain

    lab2 = cv2.merge([
        np.clip(L_new * 255.0, 0, 255).astype(np.uint8),
        np.clip(a_new, 0, 255).astype(np.uint8),
        np.clip(b_new, 0, 255).astype(np.uint8)
    ])
    out = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR).astype(np.float32) / 255.0

    hsv = cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1] / 255.0
    v = hsv[:, :, 2] / 255.0

    cyan_mask2 = cyclic_hue_mask(h, center=92.0, radius=26.0)
    mid_v = clip01(1.0 - np.abs(v - 0.55) / 0.55)
    non_highlight2 = 1.0 - clip01((v - 0.86) / 0.14)
    vibrance_mask = (1.0 - s) * mid_v * non_highlight2 * (0.55 + 0.45 * color_conf)

    s2 = s * (
        1.0
        + params["sat_gain"] * vibrance_mask
        + params["sat_cyan_extra"] * cyan_mask2 * vibrance_mask
    )
    s2 = clip01(s2)

    hsv2 = np.stack([h, s2 * 255.0, v * 255.0], axis=2).astype(np.uint8)
    out = cv2.cvtColor(hsv2, cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0

    b_ch, g_ch, r_ch = cv2.split(out)
    cyan_dom = clip01(((b_ch + g_ch) * 0.5 - r_ch) / 0.35) * (0.45 + 0.55 * color_conf)
    r_ch = clip01(r_ch + params["warm_r_gain"] * cyan_dom)
    b_ch = clip01(b_ch - params["warm_b_reduce"] * cyan_dom)
    out = cv2.merge([b_ch, g_ch, r_ch])

    base_lab = cv2.cvtColor(base_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    out_lab = cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)

    dL = out_lab[:, :, 0] - base_lab[:, :, 0]
    dA = out_lab[:, :, 1] - base_lab[:, :, 1]
    dB = out_lab[:, :, 2] - base_lab[:, :, 2]

    return dL, dA, dB


# =========================================================
# 亮度细节残差（Residual Branch）
# =========================================================
def build_detail_luma_residual(original, base_img, edge, texture, detail_conf, params):
    y_org = cv2.cvtColor(original, cv2.COLOR_BGR2YCrCb).astype(np.float32)[:, :, 0] / 255.0
    y_base = cv2.cvtColor(base_img, cv2.COLOR_BGR2YCrCb).astype(np.float32)[:, :, 0] / 255.0

    y_org_dn = cv2.bilateralFilter(y_org, d=7, sigmaColor=0.08, sigmaSpace=7)

    blur1 = cv2.GaussianBlur(y_org_dn, (0, 0), 0.9)
    blur2 = cv2.GaussianBlur(y_org_dn, (0, 0), 2.0)
    blur3 = cv2.GaussianBlur(y_org_dn, (0, 0), 4.0)
    blur4 = cv2.GaussianBlur(y_org_dn, (0, 0), 6.5)

    detail_micro = np.clip(y_org_dn - blur1, -0.06, 0.06)
    detail_meso = np.clip(blur1 - blur2, -0.06, 0.06)
    local_contrast = np.clip(y_org_dn - blur3, -0.08, 0.08)
    edge_contrast = np.clip(blur2 - blur4, -0.07, 0.07)

    lap = cv2.Laplacian(y_org_dn, cv2.CV_32F, ksize=3)
    lap = np.clip(lap, -0.05, 0.05)

    midtone = np.clip(1.0 - 1.8 * np.abs(y_base - 0.5), 0.25, 1.0)
    highlight_suppress = 1.0 - np.clip((y_base - 0.84) / 0.16, 0.0, 1.0)

    mask = clip01(0.52 * detail_conf + 0.24 * edge + 0.24 * texture) * midtone * highlight_suppress
    texture_gate = np.sqrt(texture + 1e-8)

    residual = (
        params["detail_micro_gain"] * mask * detail_micro
        + params["detail_meso_gain"] * mask * detail_meso
        + params["detail_local_contrast_gain"] * texture_gate * local_contrast
        + params["detail_edge_gain"] * mask * edge_contrast
        + params["detail_lap_gain"] * mask * lap
    )

    preserve = params["preserve_base"] + params["preserve_extra"] * (1.0 - detail_conf)
    residual = (1.0 - preserve) * residual

    if float(np.mean(np.abs(residual))) < params["min_luma_residual"]:
        local_mean = cv2.GaussianBlur(y_base, (0, 0), 4.0)
        tiny = np.clip(y_base - local_mean, -0.03, 0.03)
        residual = residual + 0.10 * detail_conf * tiny

    return residual


# =========================================================
# Residual Branch 重建
# =========================================================
def reconstruct_residual_branch(base_img, dL_color, dA_color, dB_color, dY_detail, 
                                edge, texture, detail_conf, color_conf, params):
    base_lab = cv2.cvtColor(base_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    dL_detail = dY_detail * 255.0

    gain_L = 0.88 + 0.20 * detail_conf
    gain_AB = 0.94 + 0.22 * color_conf

    dL = gain_L * (0.68 * dL_color + 0.95 * dL_detail)
    dA = gain_AB * dA_color
    dB = gain_AB * dB_color

    limit_L = params["limit_L_flat"] + params["limit_L_edge_extra"] * detail_conf
    limit_AB = params["limit_AB_flat"] + params["limit_AB_edge_extra"] * color_conf

    dL = np.clip(dL, -limit_L, limit_L)
    dA = np.clip(dA, -limit_AB, limit_AB)
    dB = np.clip(dB, -limit_AB, limit_AB)

    out_lab = np.stack([
        np.clip(base_lab[:, :, 0] + dL, 0, 255),
        np.clip(base_lab[:, :, 1] + dA, 0, 255),
        np.clip(base_lab[:, :, 2] + dB, 0, 255),
    ], axis=2).astype(np.uint8)

    out = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)
    return out


# =========================================================
# LCE 分支
# =========================================================
def rayleigh_map(x, alpha=0.40):
    x = clip01(x)
    y = 1.0 - np.exp(-(x * x) / (2.0 * alpha * alpha + 1e-8))
    y = normalize_percentile(y, 1, 99)
    return y


def build_lce_branch(base_img, original, edge, texture, detail_conf, params):
    ycc_b = cv2.cvtColor(base_img, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    Yb = ycc_b[:, :, 0] / 255.0

    clahe = cv2.createCLAHE(
        clipLimit=params["lce_clip"],
        tileGridSize=params["lce_grid"]
    )
    Y_clahe = clahe.apply((Yb * 255).astype(np.uint8)).astype(np.float32) / 255.0
    Y_ray = rayleigh_map(Yb, alpha=params["rayleigh_alpha"])

    local_mean = cv2.GaussianBlur(Yb, (0, 0), 5.0)
    local_contrast = np.clip(Yb - local_mean, -0.08, 0.08)

    Yo = cv2.cvtColor(original, cv2.COLOR_BGR2YCrCb).astype(np.float32)[:, :, 0] / 255.0
    Yo_dn = cv2.bilateralFilter(Yo, d=7, sigmaColor=0.08, sigmaSpace=7)
    Yo_blur = cv2.GaussianBlur(Yo_dn, (0, 0), 1.4)
    org_detail = np.clip(Yo_dn - Yo_blur, -0.06, 0.06)

    shadow = clip01((0.55 - Yb) / 0.55)
    highlight_suppress = 1.0 - clip01((Yb - 0.88) / 0.12)

    mask = clip01(0.50 * detail_conf + 0.25 * edge + 0.25 * texture) * highlight_suppress

    Y_new = (
        0.52 * Yb
        + 0.24 * Y_clahe
        + 0.24 * Y_ray
        + params["lce_local_gain"] * mask * local_contrast
        + params["lce_detail_gain"] * mask * org_detail
        + params["lce_shadow_gain"] * shadow * highlight_suppress
    )
    Y_new = clip01(Y_new)

    ycc_b[:, :, 0] = Y_new * 255.0
    out = cv2.cvtColor(ycc_b.astype(np.uint8), cv2.COLOR_YCrCb2BGR).astype(np.float32) / 255.0

    hsv_b = cv2.cvtColor(base_img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv_o = cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)

    h = hsv_o[:, :, 0]
    s_base = hsv_b[:, :, 1] / 255.0
    s_now = hsv_o[:, :, 1] / 255.0
    v_now = hsv_o[:, :, 2] / 255.0

    sat_mix = clip01(0.72 * s_now + 0.28 * s_base)
    mid = clip01(1.0 - np.abs(v_now - 0.58) / 0.58)
    sat_mix = clip01(sat_mix * (1.0 + 0.02 * mid * (1.0 - s_now)))

    hsv2 = np.stack([h, sat_mix * 255.0, v_now * 255.0], axis=2).astype(np.uint8)
    out = cv2.cvtColor(hsv2, cv2.COLOR_HSV2BGR)

    return out


# =========================================================
# 多尺度融合
# =========================================================
def global_contrast_weight(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return np.abs(lap)


def local_contrast_weight(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return np.abs(gray - blur)


def exposedness_weight(img, sigma=0.25):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return np.exp(-((gray - 0.5) ** 2) / (2 * sigma * sigma + 1e-8))


def build_gaussian_pyramid(img, levels):
    pyr = [img]
    for _ in range(1, levels):
        img = cv2.pyrDown(img)
        pyr.append(img)
    return pyr


def build_laplacian_pyramid(img, levels):
    g = build_gaussian_pyramid(img, levels)
    pyr = []
    for i in range(levels - 1):
        up = cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
        lap = g[i] - up
        pyr.append(lap)
    pyr.append(g[-1])
    return pyr


def fuse_two_images(img1, img2, params):
    img1_f = img1.astype(np.float32) / 255.0
    img2_f = img2.astype(np.float32) / 255.0

    w1 = (
        params["fusion_w_global"] * global_contrast_weight(img1)
        + params["fusion_w_local"] * local_contrast_weight(img1)
        + params["fusion_w_exposed"] * exposedness_weight(img1)
    )
    w2 = (
        params["fusion_w_global"] * global_contrast_weight(img2)
        + params["fusion_w_local"] * local_contrast_weight(img2)
        + params["fusion_w_exposed"] * exposedness_weight(img2)
    )

    wsum = w1 + w2 + 1e-8
    w1 = w1 / wsum
    w2 = w2 / wsum

    levels = params["fusion_levels"]

    gpW1 = build_gaussian_pyramid(w1.astype(np.float32), levels)
    gpW2 = build_gaussian_pyramid(w2.astype(np.float32), levels)

    lp1_b = build_laplacian_pyramid(img1_f[:, :, 0], levels)
    lp1_g = build_laplacian_pyramid(img1_f[:, :, 1], levels)
    lp1_r = build_laplacian_pyramid(img1_f[:, :, 2], levels)

    lp2_b = build_laplacian_pyramid(img2_f[:, :, 0], levels)
    lp2_g = build_laplacian_pyramid(img2_f[:, :, 1], levels)
    lp2_r = build_laplacian_pyramid(img2_f[:, :, 2], levels)

    fused_pyr_b, fused_pyr_g, fused_pyr_r = [], [], []
    for i in range(levels):
        w1i = gpW1[i]
        w2i = gpW2[i]
        fused_pyr_b.append(w1i * lp1_b[i] + w2i * lp2_b[i])
        fused_pyr_g.append(w1i * lp1_g[i] + w2i * lp2_g[i])
        fused_pyr_r.append(w1i * lp1_r[i] + w2i * lp2_r[i])

    def reconstruct(pyr):
        cur = pyr[-1]
        for i in range(len(pyr) - 2, -1, -1):
            cur = cv2.pyrUp(cur, dstsize=(pyr[i].shape[1], pyr[i].shape[0])) + pyr[i]
        return cur

    b = reconstruct(fused_pyr_b)
    g = reconstruct(fused_pyr_g)
    r = reconstruct(fused_pyr_r)

    out = np.stack([b, g, r], axis=2)
    out = clip01(out)
    return (out * 255.0).astype(np.uint8)


# =========================================================
# 最终保守微调
# =========================================================
def final_tune(img, base_img, edge, texture, detail_conf, params):
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    Y = ycc[:, :, 0] / 255.0

    local_mean = cv2.GaussianBlur(Y, (0, 0), 5.0)
    local_contrast = np.clip(Y - local_mean, -0.06, 0.06)
    mask = clip01(0.52 * detail_conf + 0.26 * edge + 0.22 * texture)

    Y2 = clip01(Y + params["final_local_contrast_gain"] * mask * local_contrast)

    blur = cv2.GaussianBlur(Y2, (0, 0), 1.0)
    Y3 = cv2.addWeighted(
        Y2,
        params["final_sharp_alpha"],
        blur,
        params["final_sharp_beta"],
        0
    )
    Y3 = clip01(Y3)
    Y3 = (1.0 - 0.42 * (1.0 - mask)) * Y3 + 0.42 * (1.0 - mask) * Y2
    Y3 = clip01(Y3)

    ycc[:, :, 0] = Y3 * 255.0
    out = cv2.cvtColor(ycc.astype(np.uint8), cv2.COLOR_YCrCb2BGR)

    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1] / 255.0
    v = hsv[:, :, 2] / 255.0

    mid = clip01(1.0 - np.abs(v - 0.58) / 0.58)
    non_high = 1.0 - clip01((v - 0.84) / 0.16)
    sat_boost = params["final_sat_touch"] * (1.0 - s) * mid * non_high
    s2 = clip01(s * (1.0 + sat_boost))

    hsv2 = np.stack([h, s2 * 255.0, v * 255.0], axis=2).astype(np.uint8)
    out = cv2.cvtColor(hsv2, cv2.COLOR_HSV2BGR)

    out_f = out.astype(np.float32)
    base_f = base_img.astype(np.float32)
    delta = np.clip(out_f - base_f, -26.0, 26.0)
    out = np.clip(base_f + delta, 0, 255).astype(np.uint8)

    return out


# =========================================================
# 主函数：后增强 2.0
# =========================================================
def enhance_image(color_line, original, params=PARAMS):
    edge, texture, detail_conf, color_conf = get_region_maps(original, color_line)

    dL_color, dA_color, dB_color = build_color_residual(
        color_line, color_conf, params
    )

    dY_detail = build_detail_luma_residual(
        original=original,
        base_img=color_line,
        edge=edge,
        texture=texture,
        detail_conf=detail_conf,
        params=params
    )

    residual_branch = reconstruct_residual_branch(
        base_img=color_line,
        dL_color=dL_color,
        dA_color=dA_color,
        dB_color=dB_color,
        dY_detail=dY_detail,
        edge=edge,
        texture=texture,
        detail_conf=detail_conf,
        color_conf=color_conf,
        params=params
    )

    lce_branch = build_lce_branch(
        base_img=color_line,
        original=original,
        edge=edge,
        texture=texture,
        detail_conf=detail_conf,
        params=params
    )

    fused = fuse_two_images(residual_branch, lce_branch, params)

    result = final_tune(
        fused,
        base_img=color_line,
        edge=edge,
        texture=texture,
        detail_conf=detail_conf,
        params=params
    )

    return result


def bgr_to_rgb_float(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def rgb_float_to_bgr(img_rgb):
    img_rgb = np.clip(img_rgb, 0.0, 1.0)
    return cv2.cvtColor((img_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def linear_stretch_rgb(img, p=0.5):
    out = np.zeros_like(img)
    for c in range(3):
        ch = img[..., c]
        lo = np.percentile(ch, p)
        hi = np.percentile(ch, 100 - p)
        out[..., c] = np.clip((ch - lo) / (hi - lo + EPS), 0.0, 1.0)
    return out


def shades_of_gray_limited(img, p=6, gmin=0.85, gmax=1.18):
    nr = np.mean(img[..., 0] ** p) ** (1.0 / p)
    ng = np.mean(img[..., 1] ** p) ** (1.0 / p)
    nb = np.mean(img[..., 2] ** p) ** (1.0 / p)
    gray = (nr + ng + nb) / 3.0
    gains = np.array([
        gray / (nr + EPS),
        gray / (ng + EPS),
        gray / (nb + EPS)
    ], dtype=np.float32)
    gains = np.clip(gains, gmin, gmax)
    return np.clip(img * gains.reshape(1, 1, 3), 0.0, 1.0)


def detect_cast_type(img_rgb):
    lab = cv2.cvtColor((np.clip(img_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    ma = float(np.mean(lab[..., 1] - 128.0))
    mb = float(np.mean(lab[..., 2] - 128.0))

    r = img_rgb[..., 0]
    g = img_rgb[..., 1]
    b = img_rgb[..., 2]
    mr, mg, mb_mean = float(np.mean(r)), float(np.mean(g)), float(np.mean(b))

    blue_score = max(0.0, -mb) + 8.0 * max(0.0, mb_mean - mg) + 6.0 * max(0.0, mb_mean - mr)
    green_score = max(0.0, -ma) + 8.0 * max(0.0, mg - mb_mean) + 4.0 * max(0.0, mg - mr)
    yellow_score = max(0.0, mb) + 8.0 * max(0.0, mg - mb_mean) + 6.0 * max(0.0, mr - mb_mean)

    scores = {'blue': blue_score, 'green': green_score, 'yellow': yellow_score}
    cast_type = max(scores, key=scores.get)
    score = scores[cast_type]
    if score < 6.0:
        return 'none', 0.0
    severity = float(np.clip(score / 30.0, 0.0, 1.0))
    return cast_type, severity


def compensate_cast(img_rgb, cast_type, severity):
    r = img_rgb[..., 0]
    g = img_rgb[..., 1]
    b = img_rgb[..., 2]
    mr, mg, mb = float(np.mean(r)), float(np.mean(g)), float(np.mean(b))

    if cast_type == 'blue':
        kg = 0.65 + 0.15 * severity
        g = np.clip(g + kg * (mb - mg) * (1.0 - g) * b, 0.0, 1.0)
        kr = 0.65 + 0.10 * severity
        r = r + kr * (float(np.mean(g)) - mr) * (1.0 - r) * g
    elif cast_type == 'green':
        kr = 0.65 + 0.15 * severity
        kb = 0.55 + 0.10 * severity
        r = r + kr * (mg - mr) * (1.0 - r) * g
        b = b + kb * (mg - mb) * (1.0 - b) * g
    elif cast_type == 'yellow':
        y = 0.5 * (r + g)
        my = float(np.mean(y))
        kb = 0.80 + 0.10 * severity
        b = b + kb * (my - mb) * (1.0 - b) * y

    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def correct_underwater_color(img_bgr):
    img = bgr_to_rgb_float(img_bgr)
    cast_type, severity = detect_cast_type(img)
    if cast_type == 'none':
        return img_bgr
    out = compensate_cast(img, cast_type, severity)
    out = shades_of_gray_limited(out, p=6, gmin=0.85, gmax=1.18)
    out = linear_stretch_rgb(out, p=0.5)
    return rgb_float_to_bgr(out)


def adaptive_color_correction(img_rgb):
    img_bgr = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    corrected_bgr = correct_underwater_color(img_bgr)
    corrected_rgb = cv2.cvtColor(corrected_bgr, cv2.COLOR_BGR2RGB)
    return corrected_rgb.astype(np.float32) / 255.0


def calc_entropy(gray_patch):
    hist, _ = np.histogram(gray_patch, bins=256, range=(0, 1))
    hist = hist / (hist.sum() + 1e-10)
    return -np.sum(hist * np.log2(hist + 1e-10))


def quadtree_decompose_with_bbox(gray, x, y, w, h, min_size):
    if h <= min_size or w <= min_size:
        return x, y, x + w, y + h

    h2, w2 = h // 2, w // 2
    quad_bbox = [
        (x, y, w2, h2),
        (x + w2, y, w2, h2),
        (x, y + h2, w2, h2),
        (x + w2, y + h2, w2, h2),
    ]
    ents = []
    for qx, qy, qw, qh in quad_bbox:
        ents.append(calc_entropy(gray[qy:qy + qh, qx:qx + qw]))
    bx, by, bw, bh = quad_bbox[int(np.argmin(ents))]
    return quadtree_decompose_with_bbox(gray, bx, by, bw, bh, min_size)


def estimate_spatial_background_light_quadtree(I, grid_size=64, min_block_size=20, smooth_sigma=5, top_percent=0.1):
    h, w = I.shape[:2]
    step_h = max(1, h // grid_size)
    step_w = max(1, w // grid_size)
    A_grid = np.zeros((grid_size, grid_size, 3), dtype=np.float32)

    for i in range(grid_size):
        for j in range(grid_size):
            i_start, i_end = i * step_h, min((i + 1) * step_h, h)
            j_start, j_end = j * step_w, min((j + 1) * step_w, w)
            if i_start >= i_end or j_start >= j_end:
                continue

            patch = I[i_start:i_end, j_start:j_end]
            gray_patch = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
            x1, y1, x2, y2 = quadtree_decompose_with_bbox(
                gray_patch, 0, 0, gray_patch.shape[1], gray_patch.shape[0], min_block_size
            )
            sub_region = patch[y1:y2, x1:x2]

            if sub_region.size == 0:
                flat = patch.reshape(-1, 3)
                bright = np.mean(flat, axis=1)
                k = max(1, int(0.1 * len(flat)))
            else:
                flat = sub_region.reshape(-1, 3)
                bright = np.mean(flat, axis=1)
                k = max(1, int(top_percent * len(flat) / 100.0))

            idx = np.argsort(bright)[-k:]
            A_grid[i, j] = np.mean(flat[idx], axis=0)

    A_map = cv2.resize(A_grid, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(A_map, (smooth_sigma * 2 + 1, smooth_sigma * 2 + 1), smooth_sigma)


def ransac_color_line_fit(pixels, max_iterations=100, threshold=0.1):
    if len(pixels) < 3:
        return 1.0, 1.0, 0

    R, G, B = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    ransac_r = RANSACRegressor(residual_threshold=threshold, max_trials=max_iterations, min_samples=2)
    ransac_b = RANSACRegressor(residual_threshold=threshold, max_trials=max_iterations, min_samples=2)

    try:
        ransac_r.fit(G.reshape(-1, 1), R)
        slope_rg = np.clip(ransac_r.estimator_.coef_[0], 0.5, 1.5)
        R_pred = ransac_r.predict(G.reshape(-1, 1))
        inliers_r = np.sum(np.abs(R - R_pred) < threshold)
    except Exception:
        slope_rg, inliers_r = 1.0, 0

    try:
        ransac_b.fit(G.reshape(-1, 1), B)
        slope_bg = np.clip(ransac_b.estimator_.coef_[0], 0.5, 1.5)
        B_pred = ransac_b.predict(G.reshape(-1, 1))
        inliers_b = np.sum(np.abs(B - B_pred) < threshold)
    except Exception:
        slope_bg, inliers_b = 1.0, 0

    return slope_rg, slope_bg, inliers_r + inliers_b


def select_best_color_line(color_lines):
    if not color_lines:
        return None
    color_lines.sort(key=lambda x: x[2], reverse=True)
    return color_lines[0][0], color_lines[0][1]


def build_gmrf_system(t, mask, lambda_smooth=0.5):
    H, W = t.shape
    N = H * W
    A = lil_matrix((N, N))
    b = np.zeros(N)

    for i in range(H):
        for j in range(W):
            idx = i * W + j
            if mask[i, j] == 1:
                A[idx, idx] = 1.0
                b[idx] = t[i, j]
            else:
                A[idx, idx] = 4 * lambda_smooth
                neighbors = [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
                for ni, nj in neighbors:
                    if 0 <= ni < H and 0 <= nj < W:
                        A[idx, ni * W + nj] = -lambda_smooth
    return A.tocsr(), b


def solve_gmrf(t, mask, lambda_smooth=0.5, max_iter=200, tol=1e-5):
    A, b = build_gmrf_system(t, mask, lambda_smooth)
    x, info = cg(A, b, x0=t.flatten(), maxiter=max_iter, tol=tol)
    if info != 0:
        print(f'GMRF solver did not converge, info: {info}')
    return np.clip(x.reshape(t.shape), 0.1, 1.0)


def compute_transmission_newton(I, A, color_line_params, max_iter=15, tol=1e-6):
    slope_rg, _ = color_line_params
    R, G = I[..., 0], I[..., 1]
    A_R, A_G = A[0], A[1]
    D0 = 0.1 * np.ones_like(R)
    D1 = slope_rg * (G + 0.1) - R

    brightness = 0.299 * R + 0.587 * G + 0.114 * I[..., 2]
    t = np.clip(0.5 + 0.3 * brightness, 0.1, 0.95)

    def objective(t_cur):
        J_R = (R - A_R * (1 - t_cur)) / t_cur
        J_G = (G - A_G * (1 - t_cur)) / t_cur
        cross = (J_R - R) * D1 - (J_G - G) * D0
        return np.mean(cross ** 2)

    for _ in range(max_iter):
        J_R = (R - A_R * (1 - t)) / t
        J_G = (G - A_G * (1 - t)) / t
        cross = (J_R - R) * D1 - (J_G - G) * D0
        dJ_R_dt = -(R - A_R) / (t ** 2)
        dJ_G_dt = -(G - A_G) / (t ** 2)
        cross_prime = dJ_R_dt * D1 - dJ_G_dt * D0
        delta_t = -cross / (cross_prime + 1e-8)

        alpha = 1.0
        current_obj = objective(t)
        for _ in range(10):
            t_candidate = np.clip(t + alpha * delta_t, 0.1, 1.0)
            if objective(t_candidate) < current_obj:
                break
            alpha *= 0.5

        t_new = np.clip(t + alpha * delta_t, 0.1, 1.0)
        if np.max(np.abs(t_new - t)) < tol:
            break
        t = t_new

    return np.clip(cv2.GaussianBlur(t, (3, 3), 1.0), 0.1, 1.0)


def scene_restoration_optimized(img, A, t):
    img = np.clip(img, 0.0, 1.0)
    t = np.clip(t, 0.3, 1.0)
    if img.ndim == 3 and img.shape[-1] == 1:
        J = (img[..., 0] - A[0] * (1 - t)) / (t + 1e-8)
        return J[..., np.newaxis]
    J = (img - A[np.newaxis, np.newaxis, :] * (1 - t[..., np.newaxis])) / (t[..., np.newaxis] + 1e-8)
    J = np.clip(J, 0.0, 1.0)
    if J.shape[-1] == 3:
        J[..., 0] = cv2.GaussianBlur(J[..., 0], (3, 3), 0)
    return J


def process_image(image_path, output_path):
    Io = cv2.imread(image_path)
    if Io is None:
        print(f'Image not found: {image_path}')
        return

    # 保存原始图像用于后增强
    original = Io.copy()

    Io = cv2.cvtColor(Io, cv2.COLOR_BGR2RGB)
    I = Io.astype(np.float32) / 255.0
    I_corrected = adaptive_color_correction(I)

    h, w = I_corrected.shape[:2]
    m, n, _ = Io.shape
    block_size = 7
    color_lines = []
    success_map = np.zeros((h, w), dtype=np.uint8)

    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            i_start, i_end = max(0, i), min(h, i + block_size)
            j_start, j_end = max(0, j), min(w, j + block_size)
            up_i_start, up_i_end = max(0, i - 3), min(h, i_end - 3)
            down_i_start, down_i_end = max(0, i + 3), min(h, i_end + 3)
            left_j_start, left_j_end = max(0, j - 3), min(w, j_end - 3)
            right_j_start, right_j_end = max(0, j + 3), min(w, j_end + 3)

            pixel_arrays = []
            if i_start < i_end and j_start < j_end:
                pixel_arrays.append(I_corrected[i_start:i_end, j_start:j_end].reshape(-1, 3))
            if up_i_start < up_i_end:
                pixel_arrays.append(I_corrected[up_i_start:up_i_end, j_start:j_end].reshape(-1, 3))
            if down_i_start < down_i_end:
                pixel_arrays.append(I_corrected[down_i_start:down_i_end, j_start:j_end].reshape(-1, 3))
            if left_j_start < left_j_end:
                pixel_arrays.append(I_corrected[i_start:i_end, left_j_start:left_j_end].reshape(-1, 3))
            if right_j_start < right_j_end:
                pixel_arrays.append(I_corrected[i_start:i_end, right_j_start:right_j_end].reshape(-1, 3))

            if not pixel_arrays:
                continue

            pixels = np.vstack(pixel_arrays)
            if len(pixels) < 3:
                continue

            slope_rg, slope_bg, inlier_count = ransac_color_line_fit(pixels)
            if inlier_count > 0:
                color_lines.append((slope_rg, slope_bg, inlier_count))
                success_map[i_start:i_end, j_start:j_end] = 1

    best_color_line = select_best_color_line(color_lines)

    if best_color_line is not None:
        A_map = estimate_spatial_background_light_quadtree(
            I_corrected, grid_size=64, min_block_size=20, smooth_sigma=5, top_percent=0.1
        )
        Ac = np.mean(A_map, axis=(0, 1))
        tr = compute_transmission_newton(I_corrected, Ac, best_color_line)
        if np.any(success_map == 0):
            tr = solve_gmrf(tr, success_map, lambda_smooth=0.5)
    else:
        Ac = beijingguang(Io)
        if not isinstance(Ac, np.ndarray):
            Ac = np.array(Ac, dtype=np.float32)

        from COLOR import COLOR
        from PIL import Image

        yz = 5
        m22, n22 = int(np.ceil(m / yz)), int(np.ceil(n / yz))
        m11, n11 = m22 * yz, n22 * yz
        Io_pil = Image.fromarray((I * 255).astype(np.uint8))
        Io_resized = Io_pil.resize((n11, m11), Image.BILINEAR)
        I_resized = np.array(Io_resized).astype(np.float32) / 255.0
        gray = cv2.cvtColor((I * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        ar, ar1 = np.mean(gray), np.std(gray)
        yrmax, yrmin = ar + 2 * ar1, ar - 2 * ar1
        I1 = ((gray - yrmin) / (yrmax - yrmin)) * 255
        tr = np.zeros((m11, n11), dtype=np.float32)
        tr, _ = COLOR(tr, I1.astype(np.uint8), I_resized, yz, m22, n22, Ac)
        tr[tr > 1] = 0
        tr = newtchazhi(I_resized, tr, m11, n11)

    tr_float = tr.astype(np.float32)
    kernel = cv2.getGaussianKernel(7, 2.0)
    local_mean = cv2.sepFilter2D(tr_float, -1, kernel, kernel)
    local_mean_sq = cv2.sepFilter2D(tr_float ** 2, -1, kernel, kernel)
    local_std = np.sqrt(np.abs(local_mean_sq - local_mean ** 2))
    mask_std = (local_std > 0.12).astype(np.uint8) * 255
    mask_low = (tr_float < 0.15).astype(np.uint8) * 255
    mask_high = (tr_float > 0.85).astype(np.uint8) * 255
    mask = cv2.bitwise_or(cv2.bitwise_or(mask_std, mask_low), mask_high)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    tr_filled = cv2.inpaint(tr_float, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    tr = np.where(mask > 0, tr_filled, tr_float)

    gf_radius = max(3, min(7, min(h, w) // 50))
    tr = np.clip(guidedfilter(tr, tr, gf_radius, 0.02), 0.001, 1.0)

    log_ratio_green = np.log(0.95) / np.log(0.82)
    log_ratio_blue = np.log(0.975) / np.log(0.82)
    tr_r = np.clip(tr, 0.1, 1.0)
    tr_g = np.clip(tr ** log_ratio_green, 0.1, 1.0)
    tr_b = np.clip(tr ** log_ratio_blue, 0.1, 1.0)

    if tr_r.shape != (h, w):
        tr_r = cv2.resize(tr_r, (w, h), interpolation=cv2.INTER_LINEAR)
        tr_g = cv2.resize(tr_g, (w, h), interpolation=cv2.INTER_LINEAR)
        tr_b = cv2.resize(tr_b, (w, h), interpolation=cv2.INTER_LINEAR)

    Iorg = np.zeros_like(I_corrected)
    for c, t in enumerate((tr_r, tr_g, tr_b)):
        A_channel = np.array([Ac[c]] * 3)
        Iorg[..., c] = scene_restoration_optimized(I_corrected[..., c:c + 1], A_channel, t)[..., 0]

    # 转换为BGR格式用于后增强
    result = cv2.cvtColor((np.clip(Iorg, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    
    # 应用后增强处理
    enhanced_result = enhance_image(result, original)
    
    # 保存增强后的结果
    cv2.imwrite(output_path, enhanced_result)
    print(f'Processed: {os.path.basename(image_path)}')


def main():
    input_dir = r'C:\Users\21060\Desktop\11'
    output_dir = r'C:\Users\21060\Desktop\1'  # 修改输出目录，与后增强处理对应

    if not os.path.exists(input_dir):
        print(f'input directory not found: {input_dir}')
        return

    os.makedirs(output_dir, exist_ok=True)
    exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    files = [f for f in os.listdir(input_dir) if os.path.splitext(f)[1].lower() in exts]
    if not files:
        print(f'No image files found in {input_dir}')
        return

    print(f'Found {len(files)} images to process')
    for f in files:
        process_image(os.path.join(input_dir, f), os.path.join(output_dir, f))
    print('All images processed')


if __name__ == '__main__':
    main()
