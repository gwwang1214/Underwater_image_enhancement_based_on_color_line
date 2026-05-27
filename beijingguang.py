import numpy as np
from Idark import Idark

def beijingguang(Io):
    """Calculate atmospheric light

    Args:
        Io: Input image

    Returns:
        Ac: Atmospheric light
    """
    m, n, _ = Io.shape
    yz = 4
    m2 = np.ceil(m / yz).astype(int)
    n2 = np.ceil(n / yz).astype(int)
    m1 = m2 * yz
    n1 = n2 * yz

    # Resize image
    from PIL import Image
    Io_pil = Image.fromarray(Io)
    Io_resized = Io_pil.resize((n1, m1), Image.BILINEAR)
    I = np.array(Io_resized)

    Ir = I[:, :, 0]
    Ig = I[:, :, 1]
    Ib = I[:, :, 2]

    M = m1
    N = n1

    # Calculate entropy for each channel
    def calculate_entropy(channel):
        temp = np.zeros(256)
        # Use actual channel size instead of global M and N
        h, w = channel.shape
        for i in range(h):
            for j in range(w):
                pixel = channel[i, j]
                if pixel == 0:
                    idx = 0
                else:
                    idx = pixel - 1
                temp[idx] += 1
        temp = temp / (h * w)
        entropy = 0
        for i in range(256):
            if temp[i] > 0:
                entropy -= temp[i] * np.log2(temp[i])
        return entropy

    result1 = calculate_entropy(Ir)
    result2 = calculate_entropy(Ig)
    result3 = calculate_entropy(Ib)

    # Choose channel with maximum entropy
    result = max(result1, result2, result3)
    if result == result1:
        gray = Ir
    elif result == result2:
        gray = Ig
    else:
        gray = Ib

    # Split into four regions
    gray1 = gray[:m1//2, :n1//2]
    gray2 = gray[:m1//2, n1//2:]
    gray3 = gray[m1//2:, :n1//2]
    gray4 = gray[m1//2:, n1//2:]

    # Calculate entropy for each region
    result4 = calculate_entropy(gray1)
    result5 = calculate_entropy(gray2)
    result6 = calculate_entropy(gray3)
    result7 = calculate_entropy(gray4)

    # Choose region with minimum entropy
    result_0 = min(result4, result5, result6, result7)
    if result_0 == result4:
        gray0 = gray1
        KK = 1
    elif result_0 == result5:
        gray0 = gray2
        KK = 2
    elif result_0 == result6:
        gray0 = gray3
        KK = 3
    else:
        gray0 = gray4
        KK = 4

    # Split into four sub-regions
    m1_sub, n1_sub = gray0.shape
    gray5 = gray0[:m1_sub//2, :n1_sub//2]
    gray6 = gray0[:m1_sub//2, n1_sub//2:]
    gray7 = gray0[m1_sub//2:, :n1_sub//2]
    gray8 = gray0[m1_sub//2:, n1_sub//2:]

    # Calculate entropy for each sub-region
    result8 = calculate_entropy(gray5)
    result9 = calculate_entropy(gray6)
    result10 = calculate_entropy(gray7)
    result11 = calculate_entropy(gray8)

    # Choose sub-region with minimum entropy
    result_1 = min(result8, result9, result10, result11)
    if result_1 == result8:
        gray0 = gray5
        SS = 1
    elif result_1 == result9:
        gray0 = gray6
        SS = 2
    elif result_1 == result10:
        gray0 = gray7
        SS = 3
    else:
        gray0 = gray8
        SS = 4

    # Get corresponding region from original image
    if KK == 1:
        I_firststep = I[:m1//2, :n1//2, :]
    elif KK == 2:
        I_firststep = I[:m1//2, n1//2:, :]
    elif KK == 3:
        I_firststep = I[m1//2:, :n1//2, :]
    else:
        I_firststep = I[m1//2:, n1//2:, :]

    m_sub, n_sub, _ = I_firststep.shape
    if SS == 1:
        I_secondstep = I_firststep[:m_sub//2, :n_sub//2, :]
    elif SS == 2:
        I_secondstep = I_firststep[:m_sub//2, n_sub//2:, :]
    elif SS == 3:
        I_secondstep = I_firststep[m_sub//2:, :n_sub//2, :]
    else:
        I_secondstep = I_firststep[m_sub//2:, n_sub//2:, :]

    # Convert to double and normalize
    I_secondstep = I_secondstep.astype(float) / 255.0
    m, n, _ = I_secondstep.shape

    # Thresholding with protection for small regions
    from skimage.filters import threshold_otsu
    if gray0.size >= 2:
        yz = threshold_otsu(gray0)
    else:
        # Fallback for small regions
        yz = np.mean(gray0) if gray0.size > 0 else 0
    i1 = gray0 > yz

    # Apply mask
    I_secondstep[:, :, 0] *= i1
    I_secondstep[:, :, 1] *= i1
    I_secondstep[:, :, 2] *= i1

    # Calculate dark channel
    Jdark = Idark(I_secondstep)

    # Find brightest pixels
    N = int(np.floor(m * n / 1000))
    MaxPos = []

    for i in range(N):
        MaxValue = np.max(Jdark)
        if MaxValue == 0:
            break
        x, y = np.where(Jdark == MaxValue)
        MaxPos.append([x[0], y[0]])
        Jdark[Jdark == MaxValue] = 0

    # Calculate atmospheric light
    Rsum = 0
    Gsum = 0
    Bsum = 0
    Jr = I_secondstep[:, :, 0]
    Jg = I_secondstep[:, :, 1]
    Jb = I_secondstep[:, :, 2]

    if MaxPos:
        for pos in MaxPos:
            x, y = pos
            Rsum += Jr[x, y]
            Gsum += Jg[x, y]
            Bsum += Jb[x, y]
        
        Ac = [Rsum / len(MaxPos), Gsum / len(MaxPos), Bsum / len(MaxPos)]
    else:
        # If no valid pixels found, use the mean of the entire image
        Ac = [np.mean(I[:, :, 0]) / 255.0, np.mean(I[:, :, 1]) / 255.0, np.mean(I[:, :, 2]) / 255.0]

    return Ac