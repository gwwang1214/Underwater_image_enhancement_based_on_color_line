import numpy as np
from skimage.filters import threshold_otsu

def COLOR(tr, I1, I, yz, m, n, A):
    """Calculate transmission map
    
    Args:
        tr: Initial transmission map
        I1: Input image
        I: Resized image
        yz: Block size
        m: Number of blocks in height
        n: Number of blocks in width
        A: Atmospheric light
    
    Returns:
        tr: Updated transmission map
        count: Count of processed blocks
    """
    count = np.zeros((1, 30))  # MATLAB: count = zeros(1,30);
    
    for l in range(m):
        for z in range(n):
            
            # Extract block
            # MATLAB: Img= I1(yz*(l-1)+1:yz*l,yz*(z-1)+1:yz*z);
            # Convert 1-based MATLAB index to 0-based Python index
            # MATLAB: yz*(l-1)+1:yz*l  -> Python: yz*l:yz*(l+1)
            Img = I1[yz*l:yz*(l+1), yz*z:yz*(z+1)]
            
            # Thresholding with protection for small blocks
            if Img.size >= 2:
                sh = threshold_otsu(Img)
                i1 = Img > sh
            else:
                # Fallback for small blocks
                sh = np.mean(Img) if Img.size > 0 else 0
                i1 = Img > sh
            i2 = np.ones((yz, yz)) - i1
            
            # Extract RGB channels
            # MATLAB: Ir = I(yz*(l-1)+1:yz*l,yz*(z-1)+1:yz*z,1);
            # Convert 1-based MATLAB index to 0-based Python index
            Ir = I[yz*l:yz*(l+1), yz*z:yz*(z+1), 0]
            Ig = I[yz*l:yz*(l+1), yz*z:yz*(z+1), 1]
            Ib = I[yz*l:yz*(l+1), yz*z:yz*(z+1), 2]
            
            # Apply masks
            S1 = Ir * i1
            S2 = Ig * i1
            S3 = Ib * i1
            Q1 = Ir * i2
            Q2 = Ig * i2
            Q3 = Ib * i2
            
            # Count non-zero pixels
            H = np.sum(i1 != 0)
            
            if H > 2:
                # Prepare data for RANSAC
                # MATLAB: M1 = zeros(H,3); M1(:,1) = S1(find(i1~=0));
                M1 = np.zeros((H, 3))
                # Use flatnonzero to get linear indices like MATLAB's find
                idx = np.flatnonzero(i1)
                # Flatten S1, S2, S3 for indexing
                S1_flat = S1.flatten()
                S2_flat = S2.flatten()
                S3_flat = S3.flatten()
                M1[:, 0] = S1_flat[idx]
                M1[:, 1] = S2_flat[idx]
                M1[:, 2] = S3_flat[idx]
                
                # RANSAC to find best line
                iter = 50
                number = M1.shape[0]
                sigma = 0.02
                pretotal = 0
                bestline = None
                
                for i in range(iter):
                    # Randomly select two points
                    idx = np.random.permutation(number)[:2]
                    sample = M1[idx, :]
                    x = sample[0, :]
                    y = sample[1, :]
                    s = x - y
                    
                    # Calculate distance for all points
                    s_norm = np.linalg.norm(s)
                    
                    if s_norm > 0:
                        # Vectorized distance calculation
                        p1p0 = M1 - y
                        cross_product = np.cross(p1p0, s)
                        distances = np.linalg.norm(cross_product, axis=1) / s_norm
                        total = np.sum(distances**2 < sigma)
                    else:
                        # Skip if s is zero vector
                        continue
                    
                    # Update best line
                    # MATLAB: line=sortrows([x',y']')'
                    # Sort by the first column (like MATLAB's sortrows)
                    combined = np.column_stack((x, y))
                    sorted_indices = np.argsort(combined[:, 0])
                    sorted_combined = combined[sorted_indices, :]
                    line = np.column_stack((sorted_combined[:, 0], sorted_combined[:, 1]))
                    if total > pretotal:
                        pretotal = total
                        bestline = line
                
                if bestline is not None:
                    # Calculate transmission
                    D1 = bestline[0, 1] - bestline[0, 0]
                    D2 = bestline[1, 1] - bestline[1, 0]
                    D3 = bestline[2, 1] - bestline[2, 0]
                    D = np.array([D1, D2, D3])  # Row vector like MATLAB
                    Nrerred = 0.82
                    d = 0
                    do = 0
                    t = 1
                    V = bestline[:, 0].T  # Row vector like MATLAB: bestline(:,1)'
                    A_arr = np.array(A).flatten()  # Row vector like MATLAB
                    lamda = 0
                    
                    # Optimization
                    # MATLAB: lr = ((D*D')^(-1))*(D*Cr'); lro=0; Lo=2; count = zeros(1,30);
                    # Note: In MATLAB, lr is calculated before the loop but overwritten by lro=0 inside the loop
                    Cr = (1 - t) * A_arr - V
                    DDT = np.dot(D, D.T)
                    if DDT != 0:
                        lr_calculated = float((1 / DDT) * np.dot(D, Cr.T))
                    else:
                        lr_calculated = 0.0
                    # lr is overwritten by lro in the loop, so we don't use lr_calculated
                    Lo = 2
                    lro = 0.0  # MATLAB: lro=0
                    count = np.zeros((1, 30))  # MATLAB: count = zeros(1,30);
                    
                    j = 0  # Initialize j to avoid scope issues
                    for j in range(30):
                        for i in range(20):
                            d = do
                            lr = lro
                            LOG = (0.82**d) * np.log(0.82)
                            
                            # Calculate terms (MATLAB style)
                            # lr*D + V - (1-t)*A: 1x3 * 1x3 + 1x3 - scalar * 1x3
                            term1 = lr * D + V - (1 - t) * A_arr  # 1x3
                            term2 = np.dot(D, D)  # scalar: D*D'
                            term3 = np.dot(D, V) - (1 - t) * np.dot(A_arr, D)  # scalar: D*V' - (1-t)*A*D'
                            term4 = term2 * lr + term3  # scalar
                            
                            # Update lr
                            lr = lr + abs(10 * (2 * np.dot(term1, D.T) + lamda * term2 + term2 * term4))
                            
                            # Update d
                            term5 = np.dot(term1, A_arr.T) * LOG  # (lr*D+V-(1-t)*A)*A'
                            term6 = lamda * np.dot(A_arr, D.T) * LOG  # lamda*A*D'
                            term7 = term4 * np.dot(A_arr, D.T) * LOG  # (D*D'*lr+D*V'-(1-t)*A*D')*A*D'
                            d = d + abs(10 * (2 * term5 + term6 + term7))
                            
                            t = 0.82**d
                            
                            # Calculate L
                            L = (np.linalg.norm(lr * D + V - (1 - t) * A_arr)**2 + 
                                lamda * (term2 * lr + term3) + 
                                0.5 * (term2 * lr + term3)**2)
                            
                            if L >= Lo:
                                break
                            else:
                                Lo = L
                                do = d
                                lro = lr
                        
                        # Calculate terms
                        term2 = np.dot(D, D)  # Scalar
                        term3 = np.dot(D, V) - (1 - t) * np.dot(A_arr, D)  # Scalar
                        lamda += 1 * (term2 * lr + term3)
                    
                    # Update transmission map
                    # MATLAB: tr(yz*(l-1)+1:yz*l,yz*(z-1)+1:yz*z)=i1*t;
                    # Convert 1-based MATLAB index to 0-based Python index
                    tr[yz*l:yz*(l+1), yz*z:yz*(z+1)] = i1 * float(t)
                    # MATLAB: count(1,j)=t;
                    safe_j = min(j, count.shape[1]-1)
                    count[0, safe_j] = float(t)
            
            # Process background pixels
            # MATLAB: if sum(sum(i2~=0))~=0&&sum(sum(i2~=0))~=1&&sum(sum(i2~=0))~=2
            H2 = np.sum(i2 != 0)
            if H2 != 0 and H2 != 1 and H2 != 2:
                # Prepare data for RANSAC
                # MATLAB: M2 = zeros(yz*yz-H,3); M2(:,1) = Q1(find(i2~=0));
                M2 = np.zeros((H2, 3))
                # Use flatnonzero to get linear indices like MATLAB's find
                idx = np.flatnonzero(i2)
                # Flatten Q1, Q2, Q3 for indexing
                Q1_flat = Q1.flatten()
                Q2_flat = Q2.flatten()
                Q3_flat = Q3.flatten()
                M2[:, 0] = Q1_flat[idx]
                M2[:, 1] = Q2_flat[idx]
                M2[:, 2] = Q3_flat[idx]
                
                # RANSAC to find best line
                iter = 30
                number = M2.shape[0]
                sigma = 0.02
                pretotal = 0
                bestline = None
                
                for i in range(iter):
                    # Randomly select two points
                    idx = np.random.permutation(number)[:2]
                    sample = M2[idx, :]
                    x = sample[0, :]
                    y = sample[1, :]
                    s = x - y
                    
                    # Calculate distance for all points
                    s_norm = np.linalg.norm(s)
                    
                    if s_norm > 0:
                        # Vectorized distance calculation
                        p1p0 = M2 - y
                        cross_product = np.cross(p1p0, s)
                        distances = np.linalg.norm(cross_product, axis=1) / s_norm
                        total = np.sum(distances**2 < sigma)
                    else:
                        # Skip if s is zero vector
                        continue
                    
                    # Update best line
                    # MATLAB: line=sortrows([x',y']')'
                    # Sort by the first column (like MATLAB's sortrows)
                    combined = np.column_stack((x, y))
                    sorted_indices = np.argsort(combined[:, 0])
                    sorted_combined = combined[sorted_indices, :]
                    line = np.column_stack((sorted_combined[:, 0], sorted_combined[:, 1]))
                    if total > pretotal:
                        pretotal = total
                        bestline = line
                
                if bestline is not None:
                    # Calculate transmission
                    D1 = bestline[0, 1] - bestline[0, 0]
                    D2 = bestline[1, 1] - bestline[1, 0]
                    D3 = bestline[2, 1] - bestline[2, 0]
                    D = np.array([D1, D2, D3])  # Row vector like MATLAB
                    Nrerred = 0.82
                    d = 0
                    do = 0
                    t = 1
                    V = bestline[:, 0].T  # Row vector like MATLAB: bestline(:,1)'
                    A_arr = np.array(A).flatten()  # Row vector like MATLAB
                    Br = Nrerred**d * A_arr * np.log(Nrerred)
                    # Calculate lamda1 using the same method as MATLAB
                    BrBrT = np.dot(Br, Br.T)  # scalar: Br*Br'
                    if BrBrT != 0:
                        lamda1 = (1 / BrBrT) * Br
                        lamda = lamda1[0]
                    else:
                        lamda = 0
                    
                    # Optimization
                    # MATLAB: Cr = (1-t)*A-V; lr = ((D*D')^(-1))*(D*Cr'); lro=lr; Lo=1; count = zeros(1,30);
                    Cr = (1 - t) * A_arr - V
                    DDT = np.dot(D, D.T)  # scalar: D*D'
                    if DDT != 0:
                        lr = float((1 / DDT) * np.dot(D, Cr.T))
                    else:
                        lr = 0.0
                    lro = lr  # MATLAB: lro=lr
                    Lo = 1  # MATLAB: Lo=1
                    count = np.zeros((1, 30))  # MATLAB: count = zeros(1,30);
                    
                    j = 0  # Initialize j to avoid scope issues
                    for j in range(30):
                        for i in range(20):
                            d = do
                            lr = lro
                            LOG = (0.82**d) * np.log(0.82)
                            
                            # Calculate terms (MATLAB style)
                            # lr*D + V - (1-t)*A: 1x3 * 1x3 + 1x3 - scalar * 1x3
                            term1 = lr * D + V - (1 - t) * A_arr  # 1x3
                            term2 = np.dot(D, D)  # scalar: D*D'
                            term3 = np.dot(D, V) - (1 - t) * np.dot(A_arr, D)  # scalar: D*V' - (1-t)*A*D'
                            term4 = term2 * lr + term3  # scalar
                            
                            # Update lr
                            lr = lr + abs(10 * (2 * np.dot(term1, D.T) + lamda * term2 + term2 * term4))
                            
                            # Update d
                            term5 = np.dot(term1, A_arr.T) * LOG  # (lr*D+V-(1-t)*A)*A'
                            term6 = lamda * np.dot(A_arr, D.T) * LOG  # lamda*A*D'
                            term7 = term4 * np.dot(A_arr, D.T) * LOG  # (D*D'*lr+D*V'-(1-t)*A*D')*A*D'
                            d = d + abs(10 * (2 * term5 + term6 + term7))
                            
                            t = 0.82**d
                            
                            # Calculate L
                            L = (np.linalg.norm(lr * D + V - (1 - t) * A_arr)**2 + 
                                lamda * (term2 * lr + term3) + 
                                0.5 * (term2 * lr + term3)**2)
                            
                            if L >= Lo:
                                break
                            else:
                                Lo = L
                                do = d
                                lro = lr
                        
                        # Calculate terms
                        term2 = np.dot(D, D)  # Scalar
                        term3 = np.dot(D, V) - (1 - t) * np.dot(A_arr, D)  # Scalar
                        lamda += 1 * (term2 * lr + term3)
                    
                    # Update transmission map
                    # MATLAB: tr(yz*(l-1)+1:yz*l,yz*(z-1)+1:yz*z)=tr(yz*(l-1)+1:yz*l,yz*(z-1)+1:yz*z)+i2*t;
                    # Convert 1-based MATLAB index to 0-based Python index
                    tr[yz*l:yz*(l+1), yz*z:yz*(z+1)] += i2 * float(t)
                    # MATLAB: count(1,j)=t;
                    safe_j = min(j, count.shape[1]-1)
                    count[0, safe_j] = float(t)
    
    return tr, count