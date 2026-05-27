import numpy as np

def newtchazhi(I, t, m1, n1):
    """Refine transmission map using edge-aware filling
    
    Args:
        I: Input image
        t: Initial transmission map
        m1: Height of image
        n1: Width of image
    
    Returns:
        t1: Refined transmission map
    """
    t1 = t.copy()
    t1[np.isnan(t1)] = 0
    
    # First pass - with color difference check
    for cs in range(30):
        Icc01 = t1.copy()
        
        # Left to right
        for i in range(m1):
            for j in range(n1 - 1):
                if Icc01[i, j+1] != 0 and Icc01[i, j] == 0:
                    for k in range(1, 8):
                        if j - k < 0:
                            break
                        # Check color difference
                        color_diff = np.sum((I[i, j-k+1, :] - I[i, j-k, :])**2)
                        if color_diff < 0.001:
                            if Icc01[i, j-k] == 0:
                                Icc01[i, j-k] = Icc01[i, j-k+1]
                            else:
                                break
                        else:
                            break
        
        # Right to left
        Icc02 = Icc01.copy()
        for i in range(m1):
            for j in range(n1 - 1):
                if Icc02[i, j+1] == 0 and Icc02[i, j] != 0:
                    for k in range(1, 8):
                        if j + k >= n1:
                            break
                        # Check color difference
                        color_diff = np.sum((I[i, j+k, :] - I[i, j+k-1, :])**2)
                        if color_diff < 0.001:
                            if Icc02[i, j+k] == 0:
                                Icc02[i, j+k] = Icc02[i, j+k-1]
                            else:
                                break
                        else:
                            break
        
        # Top to bottom
        Icc03 = Icc02.copy()
        for j in range(n1):
            for i in range(m1 - 1):
                if Icc03[i+1, j] != 0 and Icc03[i, j] == 0:
                    for k in range(1, 8):
                        if i - k < 0:
                            break
                        # Check color difference
                        color_diff = np.sum((I[i-k+1, j, :] - I[i-k, j, :])**2)
                        if color_diff < 0.001:
                            if Icc03[i-k, j] == 0:
                                Icc03[i-k, j] = Icc03[i-k+1, j]
                            else:
                                break
                        else:
                            break
        
        # Bottom to top
        Icc04 = Icc03.copy()
        for j in range(n1):
            for i in range(m1 - 1):
                if Icc04[i+1, j] == 0 and Icc03[i, j] != 0:
                    for k in range(1, 8):
                        if i + k >= m1:
                            break
                        # Check color difference
                        color_diff = np.sum((I[i+k, j, :] - I[i+k-1, j, :])**2)
                        if color_diff < 0.001:
                            if Icc04[i+k, j] == 0:
                                Icc04[i+k, j] = Icc04[i+k-1, j]
                            else:
                                break
                        else:
                            break
        
        t1 = Icc04
    
    # Second pass - without color difference check
    for cs in range(30):
        Icc01 = t1.copy()
        
        # Left to right
        for i in range(m1):
            for j in range(n1 - 1):
                if Icc01[i, j+1] != 0 and Icc01[i, j] == 0:
                    for k in range(1, 8):
                        if j - k < 0:
                            break
                        if Icc01[i, j-k] == 0:
                            Icc01[i, j-k] = Icc01[i, j-k+1]
                        else:
                            break
        
        # Right to left
        Icc02 = Icc01.copy()
        for i in range(m1):
            for j in range(n1 - 1):
                if Icc02[i, j+1] == 0 and Icc02[i, j] != 0:
                    for k in range(1, 8):
                        if j + k >= n1:
                            break
                        if Icc02[i, j+k] == 0:
                            Icc02[i, j+k] = Icc02[i, j+k-1]
                        else:
                            break
        
        # Top to bottom
        Icc03 = Icc02.copy()
        for j in range(n1):
            for i in range(m1 - 1):
                if Icc03[i+1, j] != 0 and Icc03[i, j] == 0:
                    for k in range(1, 8):
                        if i - k < 0:
                            break
                        if Icc03[i-k, j] == 0:
                            Icc03[i-k, j] = Icc03[i-k+1, j]
                        else:
                            break
        
        # Bottom to top
        Icc04 = Icc03.copy()
        for j in range(n1):
            for i in range(m1 - 1):
                if Icc04[i+1, j] == 0 and Icc03[i, j] != 0:
                    for k in range(1, 8):
                        if i + k >= m1:
                            break
                        if Icc04[i+k, j] == 0:
                            Icc04[i+k, j] = Icc04[i+k-1, j]
                        else:
                            break
        
        t1 = Icc04
    
    return t1