"""
Homography with the DLT algorithm (L4.1).
"""

import numpy as np


def dlt(src, dst):
    """
    Homography H (3x3) that maps the src points to the dst points (4 or more points).
    """
    # Each point pair gives two equations from x' x Hx = 0
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
    A = np.array(rows)

    # h is the last column of V (smallest singular value), as in the slides
    U, d, V_tran = np.linalg.svd(A)
    H = V_tran[-1].reshape(3, 3)

    # Scale so that the bottom-right value is 1, like OpenCV
    return H / H[2, 2]
