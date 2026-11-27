"""
Functions that find straight lines in an image.

A Hough line is (rho, theta): the line x*cos(theta) + y*sin(theta) = rho
"""

import cv2
import numpy as np


def hough_lines(edges, threshold):
    """
    Hough lines with at least `threshold` votes, strongest first.
    Returns an (N, 2) array of [rho, theta].
    """
    lines = cv2.HoughLines(edges, rho=1, theta=np.pi / 180, threshold=threshold)

    if lines is None: return np.empty((0, 2))
    return lines[:, 0, :]  # shape (N, 1, 2) -> (N, 2)


def is_duplicate(line1, line2, rho_tol, theta_tol):
    """
    True if the two lines are almost the same.
    20px in rho and 10deg in theta
    """
    rho1, theta1 = line1
    rho2, theta2 = line2

    # Theta goes from 0 to 180 degrees so it rotates between and rho flips sign
    # Flip line 2 to the other end of the range: theta - 180 deg, and rho changes sign.
    if abs(theta1 - theta2) > np.pi / 2:
        theta2 = theta2 - np.pi if theta2 > theta1 else theta2 + np.pi
        rho2 = -rho2

    
    # True if both rho and theta are below our duplicate tolerance
    return abs(rho1 - rho2) < rho_tol and abs(theta1 - theta2) < theta_tol


def select_lines(lines, n, rho_tol, theta_tol):
    """
    The n strongest lines, skipping duplicates.
    """
    kept = []

    for line in lines:  # strongest first
        
        # Skip the line if it is almost the same as one we already kept
        is_new = True
        for k in kept:
            if is_duplicate(line, k, rho_tol, theta_tol):
                is_new = False

        if is_new:
            kept.append(line)

        # Stop when we have n lines
        if len(kept) == n: break

    return np.array(kept)

def to_homogeneous(line):
    """
    (rho, theta) -> l = [cos(theta), sin(theta), -rho]
    """
    rho, theta = line
    return np.array([np.cos(theta), np.sin(theta), -rho])


def intersect(line1, line2):
    """
    Intersection point (x, y) of two lines. None if they are parallel.
    x=l1 x l2
    """
    # Cross product of the lines gives the point in homogeneous coordinates
    point = np.cross(to_homogeneous(line1), to_homogeneous(line2))

    # Parallel lines meet at infinity (last coordinate = 0)
    if abs(point[2]) < 1e-6: return None

    # Divide by the last coordinate to get pixel coordinates
    return point[:2] / point[2]


def angle_difference(theta1, theta2):
    """
    Angle between two lines, from 0 to 90 deg (in radians).
    """
    diff = abs(theta1 - theta2) % np.pi
    return min(diff, np.pi - diff)


def find_corners(lines):
    """
    The four corners of the shape made by four lines. None if two lines are parallel.
    """
    # 4 lines give 6 intersections, but only 4 are corners.
    # The other 2 are where opposite sides meet, far away from the paper.
    # Opposite sides have similar angles, so try the 3 ways of splitting the lines
    # into two pairs and keep the split where the angles in each pair are closest.
    theta = lines[:, 1]
    splits = [((0, 1), (2, 3)),
              ((0, 2), (1, 3)),
              ((0, 3), (1, 2))]

    best_score = None
    for (a1, a2), (b1, b2) in splits:
        score = angle_difference(theta[a1], theta[a2]) + angle_difference(theta[b1], theta[b2])
        if best_score is None or score < best_score:
            best_score = score
            pair_a, pair_b = (a1, a2), (b1, b2)

    # Each corner is where a line from pair a meets a line from pair b
    corners = []
    for i in pair_a:
        for j in pair_b:
            point = intersect(lines[i], lines[j])
            if point is None: return None
            corners.append(point)

    return np.array(corners)


def order_corners(corners):
    """
    Sort the corners clockwise, starting at the top-left one.
    """
    # Angle of each corner around the center.
    # The image y-axis points down, so a larger angle is further clockwise.
    center = corners.mean(axis=0)
    angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
    corners = corners[np.argsort(angles)]

    # Start at the top-left corner, which has the smallest x + y
    top_left = np.argmin(corners[:, 0] + corners[:, 1])
    return np.roll(corners, -top_left, axis=0)
