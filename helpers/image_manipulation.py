"""
Functions that change or draw on an image.
"""

import cv2
import numpy as np


def draw_hough_line(frame, line, color=(0, 255, 0), thickness=2):
    """Draw the line x*cos(theta) + y*sin(theta) = rho across the frame. Draws in place."""
    rho, theta = line
    a, b = np.cos(theta), np.sin(theta)
    x0, y0 = a * rho, b * rho              # point on the line closest to the origin
    length = 2 * max(frame.shape[:2])      # long enough to cross the whole frame
    p1 = (int(x0 - length * b), int(y0 + length * a))
    p2 = (int(x0 + length * b), int(y0 - length * a))
    cv2.line(frame, p1, p2, color, thickness)
    return frame


def draw_corners(frame, corners, color=(0, 0, 255)):
    """Draw each corner as a dot with its number (0 = first in the order). Draws in place."""
    for i, (x, y) in enumerate(corners):
        cv2.circle(frame, (int(x), int(y)), 6, color, -1)
        cv2.putText(frame, str(i), (int(x) + 8, int(y) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return frame


def draw_text(frame, text, line_number=0, color=(0, 0, 255)):
    """Write text in the top-left corner. line_number moves it down one row per number."""
    cv2.putText(img = frame,
                text = text,
                org = (10, 30 + 30 * line_number),
                fontFace = cv2.FONT_HERSHEY_SIMPLEX,
                fontScale = 0.8,
                color = color,
                thickness = 2)
    return frame
