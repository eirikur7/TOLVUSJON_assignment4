import cv2
import csv
import os
import time
import numpy as np
from helpers import line_detectors as det
from helpers import homography as hom
from helpers import image_manipulation as manip

# ----- CONSTANTS ----- #
CAMERA_INDEX = 0  # laptop camera
# CAMERA_INDEX = "http://192.168.2.121:4747/video"  # phone (DroidCam)

CANNY_LOW, CANNY_HIGH = 50, 150  # Canny lower and upper threshold
HOUGH_THRESHOLD = 100            # minimum number of votes for a Hough line
RHO_TOL = 20                     # lines closer than this in rho [px]
THETA_TOL = np.deg2rad(10)       # theta [rad] count as the same edge rho
OUT_SHORT, OUT_LONG = 420, 594   # rectified image, A4 ratio (210 x 297)

RUN_NAME = "16_failure_contrast"  # name of the results CSV and saved frames for this run


# ----- GLOBALS ----- #
t_prev = None  # time of the previous get_fps() call ; used in fps calculation
order_shift = 0  # 'r' key: rotate which output corner each paper corner goes to
reverse = False  # 'f' key: reverse the corner order


def get_fps():
    global t_prev

    t_now = time.perf_counter()

    # Get delta t
    dt = 1 if t_prev is None else t_now - t_prev

    t_prev = t_now

    return 1/dt


def process_frame(frame):

    # Canny edges
    t_start = time.perf_counter()
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(frame_gray, CANNY_LOW, CANNY_HIGH)
    t_canny = time.perf_counter() - t_start

    # Hough lines, strongest first
    t_start = time.perf_counter()
    lines = det.hough_lines(edges, HOUGH_THRESHOLD)
    t_hough = time.perf_counter() - t_start

    # The four strongest lines, without duplicates
    t_start = time.perf_counter()
    boundary = det.select_lines(lines, 4, RHO_TOL, THETA_TOL)
    t_select = time.perf_counter() - t_start

    # The four corners, ordered clockwise from the top-left
    t_start = time.perf_counter()
    corners = None
    if len(boundary) == 4:
        corners = det.find_corners(boundary)
    if corners is not None:
        corners = det.order_corners(corners)
    t_corners = time.perf_counter() - t_start

    # Warp the paper to a flat A4 image (black if no corners)
    t_start = time.perf_counter()
    rectified = np.zeros((OUT_LONG, OUT_SHORT, 3), dtype=np.uint8)
    if corners is not None:
        # Landscape if the top side of the paper is longer than the left side
        top = np.linalg.norm(corners[1] - corners[0])
        left = np.linalg.norm(corners[3] - corners[0])
        out_w, out_h = (OUT_LONG, OUT_SHORT) if top > left else (OUT_SHORT, OUT_LONG)

        # Output corners clockwise from the top-left, rotated / reversed with the r and f keys
        out_corners = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
        out_corners = np.roll(out_corners, order_shift, axis=0)
        if reverse: out_corners = out_corners[::-1]

        H = cv2.getPerspectiveTransform(corners.astype(np.float32), out_corners)
        rectified = cv2.warpPerspective(frame, H, (out_w, out_h))
    t_warp = time.perf_counter() - t_start

    # Own DLT homography, compared with OpenCV's (largest difference between the two matrices)
    t_dlt, diff_dlt = 0, 0
    if corners is not None:
        t_start = time.perf_counter()
        H_dlt = hom.dlt(corners, out_corners)
        t_dlt = time.perf_counter() - t_start
        diff_dlt = np.max(np.abs(H_dlt - H))

    # Draw all Hough lines thin and gray, the four selected thick and green
    for line in lines:
        manip.draw_hough_line(frame, line, color=(150, 150, 150), thickness=1)
    for line in boundary:
        manip.draw_hough_line(frame, line)
    if corners is not None:
        manip.draw_corners(frame, corners)
    manip.draw_text(rectified, f"shift {order_shift}  reverse {reverse}", 0)

    # FPS and info text
    fps = get_fps()
    manip.draw_text(frame, f"FPS: {fps:.1f}", 0)
    manip.draw_text(frame, f"Hough lines: {len(lines)}  Selected: {len(boundary)}", 1)

    # One row of measurements for this frame (times in ms)
    measurement = [fps, t_canny * 1000, t_hough * 1000, t_select * 1000, t_corners * 1000, t_warp * 1000, t_dlt * 1000,
                   len(lines), len(boundary), int(corners is not None), diff_dlt]

    return frame, rectified, measurement


def save_frame(frame, rectified, number):
    # Save the camera view and the rectified image side by side (same height)
    path = os.path.join("results", "frames")
    os.makedirs(path, exist_ok=True)
    scale = frame.shape[0] / rectified.shape[0]
    rectified = cv2.resize(rectified, None, fx=scale, fy=scale)
    cv2.imwrite(os.path.join(path, f"{RUN_NAME}_{number:02d}.png"), np.hstack([frame, rectified]))


def save_data(filename, data):
    path = "results"
    os.makedirs(path, exist_ok=True)

    # One row per frame: frame number + the settings of this run + the measurement from process_frame
    settings = [CANNY_LOW, CANNY_HIGH, HOUGH_THRESHOLD]
    with open(os.path.join(path, filename), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame",
                         "canny_low", "canny_high", "hough_threshold",
                         "fps", "t_canny_ms", "t_hough_ms", "t_select_ms", "t_corners_ms", "t_warp_ms", "t_dlt_ms",
                         "n_lines", "n_selected", "found_corners", "diff_dlt"])
        for i, measurement in enumerate(data):
            writer.writerow([i] + settings + measurement)


def main():
    global order_shift, reverse

    # Start capture on camera X
    camera = cv2.VideoCapture(CAMERA_INDEX)

    # Store measurements, one row per frame
    measurements = []
    n_saved = 0

    while True:
        # Get next frame
        ret, frame_bgr = camera.read()  # ret[bool] If frame read; frame[np array]
        if not ret: continue

        # Process and show the new frame
        frame, rectified, measurement = process_frame(frame_bgr)
        cv2.imshow('frame', frame)
        cv2.imshow('rectified', rectified)
        measurements.append(measurement)

        # q = quit, s = save frame, r = rotate corner order, f = reverse corner order
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            save_frame(frame, rectified, n_saved)
            n_saved += 1
        if key == ord('r'):
            order_shift = (order_shift + 1) % 4
        if key == ord('f'):
            reverse = not reverse


    # Clean exit
    camera.release()
    cv2.destroyAllWindows()

    # Save results
    save_data(f"{RUN_NAME}.csv", measurements)


if __name__ == "__main__":
    main()
