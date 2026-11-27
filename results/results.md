# Assignment 4: Detection and rectification of a sheet of paper

Github: https://github.com/eirikur7/TOLVUSJON_assignment4.git

The program was built one step at a time, and each step was tested live before the next was added. All numbers come from my own runs. Raw logs are the CSV files in `results/`, and the screenshots are in `results/frames/`.

**Code**
- `main.py`: the live loop. Camera → Canny → Hough → 4 lines → corners → homography → warp. Keys: `s` saves a frame, `q` quits and saves the CSV, `r`/`f` rotate/reverse the corner order.
- `helpers/line_detectors.py`: Hough lines, duplicate removal, intersections and corners.
- `helpers/homography.py`: the DLT algorithm in NumPy.
- `helpers/image_manipulation.py`: drawing.

## Step 1: Canny and Hough lines

Each frame is converted to grayscale and run through `cv2.Canny` (thresholds 50/150). `cv2.HoughLines` then finds the lines $x\cos\theta + y\sin\theta = \rho$, strongest first.

| Run | Canny | Hough threshold | Lines (median) |
|---|---|---|---|
| 01 | 50/150 | 100 | 8 |
| 02 | 50/150 | 50 | 24 |
| 03 | 50/150 | 150 | 3 |
| 04 | 100/200 | 100 | 6 |
| 05 | 75/125 | 100 | 7 |

![Hough thresholds](report/step1_hough.jpg)

- **The Hough threshold matters most.** At 50, each edge gets many duplicates, plus lines from the background. At 150, one paper edge is missing. **100** gives all 4 edges with few duplicates.
- **The Canny thresholds hardly matter here,** because white paper on a dark table is a strong edge either way.
- Hough takes ~2.5 ms at every threshold. All edge pixels vote every frame, and the threshold only decides which peaks are kept.

## Step 2: Four lines without duplicates

Going down the Hough list (strongest first), a line is kept only if it isn't within **20 px in ρ and 10° in θ** of a line already kept, until 4 lines are kept. A line at θ = 179° is almost the same as one at θ = 1° with opposite ρ, so line 2 is flipped to $(-\rho, \theta \pm 180°)$ before comparing.

![Line selection](report/step2_select.jpg)

*Green = the 4 selected lines, gray = all Hough lines. Right: the coasters cover the left paper edge, so the 4th line lands on the background.*

## Step 3: Intersections and corners

A line in homogeneous coordinates is $l = [\cos\theta, \sin\theta, -\rho]^T$. The intersection of two lines is $x = l_1 \times l_2$ (L4.1), divided by its last coordinate. A last coordinate of 0 means the lines are parallel and meet at infinity.

**How many intersections do 4 lines have?** In general position, every pair meets once: $\binom{4}{2} = 6$. Only 4 are corners of the paper. The other 2 are where opposite sides meet, far outside the paper (or at infinity if they're parallel).

**Choosing the corners:** opposite sides have similar angles. The 4 lines are split into two pairs in the way where the angles within each pair are closest (3 possible splits). Each corner is then one line from each pair. The corners are ordered clockwise around their center, starting at the top-left (smallest $x + y$).

![Corners](report/step3_corners.jpg)

*The corners are numbered 0–3 clockwise from the top-left, also when the paper is rotated. With a hand over the top edge, only 3 lines are found and there are no corners.*

## Step 4: Homography and warp

`cv2.getPerspectiveTransform` gives the homography $H$ that maps the 4 corners to the corners of an A4-shaped output image (420 × 594, landscape when the paper's top side looks longer than its left side). `cv2.warpPerspective` then makes the rectified image.

![Warp](report/step4_warp.jpg)

## Step 5: Corner order

**Can the corners be mapped to any corner of the output and still give a legible image?** The keys `r` (rotate the order) and `f` (reverse it) test this.

![Corner order](report/step5_order.jpg)

- **Rotating the order** (shift 0–3) rotates the output by 90° per step. The image stays legible, just turned. If the paper's long side lands on the output's short side, it's also squeezed.
- **Reversing the order** mirrors the image: the text reads backwards, and no rotation fixes that.
- Any other order (e.g. swapping two neighbouring corners) would map the paper to a crossed, "bow-tie" shape, which folds the image.

So the corners can go to any output corner **as long as the cyclic order is kept**.

## Step 6: DLT in NumPy

Each corner pair $x \to x'$ gives two equations from $x' \times Hx = 0$. The 4 pairs give an 8 × 9 matrix $A$, and $Ah = 0$ is solved with the SVD: $h$ is the last column of $V$ (L4.1). $H$ is then scaled so that $h_{33} = 1$, like OpenCV.

| | OpenCV `getPerspectiveTransform` | Own DLT |
|---|---|---|
| Time [ms] | part of warp (0.61 incl. warp) | 0.26 |
| Largest difference between the matrices | – | **2 × 10⁻⁸** (mean 5 × 10⁻⁹) |

The two give the same homography, and the difference is floating-point rounding. With exactly 4 points the system has an exact solution, so the normalization step from the slides (normalized DLT) isn't needed here. It matters for noisy fits with many points.

## Timing

Mean per frame with the paper found (run 10, laptop camera):

| Stage | Time [ms] |
|---|---|
| Canny | 0.49 |
| Hough | 2.70 |
| Line selection | 0.08 |
| Intersections + corners | 0.44 |
| Homography + warp | 0.61 |
| **Total processing** | **4.3** |
| **Frame rate** | **30 fps** |

The processing takes ~4 ms of the 33 ms between camera frames, so the camera sets the frame rate.

## Tracking

The paper was moved across the table, tilted and partly covered (runs 11–12). It was found in 68 % and 78 % of frames.

![Tracking](report/tracking.jpg)

- **Sliding:** follows the paper smoothly (84–100 % of frames), until an edge leaves the image.
- **Hand over part of an edge:** still found. The rest of the edge gets enough Hough votes, and the hand just shows up in the warp.
- **Tilting:** a thin sheet bends when it's lifted. A bent edge is curved, so it doesn't give a Hough line, and with only 2–3 lines there are no corners (30–40 % found).

## Failure cases

### 1. Other straight lines in the room

![Failure: door frame](report/failure_lines.jpg)

With the camera pointed at me holding the paper, the 4 strongest lines are all **near-vertical**: the paper's right edge and the edges of the door frame behind. The paper's top and bottom edges are found too (gray), but with fewer votes. The detector only takes the 4 strongest non-duplicate lines and doesn't check that they form a rectangle, so it gets 4 near-parallel lines and no corners. A fix would be to pick the 2 strongest lines in each of two directions.

### 2. Low contrast

![Failure: low contrast](report/failure_contrast.jpg)

- **White paper against a light wall** (run 14, found 28 %): white on light gray gives weak edges, so often only 1 Hough line is found, or the door frame is picked instead.
- **A dark tablet on the dark table** (run 16, found 41 %): in light it works, and the screen comes out readable. In dim light it's dark on dark, so there are 0 Hough lines.
- **For comparison, white paper on the table in dim light** (run 15) is still found in 92 % of frames.

Canny only finds an edge where the brightness changes a lot, so what matters is **the contrast between the object and its background**, not how bright the scene is.
