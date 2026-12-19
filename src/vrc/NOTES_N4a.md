# N4a notes — box locator (`vrc.locate.locate`)

**Method.** Model-based, colour-agnostic, no learned parts; OpenCV + NumPy only.
1. *Coarse pass* (half resolution, cropped to the part of the image that can show the work area):
   the table's local colour is a large median filter of the image (kernel ~2.5x the largest box image;
   where it fails, e.g. at checker corners, also the median half a kernel away in 4 directions);
   a pixel is foreground if its colour is not on the "ray" of the local table colour (k x colour,
   k in [0.3, 1.25], so shadows and brightness fall-off count as table; a second, colour-only map
   allows any darkening). Three passes (two thresholds relative to the table's brightness, plus the
   colour-only map), opening to drop thin lines and edges; blobs whose area fits the given box at
   that spot are candidates, most plausible first (at most 6 refined).
2. *Refinement* (full resolution, per candidate): the table colours in a ring around the
   candidate (only pixels the coarse pass called table) are clustered into a palette of up to 3 colours.
   Box mask = pixels no palette colour (or mix of two) explains. Two masks are tried: shadow-tolerant to
   k = 0.3 (dark side faces still count as box) and colour-only (any darkening is shadow; for hard dark
   shadows next to the box).
3. *Fit*: the silhouette predicted from the known size (convex hull of the 8 projected corners, using
   the calibrated `T_base_cam` and `K`) is fitted to the convex hull of the mask over (x, y, yaw) by
   robust (Huber) Gauss-Newton; both side assignments are tried, plus variants without the bottom edges
   of side faces (only the top face, or the top face + one side) for faces as dark as the shadows.
4. *Verification*: IoU >= 0.8 between fitted and observed silhouette, outline RMS <= 2.5 px, >= 80 % of
   outline points within 2.5 px, outline not touching the image border, centre inside the work area
   (radius 0.09-0.33 m, +-72 deg; N3's range is 0.14-0.28 m, +-60 deg), and at least half of the
   silhouette's surroundings must have the table's colour (median colour of the work area; any
   brightness). The last check rejects box-like parts of the arm (the dark window of the wrist-camera
   mount was once accepted as a box). An over-exposed table (2+ channels clipped) is refused: its
   shadows can't be modelled and a box-shaped shadow once gave an 18 mm wrong pose. Otherwise `None`.
   The returned pose is the box centre at `table_height + h/2`, yaw wrapped to (-90, 90] deg.

**Key choices.** No assumption about the table's colour or texture (my first version modelled the
checker floor and failed the smoke test on the harness's plain table). The known box size makes the
fit a 3-parameter problem and is the main defence against wrong poses and invented boxes: a blob must
have the exact silhouette of this box at this spot. Doubtful cases return `None`.

**Dev scenes** (`sim/locate_dev.py`, builder's own, not the gate): vendored scene, table top at z = 0
(random size and colour, or a checker table), N2-style random camera (0.5-0.8 m, 0-30 deg tilt,
fovy 40-50), N3 box ranges with random colour, random directional light + shadow-casting spot light,
arm parked folded with a random pan, hiding no part of the box, noise sigma 2, camera pose perturbed
by ~0.6 mm / 0.05 deg. Options: `--noise`, `--light dim|harsh`, `--true-cam`.

**Dev results** (my scenes, not the gate; noise 2, camera pose perturbed unless noted):
- normal, 50 box + 100 empty: 47 found, **0 wrong poses, 0 invented boxes**, 3 missed (box touching the
  arm; two on the checker table in shadow / across a grid line); position median 0.62 mm, p95 1.36 mm,
  max 1.97 mm; yaw median 0.12 deg, max 2.1 deg. With the true camera pose: median 0.12 mm, p95 0.40 mm.
- a harder mix (100 box + 60 empty, more over-exposed tables): 81 found, 0 wrong, 0 invented.
- 3x noise (40 + 10): 35 found; dim light: 37 of 40; harsh light: 23 of 40 (over-exposed tables
  refused); all with 0 wrong and 0 invented.
- time on this machine: median ~13-18 ms empty, ~32 ms with a box; slow tail (~100 ms) when many
  candidates must be refined.

**Known weaknesses.**
- Box colour close to the table colour (or a near-black box on a dark table) is missed.
- A box touching the arm or its shadow in the image can merge with it; then usually `None` (a miss).
- A box partly out of view is refused (`None`).
- Very dark, hard shadows that merge with a dark side face can bias the outline; the verification
  then usually rejects the fit.
- The work-area prior (radius/angle) means a box placed far outside N3's ranges is not reported.
- Over-exposed (clipped) tables are refused, so harsh light costs recall.
- Time grows with the number of candidates (cluttered images); capped at 6 refinements.
- `cv2.kmeans` is seeded with `cv2.setRNGSeed(1)` for reproducibility (sets OpenCV's global RNG).
