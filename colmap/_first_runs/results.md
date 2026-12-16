# Belltower COLMAP comparison

294 images (1080x1920), SIMPLE_RADIAL, single camera, prior f,cx,cy,k = 1497.6,540.0,960.0,0  
Feature extraction: 0.8 min (shared)

| run | match min | map min | verified pairs | keypoints/img | models | registered (largest) | 3D points (largest) | track len | reproj px | refined camera |
|---|---|---|---|---|---|---|---|---|---|---|
| exhaustive | 13.9 | 30.1 | 28777 | 11085 | 1 | 294/294 | 157949 | 6.001045 | 0.601513 | SIMPLE_RADIAL 1080 1920 1699.7120177190789 540 960 0.033503437240096273 |
| sequential | 11.8 | 22.7 | 3017 | 11085 | 1 | 294/294 | 138389 | 5.575197 | 0.538556 | SIMPLE_RADIAL 1080 1920 1698.7769636900268 540 960 0.03242645956761344 |
| vocab_tree | 11.0 | 23.8 | 9155 | 11085 | 1 | 294/294 | 155761 | 5.798005 | 0.579324 | SIMPLE_RADIAL 1080 1920 1698.1595986803379 540 960 0.03206198632077939 |

Total 2D keypoints: 3259037

Visual: `cameras_topdown.png` (camera centres + points, projected onto the orbit plane).

## Notes for review
- All three runs register 294/294 images into a single model: three concentric orbits
  (IMG_9041 wide 360°, IMG_9043 mid-range, IMG_9044 close/looking up) around the square tower.
- **Sequential artifact**: one camera in the outer orbit, `IMG_9041_f13916.jpg`, is misplaced
  (5-7x the median step from its neighbours; visible as a spike in the top-down plot).
  Exhaustive and vocab tree have no such jumps. Sequential only matches nearby frames
  (+ loop detection), so a weakly connected frame has fewer constraints to pull it back.
- Verified pairs: exhaustive 28,777 > vocab tree 9,155 > sequential 3,017. More pairs ->
  more/longer tracks (157.9k pts, track 6.0) but slowest (14 min match + 30 min map).
- 2D keypoints vs 3D points: 3.26M keypoints -> ~0.95M observations -> ~158k 3D points.
  Only keypoints matched and geometrically verified in >= 2 views are triangulated
  (sky, foliage, repeated brick and unmatched/occluded features drop out), and each 3D
  point merges ~6 keypoints (mean track length).
- Focal: prior 1497.6 px (0.78 x long side) was refined to ~1699 px (0.885 x long side) in
  all three runs: the iPhone 14 4K video FOV is narrower than the guessed prior.
  k ≈ 0.033 (small residual radial distortion, as expected for ISP-corrected video).
