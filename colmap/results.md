# Belltower COLMAP comparison

294 images (1080x1920), SIMPLE_RADIAL, single camera, prior f,cx,cy,k = 1497.6,540.0,960.0,0

| config | extract min | match min | map min | keypoints/img | pairs tried | verified pairs | models | registered (largest) | 3D points | track len | reproj px | refined camera |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c1_sift_exhaustive | 0.8 | 13.9 | 30.1 | 11085 | 43071 | 28777 | 1 | 294/294 | 157949 | 6.001045 | 0.601513 | SIMPLE_RADIAL 1080 1920 1699.7120177190789 540 960 0.033503437240096273 |
| c2_siftdsp_vocabtree | 10.8 | 9.7 | 27.2 | 10565 | 9595 | 9450 | 1 | 294/294 | 179031 | 5.601237 | 0.659946 | SIMPLE_RADIAL 1080 1920 1701.4384557783287 540 960 0.032021867223731931 |
| c3_aliked_exhaustive | 10.1 | 10.3 | 21.0 | 4093 | 43071 | 18746 | 1 | 294/294 | 76042 | 9.19388 | 0.666831 | SIMPLE_RADIAL 1080 1920 1700.3247708365725 540 960 0.038767908600494387 |
