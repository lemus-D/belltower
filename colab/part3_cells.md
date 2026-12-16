# Part 3 — Colab cells (paste below the Part 2 cells, in order)

Each `### Cell` is one Colab cell. **Text** cells are Markdown cells (Colab: `+ Text`, or Ctrl+M M to convert); **Code** cells are code cells.
They need `WORK`, `PY` and `run()` from Part 1's first cells, the unpacked `nerf_inputs/` from P2-3, and `hw6_scene.py` from P2-4.
After a disconnect, re-run those three before continuing.

Before running: set `BEST` in P3-2 to the COLMAP result with the best **novel-view** metrics in P2-9. P3-5 uses the Part 2 setting (10,000 steps × 4,096 rays) and reuses the trained Part 2 model as Full N, so only Random K and Algorithm K are trained (≈ 1 h each on a T4; c2 and c3 took 57 and 61 min in Part 2).

---

### Cell P3-1 · Text

## 4.3 · Part 3 · Training-image selection: Full N / Random K / Algorithm K

**COLMAP result used.** I use **c1 (SIFT + exhaustive)**. It had the best novel-view PSNR / SSIM / LPIPS in Part 2 (25.18 dB / 0.773 / 0.185, vs 23.94 dB for c2 and 23.74 dB for c3), and it is the only result whose three video orbits are placed consistently around the tower. In c2 and c3, about 60 % of the inner-orbit cameras (89 of 152 in each) are rotated by 90° and 180° about the tower, respectively, because of the colonnade's symmetric faces (Part 2, pose-agreement table). Part 3 should measure the effect of *which* images are used, so it needs cameras that are not themselves the main source of error.

**Sizes.** N = 257 training candidates (the Part 2 training set), K = 30 (≈ 12 %), and the same 37 test views as Part 2 for every model. Training and test images never overlap. K is small on purpose: with 257 densely sampled video frames, almost any large subset covers the tower, so a small K is where the choice of images can matter.

### Cell P3-2 · Code — setup

```python
import json
import numpy as np
BEST = 'c1'          # <- the best COLMAP result from Part 2 (see the Part 2 metrics table)
K = 30               # number of training images to select from the N candidates
SEED_RANDOM = 0      # seed for the Random K baseline

split = json.loads((WORK / 'nerf_inputs/split.json').read_text())
train, test = split['train'], split['test']          # N candidates / novel views
vis_file = np.load(WORK / f'nerf_inputs/visibility_{BEST}.npz')
vis = {n: vis_file[n] for n in train}                # 3D-point ids seen by each TRAINING image only
cams = {f['file_path'][7:]: np.array(f['transform_matrix'])
        for f in json.loads((WORK / f'nerf_inputs/transforms_{BEST}.json').read_text())['frames']}
print(f'N = {len(train)} candidates, K = {K}, {len(test)} novel views, model {BEST}')
```

### Cell P3-3 · Text — the selection algorithm

**Idea: greedy multi-view coverage of the scene's 3D points.** NeRF can only reconstruct a surface that the training images see, and it can only pin down that surface's depth and colour when the surface is seen from *more than one* viewpoint. COLMAP's sparse model tells us which 3D points each training image sees. So I treat selection as a coverage problem:

- Each 3D point is worth **1** the first time a selected image sees it, **½** the second time, **¼** the third time, and so on (diminishing returns).
- Start from an empty set and repeatedly add the candidate image with the largest gain (the total value of the points it adds) until K images are chosen.

The diminishing returns make the algorithm:
1. Spread images around the tower, because a new viewpoint uncovers points nobody has seen yet.
2. Still give important surfaces a second and third view, which they need for multi-view consistency, instead of one view per surface.
3. Avoid near-duplicate neighbouring video frames, because those add almost nothing new.

The objective is monotone submodular, so greedy selection is guaranteed to reach at least (1 − 1/e) ≈ 63 % of the best possible score.

**No test information.** Only the 257 training candidates are scored, and only 3D points seen by at least two *training* images are counted. A point seen by fewer than two training images could only have been triangulated with help from a test view. Like every model in Parts 2–3, the camera poses come from COLMAP run on all frames.

### Cell P3-4 · Code — selection

```python
def select_views(vis, K, decay=0.5):
    """Greedy multi-view coverage: a 3D point is worth decay**(number of selected views already seeing it)."""
    names = list(vis)
    all_ids = np.concatenate([vis[n] for n in names])
    uniq, inv = np.unique(all_ids, return_inverse=True)
    keep = np.bincount(inv) >= 2                      # points seen by >= 2 training images
    sizes = np.cumsum([0] + [len(vis[n]) for n in names])
    per_image = [inv[sizes[i]:sizes[i + 1]] for i in range(len(names))]
    per_image = [p[keep[p]] for p in per_image]
    seen_count = np.zeros(len(uniq))
    chosen, gains = [], []
    for _ in range(K):
        gain = np.array([-1.0 if i in chosen else (decay ** seen_count[p]).sum()
                         for i, p in enumerate(per_image)])
        best = int(gain.argmax())
        chosen.append(best)
        gains.append(gain[best])
        seen_count[per_image[best]] += 1
    return [names[i] for i in chosen], gains, (seen_count, keep)

alg_k, gains, _ = select_views(vis, K)
random_k = sorted(np.random.default_rng(SEED_RANDOM).choice(train, K, replace=False).tolist())
(WORK / 'p3_alg_k.json').write_text(json.dumps(sorted(alg_k)))
(WORK / 'p3_random_k.json').write_text(json.dumps(random_k))
print('greedy pick order (first 10):', alg_k[:10])
print('gain of 1st / 10th / last pick:', [round(float(gains[i]), 1) for i in (0, 9, K - 1)])
```

```python
# How the two K-subsets differ (training data only)
import pandas as pd
import matplotlib.pyplot as plt

all_ids, all_c = np.unique(np.concatenate(list(vis.values())), return_counts=True)
scored_ids = all_ids[all_c >= 2]   # the points the algorithm scores (seen by >= 2 training images)

def coverage(names):
    """Fraction of the scored 3D points that the subset sees at least 1, 2 and 3 times."""
    ids, c = np.unique(np.concatenate([vis[n] for n in names]), return_counts=True)
    c = c[np.isin(ids, scored_ids)]
    return {'points seen ≥1×': (c >= 1).sum() / len(scored_ids), 'points seen ≥2×': (c >= 2).sum() / len(scored_ids),
            'points seen ≥3×': (c >= 3).sum() / len(scored_ids)}

def spacing(names):
    """Angle around the tower between neighbouring selected cameras, per orbit (degrees)."""
    out = []
    for clip in sorted({n.rsplit('_', 1)[0] for n in train}):
        az = np.sort([np.degrees(np.arctan2(*cams[n][[1, 0], 3])) for n in names if n.startswith(clip)])
        if len(az) > 1:
            out.append(np.diff(np.r_[az, az[0] + 360]).max())
    return max(out) if out else np.nan

rows = {}
for label, names in (('Full N', train), ('Random K', random_k), ('Algorithm K', alg_k)):
    clips = pd.Series([n.rsplit('_', 1)[0] for n in names]).value_counts().sort_index()
    rows[label] = {'images': len(names), **{f'from {c}': clips.get(c, 0) for c in ('IMG_9041', 'IMG_9043', 'IMG_9044')},
                   **coverage(names), 'largest azimuth gap (°)': spacing(names)}
display(pd.DataFrame(rows).T.round(3))

fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True, sharey=True)
xy = lambda names: np.array([cams[n][:2, 3] for n in names])
for ax, (label, names) in zip(axes, (('Random K', random_k), ('Algorithm K', alg_k))):
    ax.scatter(*xy(train).T, s=6, c='lightgray', label=f'N candidates ({len(train)})')
    ax.scatter(*xy(test).T, s=14, marker='^', c='black', label=f'novel views ({len(test)})')
    ax.scatter(*xy(names).T, s=40, c='tab:orange' if label == 'Algorithm K' else 'tab:blue', label=f'{label} ({len(names)})')
    ax.scatter([0], [0], marker='*', s=150, c='red', label='tower (origin)')
    ax.set_title(f'{label}: selected cameras (top-down)')
    ax.set_aspect('equal')
    ax.legend(fontsize=7, loc='lower right')
plt.tight_layout()
plt.show()
```

### Cell P3-5 · Code — train Full N, Random K, Algorithm K

```python
# Identical cameras, novel views and settings; only the training images differ.
P3_STEPS, P3_RAYS = 10000, 4096   # same as the Part 2 final setting
T = f'transforms_{BEST}.json'
# Full N = all N candidates at this setting, i.e. exactly the Part 2 model for BEST. Re-score that trained
# model with its "seen" views = the Random K images (as the notebook asks) instead of training it again.
trained = lambda name: any((WORK / f'runs/{name}/nerfacto/final/nerfstudio_models').glob('step-*.ckpt'))
full_args = ['hw6_scene.py', '--transforms', T, '--exp', 'p3_full', '--steps', P3_STEPS, '--rays', P3_RAYS,
             '--seen-list', WORK / 'p3_random_k.json']
source = next((s for s in (['tune_10k_4096', 'c1'] if BEST == 'c1' else [BEST]) if trained(s)), None)
if source:
    run(PY, *full_args, '--eval-from', source)   # score the saved Part 2 model, no training
else:  # weights lost (e.g. Colab runtime reset): train Full N again
    run(PY, *full_args)
for exp, subset in (('p3_random', 'p3_random_k.json'), ('p3_alg', 'p3_alg_k.json')):
    args = ['hw6_scene.py', '--transforms', T, '--exp', exp, '--steps', P3_STEPS, '--rays', P3_RAYS,
            '--train-list', WORK / subset]
    if (WORK / f'results_{exp}.npz').exists():
        print(exp, 'already trained and scored, skipped')   # cell re-run after an error
    elif trained(exp):
        run(PY, *args, '--eval-from', exp)                  # trained, scoring was interrupted
    else:
        run(PY, *args)                                      # ≈ 1 h training + ≈ 5 min scoring
```

### Cell P3-6 · Code — metrics table

```python
P3 = {'Full N': 'p3_full', 'Random K': 'p3_random', 'Algorithm K': 'p3_alg'}
R3 = {label: np.load(WORK / f'results_{exp}.npz') for label, exp in P3.items()}
rows = []
for label, r in R3.items():
    for split_name in ('seen', 'novel'):
        m = r['split'] == split_name
        rows.append({'model': label, 'split': split_name, 'views': int(m.sum()), 'PSNR ↑ (dB)': r['psnr'][m].mean(),
                     'SSIM ↑': r['ssim'][m].mean(), 'LPIPS ↓': r['lpips'][m].mean()})
table3 = pd.DataFrame(rows).set_index(['model', 'split'])
display(table3.round(4))
print('seen = the K training images (Full N is scored on the Random K images); novel = the same 37 test views for all')

nov = table3.xs('novel', level='split')
gap = pd.DataFrame({'Algorithm K − Random K': nov.loc['Algorithm K'] - nov.loc['Random K'],
                    'Full N − Random K': nov.loc['Full N'] - nov.loc['Random K'],
                    'Full N − Algorithm K': nov.loc['Full N'] - nov.loc['Algorithm K']}).T.drop(columns='views')
display(gap.round(4).rename_axis('novel-view differences'))

per_clip3 = pd.DataFrame({label: pd.Series(r['psnr'][r['split'] == 'novel'],
                                           index=[n.rsplit('_', 1)[0] for n in r['name'][r['split'] == 'novel']])
                             .groupby(level=0).mean() for label, r in R3.items()})
display(per_clip3.rename_axis('novel PSNR by clip').round(2))
```

### Cell P3-7 · Code — GT / predicted images (3 seen + 3 novel views per model)

```python
def show(rows, title):
    """rows: list of (image name, [(column label, result dict), ...]); shows GT then each model's prediction."""
    ncol = 1 + max(len(c) for _, c in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.3 * ncol, 3.9 * len(rows)), squeeze=False)
    for row, (name, columns) in enumerate(rows):
        r0 = columns[0][1]
        j = list(r0['disp_name']).index(name)
        axes[row, 0].imshow(r0['disp_gt'][j])
        axes[row, 0].set_title(f'{name}\nGT', fontsize=8)
        for col, (label, r) in enumerate(columns, start=1):
            j = list(r['disp_name']).index(name)
            axes[row, col].imshow(r['disp_pred'][j])
            axes[row, col].set_title(f'{label}\nPSNR {r["disp_psnr"][j]:.2f}', fontsize=8)
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.show()

names_of = lambda r, s: [n for sp, n in zip(r['disp_split'], r['disp_name']) if sp == s]
full, rnd, alg = R3['Full N'], R3['Random K'], R3['Algorithm K']
show([(n, [('Full N', full), ('Random K', rnd), ('Algorithm K', alg)]) for n in names_of(full, 'novel')],
     'Novel views (same for all models)')
show([(n, [('Full N', full), ('Random K', rnd)]) for n in names_of(rnd, 'seen')],
     'Seen views: Random K training images (Full N scored on the same images)')
show([(n, [('Algorithm K', alg)]) for n in names_of(alg, 'seen')],
     'Seen views: Algorithm K training images')
```

### Cell P3-8 · Code — back up results by downloading them

```python
import zipfile
from google.colab import files
backup = WORK / 'results_part3.zip'
with zipfile.ZipFile(backup, 'w') as z:
    for f in sorted(WORK.glob('results_*.npz')) + sorted(WORK.glob('p3_*_k.json')):
        z.write(f, f.name)
print([n for n in zipfile.ZipFile(backup).namelist()])
files.download(str(backup))
```

### Cell P3-9 · Text — analysis

### Analysis

**Result.** With K = 30 of the N = 257 images, **Algorithm K and Random K are effectively tied on novel views**: 13.10 vs 13.05 dB PSNR, 0.356 vs 0.338 SSIM and 0.551 vs 0.546 LPIPS. The PSNR difference is +0.05 dB, and LPIPS is even slightly worse for the algorithm. Both are far below Full N (25.21 dB / 0.774 / 0.184). The algorithm closes only 0.05 / 12.16 ≈ **0.4 %** of the Full N − Random K gap. With one random draw, I cannot call that difference real. For scale: Full N here is a retrain of the Part 2 c1 model with the same settings and seed (the Part 2 weights were lost in a runtime reset). It scored 25.21 dB against 25.18 dB in Part 2, so two identical runs already differ by 0.03 dB. The +0.05 dB is of the same size as that run-to-run noise.

**What the algorithm did achieve.** It optimises what it was designed to optimise (subset-comparison table above). Its 30 images see 54.6 % of the scored 3D points, against 42.7 % for Random K. They see 18.0 % at least twice (vs 12.5 %) and 5.8 % at least three times (vs 4.0 %). The largest azimuth gap within an orbit is 104°, against 115° for Random K. Better sparse-point coverage did **not** translate into better novel views.

**Why not: both K-models are in the sparse-view failure regime.** The seen − novel gap explains it:

| | seen PSNR | novel PSNR | seen − novel |
|---|---|---|---|
| Full N | 26.22 | 25.21 | 1.0 dB |
| Random K | 28.64 | 13.05 | 15.6 dB |
| Algorithm K | 28.23 | 13.10 | 15.1 dB |

Both K-models reproduce their own 30 training images *better* than Full N does, but fail on new viewpoints. With the same 10,000 steps × 4,096 rays, each of their training pixels is visited about 10 times, against about 1.2 times for Full N, so they memorise their views. With about 10 views per orbit, and gaps of more than 100° between neighbouring views, Nerfacto without any sparse-view regularisation cannot pin down the geometry. It explains each image with floaters and texture painted at the wrong depth. The novel-view grid shows this: smeared brick, broken sky and stray coloured blobs in both K columns, while Full N is clean. This failure is so large that the choice of *which* 30 images barely registers.

**Per clip.** Novel-view PSNR by clip follows how many training images each method took from that clip:

| clip (novel views) | Random K: images / PSNR | Algorithm K: images / PSNR |
|---|---|---|
| IMG_9041 outer orbit (18) | 12 / 13.34 | 9 / 12.10 |
| IMG_9043 inner orbit (10) | 12 / 12.43 | 9 / 12.76 |
| IMG_9044 inner orbit (9) | 6 / 13.15 | 12 / 15.47 |

The algorithm moved images from the outer orbit to IMG_9044 and gained 2.3 dB there, for example 14.97 vs 12.08 dB on the displayed IMG_9044 view. It lost 1.2 dB on IMG_9041. The outer orbit holds half of the test views, so the two effects cancel in the mean. My explanation for the shift, which I did not test, is that close-up inner-orbit frames of textured brick contain many more COLMAP points per image than the wide outer-orbit frames. A point-counting objective therefore favours them, even though the outer orbit covers more of the scene's angles.

**Limitations and what I would change.**
- There was one random draw, one K and one training setting. Several Random K seeds are needed before any small difference counts.
- K = 30 was my choice, and it was too small: both K-models collapse to about 13 dB, so this experiment cannot separate the two selection methods. That is a design flaw, not a finding about the algorithm. Selection should matter more at a larger K (for example 60–100), where models are not all in the floater regime, or with sparse-view regularisation. The single most useful follow-up would be one rerun at K ≈ 80, together with several Random K seeds.
- The objective counts sparse SIFT points, which favours textured close-ups and ignores sky and ground. A fairer version would balance images per orbit or weight points by the image area or solid angle they cover.
