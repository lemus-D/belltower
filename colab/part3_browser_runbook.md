# Runbook for the browser agent: finish Part 3 of the Colab notebook

You are operating my Google Colab notebook (COMP 577 HW, NeRF Section 4) in my browser. Part 1 and Part 2 are finished, and their **outputs (tables, images) are part of my submission**. Your job is to get a GPU runtime, rebuild the working files, run the Part 3 cells, watch the long training cell, and report back.

## Hard rules

- **Never** use Runtime → Run all, Run before, Run after, or Restart and run all. Run cells one at a time.
- **Never** run any Part 1 training/plot cell or the Part 2 cells listed under "Do not run". Re-running them erases outputs I need, or retrains for hours.
- Don't delete, move or edit cells or outputs, except as this runbook says. Don't change sharing, and don't save copies.
- **Never** buy anything (Colab Pro, compute units, upgrades). If the only way to get a GPU is to pay, stop and tell me.
- **Never** click "Connect without GPU". A CPU runtime cannot do this work.
- If a cell fails, copy the full error text, stop, and report to me. Do not try to fix the code.

## Step 1: Get a T4 GPU runtime

1. Go to Runtime → Change runtime type. Hardware accelerator must be **T4 GPU**. Save.
2. Click Connect (top right).
3. If Colab says it **cannot connect to a GPU backend** (usage limit), click Close and wait 30–60 minutes, then try again. Keep trying until it works, or until I tell you to stop.
4. Confirm the GPU: the resources indicator (top right, or Runtime → View resources) should show **GPU RAM**.

## Step 2: Setup (always)

Run **only Part 1's first setup cell(s)**: the cell(s) near the top that define `WORK`, `PY` and `def run(`, and create/install the venv in `/content/hw6`. The install may take several minutes. Stop before any Part 1 cell that trains, evaluates or plots Lego. If you can't tell which cells those are, ask me.

## Step 3: Check whether the old files survived

Open the Files sidebar (folder icon on the left) and look in `/content/hw6`.

- **Case A:** `results_c1.npz` and a `runs` folder (containing `tune_10k_4096`, `c1`, `c2`, `c3`) are there. Go to Step 4A.
- **Case B:** `/content/hw6` is missing, or has no `runs` / `nerf_inputs`. This is the expected case after a disconnect. Go to Step 4B.

## Step 4A: Files survived

Run the **Part 2 backup cell**. It starts with `import zipfile` and contains `results_part2.zip`. It downloads `results_part2.zip` (a few MB) to my Downloads folder; I approve that download. Then go to Step 5.

## Step 4B: Files lost

Run these two Part 2 cells:

1. The **upload cell**. Its first line is `# Upload nerf_inputs.zip (built by prep_nerf_inputs.py, ~21 MB)`. When it shows **Choose Files**, upload the local file `C:\Colmap\belltower_proj\nerf_inputs.zip`, using your file-upload tool if you have one; otherwise ask me to pick the file. It should print `257 train / 37 test images` and three lines starting `c1`, `c2`, `c3`.
2. The **script cell**. Its first line is `%%writefile /content/hw6/hw6_scene.py`. It should print `Writing ...` or `Overwriting ...`.

Skip the Part 2 backup cell; there is nothing to back up.

## Step 5: Part 3 cells, in this order

| # | How to find the cell | Expected output |
|---|---|---|
| 1 | contains `BEST = 'c1'` | `N = 257 candidates, K = 30, 37 novel views, model c1` |
| 2 | starts with `def select_views(` | the greedy pick order and gains |
| 3 | starts with `# How the two K-subsets differ` | a table plus a top-down camera plot |
| 4 | starts with `# Identical cameras, novel views and settings` (**the long one**) | see Step 6 |
| 5 | starts with `P3 = {'Full N': 'p3_full'` | three tables |
| 6 | starts with `def show(rows, title):` | three image grids |
| 7 | contains `results_part3.zip` | downloads `results_part3.zip` (a few MB) to my Downloads folder; I approve that download |

If cell 7 contains `drive.mount` instead of `results_part3.zip`, don't run it. Tell me; Drive mounting fails on my account.

## Step 6: Watching the long cell (cell 4)

It runs three jobs one after another and prints a summary line when each one is scored:

- `p3_full`: Case A only re-scores (about 5 min). Case B trains first (about 1 h).
- `p3_random`: trains (about 1 h), then scores (about 5 min).
- `p3_alg`: trains (about 1 h), then scores (about 5 min).

It is done when all three of these lines have appeared: `p3_full novel: 37 views, PSNR ...`, `p3_random novel: ...` and `p3_alg novel: ...`. It takes about 2 h 15 min in Case A and about 3 h 15 min in Case B.

- Check every 10–15 minutes. While it runs, the training progress shows as `Training: NN% ... step/s`.
- A Colab "Are you still there?" prompt or a captcha: tell me. Don't solve captchas.
- **If the runtime disconnects or resets while cell 4 is running,** go back to Step 1. After the reset, Step 3 will almost certainly be Case B. Cell 4 skips any job whose results file still exists, so nothing finished is redone if the files survived.
- **If it errors,** copy the error and stop.

## Step 7: Report to me

- The three tables from cell 5 (copy them as text).
- Whether the image grids from cell 6 rendered.
- That `results_part3.zip` downloaded.
- Anything that went wrong, and roughly when.

Don't export or print the notebook; I'll do the PDF myself.
