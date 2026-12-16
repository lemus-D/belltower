"""HW6 Parts 2-3: train Nerfacto on the belltower with one COLMAP result's cameras, then evaluate.

Usage:
  python hw6_scene.py --transforms transforms_c1.json --exp c1 [--steps 15000] [--rays 4096]
                      [--train-list FILE] [--seen-list FILE] [--novel-only] [--skip-eval]

  --train-list  JSON list of image names to train on (Part 3: K images); default = all train images
  --seen-list   JSON list of training images to score as "seen" (Part 3: Full N is scored on the
                Random K images); default = every training image
  --novel-only  score only the test views (fast, for hyperparameter search)
  --eval-from   name of a finished run (e.g. tune_10k_4096): rebuild it with the same --transforms /
                --train-list / settings, load its saved weights and score it without training again

Inputs come from nerf_inputs/ (built locally by prep_nerf_inputs.py from the three COLMAP models):
cameras are already converted to Nerfstudio's convention and normalised (training cameras only),
so the dataparser applies no further orientation, centring or scaling.
Results (metrics for every view + GT/predicted images for 3 seen and 3 novel views, one per video
clip) are saved to results_<exp>.npz.
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

WORK = Path(__file__).resolve().parent
SCENE = WORK / "nerf_inputs"
SEED = 42


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transforms", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--eval-from", help="name of a finished run (folder in runs/): load its weights, skip training")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--rays", type=int, default=4096)
    ap.add_argument("--train-list")
    ap.add_argument("--seen-list")
    ap.add_argument("--novel-only", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    return ap.parse_args()


def make_transforms(args):
    """Copy the chosen camera file, optionally restricting the training images (Part 3)."""
    meta = json.loads((SCENE / args.transforms).read_text())
    if args.train_list:
        train = json.loads(Path(args.train_list).read_text())
        meta["train_filenames"] = [f"images/{n}" for n in train]
        meta["val_filenames"] = meta["train_filenames"][:1]
    train_names = {Path(p).name for p in meta["train_filenames"]}
    test_names = {Path(p).name for p in meta["test_filenames"]}
    assert not train_names & test_names, "training and test images overlap"
    print(f"{args.exp}: {len(train_names)} training images, {len(test_names)} test images", flush=True)
    path = SCENE / f"transforms_run_{args.exp}.json"
    path.write_text(json.dumps(meta))
    return path


def train(transforms, args):
    import torch
    from nerfstudio.configs.method_configs import method_configs
    from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManagerConfig
    from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig

    steps = args.steps
    config = copy.deepcopy(method_configs["nerfacto"])
    config.output_dir = WORK / "runs"
    config.experiment_name, config.timestamp = args.exp, "final"
    config.vis = "tensorboard"
    config.logging.local_writer.enable = False
    config.machine.seed = SEED
    config.max_num_iterations = steps
    config.steps_per_save = steps
    config.save_only_latest_checkpoint = True
    config.steps_per_eval_batch = config.steps_per_eval_image = config.steps_per_eval_all_images = steps + 1
    config.pipeline.datamanager = VanillaDataManagerConfig(
        dataparser=NerfstudioDataParserConfig(data=transforms, downscale_factor=1, orientation_method="none",
                                              center_method="none", auto_scale_poses=False),
        train_num_rays_per_batch=args.rays, eval_num_rays_per_batch=args.rays)
    model = config.pipeline.model
    model.implementation = "torch"
    model.camera_optimizer.mode = "off"      # required: use COLMAP's poses as they are
    model.use_appearance_embedding = False   # required
    model.eval_num_rays_per_chunk = 4096
    # Outdoor, unbounded scene: keep Nerfacto's default background ("last_sample") and scene
    # contraction; the tower sits at the origin and the farthest training camera at distance 1.

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if args.eval_from:
        # Re-score a finished run: same settings as above, weights from its saved checkpoint, no training.
        config.load_dir = WORK / "runs" / args.eval_from / "nerfacto" / "final" / "nerfstudio_models"
        assert list(config.load_dir.glob("step-*.ckpt")), f"no checkpoint in {config.load_dir}"
    trainer = config.setup(local_rank=0, world_size=1)
    trainer.setup()
    if args.eval_from:
        print(f"{args.exp}: loaded the trained model of run '{args.eval_from}', no training", flush=True)
        return config, trainer.pipeline.model
    iteration = trainer.train_iteration

    def train_iteration(step):
        loss, loss_dict, metrics_dict = iteration(step)
        if (step + 1) % 100 == 0 or step + 1 == steps:
            print(f"PROGRESS {step + 1} {steps} {loss.item():.5f}", flush=True)
        return loss, loss_dict, metrics_dict

    trainer.train_iteration = train_iteration
    t0 = time.time()
    trainer.train()
    print(f"training: {steps} steps x {args.rays} rays in {(time.time() - t0) / 60:.1f} min", flush=True)
    return config, trainer.pipeline.model


def display_picks(names):
    """One view per video clip (the middle one), so the figure covers all three orbits."""
    picks = []
    for clip in sorted({n.rsplit("_", 1)[0] for n in names}):
        idx = [i for i, n in enumerate(names) if n.startswith(clip)]
        picks.append(idx[len(idx) // 2])
    return picks[:3]


def evaluate(config, model, args):
    import torch
    import lpips
    from skimage.metrics import structural_similarity

    model.eval()
    model.collider.reset_near_plane = False  # keep the training near plane (see notebook note)
    perceptual = lpips.LPIPS(net="alex").to(model.device)
    parser = config.pipeline.datamanager.dataparser.setup()
    seen_only = set(json.loads(Path(args.seen_list).read_text())) if args.seen_list else None

    res = {k: [] for k in ("split", "name", "psnr", "ssim", "lpips")}
    disp = {k: [] for k in ("split", "name", "gt", "pred", "psnr")}
    splits = (("novel", "test"),) if args.novel_only else (("seen", "train"), ("novel", "test"))
    for split, ns_split in splits:
        outputs = parser.get_dataparser_outputs(split=ns_split)
        cameras = outputs.cameras.to(model.device)
        names = [Path(p).name for p in outputs.image_filenames]
        todo = [i for i, n in enumerate(names) if split == "novel" or seen_only is None or n in seen_only]
        picks = {todo[j] for j in display_picks([names[i] for i in todo])}
        t0 = time.time()
        for i in todo:
            gt = np.asarray(Image.open(outputs.image_filenames[i]).convert("RGB"), dtype=np.float32) / 255
            with torch.no_grad():
                pred = model.get_outputs_for_camera(cameras[i:i + 1])["rgb"].float().clamp(0, 1)
                gt_t = torch.from_numpy(gt).to(model.device)
                lp = perceptual(pred.permute(2, 0, 1)[None] * 2 - 1, gt_t.permute(2, 0, 1)[None] * 2 - 1).item()
            pred = pred.cpu().numpy()
            psnr = -10 * np.log10(np.mean((pred - gt) ** 2))
            res["split"].append(split)
            res["name"].append(names[i])
            res["psnr"].append(psnr)
            res["ssim"].append(structural_similarity(gt, pred, channel_axis=-1, data_range=1.0))
            res["lpips"].append(lp)
            if i in picks:
                disp["split"].append(split)
                disp["name"].append(names[i])
                disp["gt"].append(np.round(gt * 255).astype(np.uint8))
                disp["pred"].append(np.round(pred * 255).astype(np.uint8))
                disp["psnr"].append(psnr)
        n = len(todo)
        mean = {m: np.mean(res[m][-n:]) for m in ("psnr", "ssim", "lpips")}
        print(f"{args.exp} {split}: {n} views, PSNR {mean['psnr']:.2f}, SSIM {mean['ssim']:.4f}, "
              f"LPIPS {mean['lpips']:.4f}  ({time.time() - t0:.0f} s)", flush=True)
    out = {k: np.array(v) for k, v in res.items()}
    out.update({f"disp_{k}": np.array(v) for k, v in disp.items()})
    np.savez_compressed(WORK / f"results_{args.exp}.npz", **out)


if __name__ == "__main__":
    args = parse_args()
    config, model = train(make_transforms(args), args)
    if not args.skip_eval:
        evaluate(config, model, args)
