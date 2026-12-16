"""Run in WSL: write ~/gsplat/examples/simple_trainer_bt.py = gsplat's simple_trainer.py + resume-from-checkpoint.
Set RESUME_CKPT=<ckpt.pt> to continue training at ckpt step + 1 (splats + appearance module restored,
LR schedulers fast-forwarded; Adam moments restart, which is harmless this late in training).
Needed because a single camera view occasionally spikes tile-intersection memory past 8 GB (CUDA OOM)."""
from pathlib import Path

src = Path("/root/gsplat/examples/simple_trainer.py").read_text()
dst = Path("/root/gsplat/examples/simple_trainer_bt.py")


def sub(old, new):
    global src
    assert src.count(old) == 1, f"patch anchor not unique/found: {old[:60]!r}"
    src = src.replace(old, new)


sub("        init_step = 0\n", "        init_step = getattr(self, '_resume_step', 0)\n")
sub("        trainloader = torch.utils.data.DataLoader(\n",
    "        for _ in range(init_step):  # resume: replay the LR schedule\n"
    "            for s in schedulers:\n"
    "                s.step()\n"
    "        trainloader = torch.utils.data.DataLoader(\n")
sub("    else:\n        runner.train()\n",
    "    else:\n"
    "        rc = os.environ.get('RESUME_CKPT')\n"
    "        if rc:\n"
    "            ck = torch.load(rc, map_location=runner.device, weights_only=True)\n"
    "            for k in runner.splats.keys():\n"
    "                runner.splats[k].data = ck['splats'][k]\n"
    "            if cfg.app_opt and 'app_module' in ck:\n"
    "                runner.app_module.load_state_dict(ck['app_module'])\n"
    "            runner._resume_step = ck['step'] + 1\n"
    "            print(f'Resumed from {rc} at step {runner._resume_step}', flush=True)\n"
    "        runner.train()\n")
dst.write_text(src)
print("wrote", dst)
