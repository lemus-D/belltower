import json, subprocess, time, urllib.parse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; mf = ROOT / "manifest_open.json"
m = json.loads(mf.read_text())
for n, x in enumerate(m):
    if x["file"]: continue
    url = x["url"].split("?")[0]
    ext = Path(urllib.parse.urlparse(url).path).suffix.lower() or ".jpg"
    out = ROOT / "raw" / f'{x["src"]}_{n:03d}{ext}'
    for i in range(5):
        time.sleep(20 * (i + 1))
        r = subprocess.run(["curl", "-sfL", "--max-time", "180", "-A", "belltower-recon/1.0 (personal photogrammetry)", "-o", str(out), url])
        if r.returncode == 0: x["file"] = out.name; print("ok", out.name, flush=True); break
        print("fail", r.returncode, url[-60:], flush=True)
    mf.write_text(json.dumps(m, indent=1))
