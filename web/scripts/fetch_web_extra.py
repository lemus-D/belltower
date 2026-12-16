"""Download extra web-search image URLs (collected from Bing Images in the browser) listed in web/web_urls_browser.txt."""
import json, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"
mf = ROOT / "manifest_web.json"
man = json.loads(mf.read_text()); have = {x["url"] for x in man}
n = len(man); add = 0
for u in (ROOT / "web_urls_browser.txt").read_text().split():
    if u in have:
        continue
    have.add(u)
    out = ROOT / "raw_web" / f"web_{n:03d}.img"
    r = subprocess.run(["curl", "-sfL", "--compressed", "--max-time", "60", "-A", UA, "-o", str(out), u])
    ok = r.returncode == 0 and out.exists() and out.stat().st_size > 20000
    if not ok and out.exists():
        out.unlink()
    man.append(dict(src="web", url=u, page=None, title=None, query="bing (browser)",
                    license="unknown (web, personal use only)", file=out.name if ok else None))
    n += 1; add += ok
mf.write_text(json.dumps(man, indent=1))
print("added", add, "total files", sum(1 for x in man if x["file"]))
