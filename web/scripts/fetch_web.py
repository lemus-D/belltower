"""Web image search (Bing; Google returned a CAPTCHA) for the Morehead-Patterson Bell Tower.
Downloads originals into web/raw_web and writes web/manifest_web.json. Stock/watermarked and print-shop sites skipped."""
import html, json, re, subprocess, time, urllib.parse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "raw_web"; OUT.mkdir(exist_ok=True)
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"
def curl(url, out=None):
    a = ["curl", "-sfL", "--compressed", "--max-time", "60", "-A", UA, url] + (["-o", str(out)] if out else [])
    r = subprocess.run(a, capture_output=True); return r.returncode, r.stdout
QS = ["Morehead-Patterson Bell Tower", "Morehead Patterson Bell Tower Chapel Hill", "UNC Bell Tower Chapel Hill",
      "UNC bell tower close up", "UNC bell tower aerial drone", "Morehead-Patterson Bell Tower colonnade",
      "UNC bell tower top spire", "UNC bell tower base arches", "UNC bell tower from Kenan stadium", "UNC bell tower photo"]
BAD = re.compile(r"alamy|gettyimages|shutterstock|dreamstime|istockphoto|depositphotos|123rf|agefotostock|stock\.adobe|vecteezy|"
                 r"pinimg|cardcow|ebay|etsy|fineartamerica|pixels\.com|displate|wayfair|tenor|envato|pond5|postcard|watercolor|"
                 r"wallpapers\.com|ncsu|uncp\.edu|uncw\.edu|moreheadstate|sketchfab|helpscout|w80_h80|/thumb/", re.I)
found = {}
for q in QS:
    for first in (1, 36, 71, 106):
        rc, b = curl(f"https://www.bing.com/images/async?q={urllib.parse.quote(q)}&first={first}&count=35&mmasync=1")
        for m in re.findall(r'class="iusc"[^>]*?\sm="([^"]+)"', b.decode("utf-8", "ignore")):
            try: d = json.loads(html.unescape(m))
            except Exception: continue
            u = d.get("murl")
            if u and u not in found and not BAD.search(u) and not BAD.search(d.get("purl", "")):
                found[u] = dict(src="web", url=u, page=d.get("purl"), title=d.get("t"), query=q, license="unknown (web, personal use only)")
        time.sleep(1)
print(len(found), "candidates", flush=True)
man = []
for n, x in enumerate(found.values()):
    out = OUT / f"web_{n:03d}.img"
    rc, _ = curl(x["url"], out)
    x["file"] = out.name if rc == 0 and out.exists() and out.stat().st_size > 20000 else None
    if not x["file"] and out.exists(): out.unlink()
    man.append(x)
(ROOT / "manifest_web.json").write_text(json.dumps(man, indent=1))
print(sum(1 for x in man if x["file"]), "downloaded")
