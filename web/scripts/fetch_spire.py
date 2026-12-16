"""Round 2: photos that show the TOP of the Morehead-Patterson Bell Tower (belfry, cupola, spire), which the
ground-level video frames see poorly. Bing image search + Openverse; skips URLs already fetched in round 1.
Downloads into web/raw_spire, writes web/manifest_spire.json."""
import html, json, re, subprocess, time, urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "raw_spire"; OUT.mkdir(exist_ok=True)
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"


def curl(url, out=None):
    a = ["curl", "-sfL", "--compressed", "--max-time", "60", "-A", UA, url] + (["-o", str(out)] if out else [])
    r = subprocess.run(a, capture_output=True); return r.returncode, r.stdout


QS = ["UNC bell tower cupola", "Morehead-Patterson Bell Tower top", "Morehead Patterson bell tower spire",
      "UNC bell tower spire close up", "UNC bell tower drone photo", "UNC bell tower aerial view",
      "Chapel Hill bell tower from above", "UNC bell tower belfry", "Morehead-Patterson Bell Tower clock",
      "UNC bell tower telephoto", "Morehead Patterson bell tower dome", "UNC campus aerial bell tower",
      "Morehead-Patterson Bell Tower restoration", "UNC bell tower climb top view", "UNC bell tower senior climb",
      "Chapel Hill bell tower sky", "UNC bell tower blue sky", "Morehead-Patterson Bell Tower Kenan Stadium aerial"]
BAD = re.compile(r"alamy|gettyimages|shutterstock|dreamstime|istockphoto|depositphotos|123rf|agefotostock|stock\.adobe|vecteezy|"
                 r"pinimg|cardcow|ebay|etsy|fineartamerica|pixels\.com|displate|wayfair|tenor|envato|pond5|postcard|watercolor|"
                 r"wallpapers\.com|ncsu|uncp\.edu|uncw\.edu|moreheadstate|sketchfab|helpscout|w80_h80|/thumb/|redbubble|"
                 r"zazzle|amazon\.|walmart|clipart|vector|drawing|illustration|logo|ornament", re.I)
seen = {x["url"] for f in ("manifest_web.json", "manifest_open.json") for x in json.loads((ROOT / f).read_text())}
found = {}
for q in QS:
    for first in (1, 36, 71):
        rc, b = curl(f"https://www.bing.com/images/async?q={urllib.parse.quote(q)}&first={first}&count=35&mmasync=1")
        for m in re.findall(r'class="iusc"[^>]*?\sm="([^"]+)"', b.decode("utf-8", "ignore")):
            try: d = json.loads(html.unescape(m))
            except Exception: continue
            u = d.get("murl")
            if u and u not in found and u not in seen and not BAD.search(u) and not BAD.search(d.get("purl", "")) \
                    and not BAD.search(d.get("t") or ""):
                found[u] = dict(src="web", url=u, page=d.get("purl"), title=d.get("t"), query=q,
                                license="unknown (web, personal use only)")
        time.sleep(1)
# Openverse (CC-licensed, mostly Flickr) with top-focused queries
KEEP = re.compile(r"bell tower|morehead|belltower|cupola|spire", re.I)
for q in ["unc bell tower top", "bell tower chapel hill cupola", "unc belltower", "morehead patterson tower",
          "chapel hill bell tower aerial", "unc campus aerial"]:
    rc, b = curl(f"https://api.openverse.org/v1/images/?q={urllib.parse.quote(q)}&page_size=20")
    try: res = json.loads(b)["results"]
    except Exception: continue
    for r in res:
        if r["url"] in seen or r["url"] in found or r["source"] == "wikimedia" or not KEEP.search(r["title"] or ""): continue
        found[r["url"]] = dict(src=r["source"], url=r["url"], page=r["foreign_landing_url"], title=r["title"], query=q,
                               license=f'CC {r["license"].upper()} {r["license_version"] or ""}'.strip(), creator=r.get("creator"))
    time.sleep(1)
print(len(found), "new candidates", flush=True)
man = []
for n, x in enumerate(found.values()):
    out = OUT / f"spire_{n:03d}.img"
    rc, _ = curl(x["url"], out)
    x["file"] = out.name if rc == 0 and out.exists() and out.stat().st_size > 20000 else None
    if not x["file"] and out.exists(): out.unlink()
    man.append(x)
(ROOT / "manifest_spire.json").write_text(json.dumps(man, indent=1))
print(sum(1 for x in man if x["file"]), "downloaded")
