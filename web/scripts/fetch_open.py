"""Download open-licensed photos of the Morehead-Patterson Bell Tower (Wikimedia Commons + Openverse/Flickr).
Writes web/raw/<source>_<n>.<ext> and web/manifest_open.json (url, license, creator, title)."""
import json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"; RAW.mkdir(exist_ok=True)
UA = {"User-Agent": "belltower-recon/1.0 (personal photogrammetry)"}
import subprocess
def get(url, binary=False):
    for i in range(4):
        r = subprocess.run(["curl", "-sfL", "--max-time", "120", "-A", UA["User-Agent"], url], capture_output=True)
        if r.returncode == 0 and r.stdout:
            return r.stdout if binary else json.loads(r.stdout)
        print("retry", url[:90], r.returncode); time.sleep(3 * (i + 1))
    return None
SKIP = re.compile(r"\.pdf$|Kenan|Excavator|Pit view", re.I)
manifest = []
# 1. Commons: category members + full-text search, capped at 4000 px via thumb url
titles = set()
d = get("https://commons.wikimedia.org/w/api.php?action=query&list=categorymembers&cmtitle=Category:Morehead-Patterson_Bell_Tower&cmlimit=500&cmtype=file&format=json")
titles |= {m["title"] for m in d["query"]["categorymembers"]}
d = get("https://commons.wikimedia.org/w/api.php?action=query&list=search&srsearch=" + urllib.parse.quote("Morehead-Patterson Bell Tower") + "&srnamespace=6&srlimit=100&format=json")
titles |= {m["title"] for m in d["query"]["search"]}
titles = sorted(t for t in titles if not SKIP.search(t))
for i in range(0, len(titles), 40):
    chunk = titles[i:i + 40]
    q = ("https://commons.wikimedia.org/w/api.php?action=query&prop=imageinfo&iiprop=url|size|extmetadata"
         "&iiurlwidth=4000&format=json&titles=" + urllib.parse.quote("|".join(chunk)))
    for p in get(q)["query"]["pages"].values():
        ii = p["imageinfo"][0]; md = ii.get("extmetadata", {})
        url = ii.get("thumburl") or ii["url"]
        manifest.append(dict(src="commons", title=p["title"], url=url, page=ii["descriptionurl"],
                             license=md.get("LicenseShortName", {}).get("value"),
                             creator=re.sub("<[^>]+>", "", md.get("Artist", {}).get("value", ""))[:120]))
# 2. Openverse (Flickr etc.), keep only titles about this tower, skip wikimedia dupes
KEEP = re.compile(r"bell tower|morehead|high dynamic ring", re.I)
seen = set()
for q in ["morehead patterson bell tower", "unc bell tower", "chapel hill bell tower", "morehead-patterson"]:
    for page in (1, 2, 3):
        d = get(f"https://api.openverse.org/v1/images/?q={urllib.parse.quote(q)}&page_size=20&page={page}")
        if not d or "results" not in d: break
        for r in d["results"]:
            if r["id"] in seen or r["source"] == "wikimedia" or not KEEP.search(r["title"] or ""): continue
            if re.search(r"Trees|Silva|Excavation|Planting|Sanders", r["title"]): continue
            seen.add(r["id"])
            manifest.append(dict(src=r["source"], title=r["title"], url=r["url"], page=r["foreign_landing_url"],
                                 license=f'CC {r["license"].upper()} {r["license_version"] or ""}'.strip(), creator=r.get("creator")))
        time.sleep(1)
print(len(manifest), "candidates")
for n, m in enumerate(manifest):
    ext = Path(urllib.parse.urlparse(m["url"]).path).suffix.lower() or ".jpg"
    out = RAW / f'{m["src"]}_{n:03d}{ext}'
    m["file"] = out.name
    if out.exists(): continue
    b = get(m["url"], binary=True)
    if b: out.write_bytes(b); print("ok", out.name, len(b)//1024, "KB")
    else: m["file"] = None
    time.sleep(0.5)
(ROOT / "manifest_open.json").write_text(json.dumps(manifest, indent=1))
