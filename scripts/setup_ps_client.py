"""Cache the official Showdown browser distribution for the local server."""

import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

WEB = Path(__file__).resolve().parents[1] / "third_party/ps-web"
REVISION = "ff6bfb926cc2b8a576300ce286fad4ef7f34aa8b"
TEMPLATES = ("testclient-new.html", "testclient-old.html")
CDN = "https://play.pokemonshowdown.com/"
TEXT_LANGUAGES = ("en", "de", "es", "fr", "it", "pt", "ja", "zh-cn", "zh-tw", "ko")


def fetch(name):
    dest = WEB / name
    if dest.is_file() and dest.stat().st_size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = CDN + name
    if name in TEMPLATES:
        url = f"https://raw.githubusercontent.com/smogon/pokemon-showdown-client/{REVISION}/play.pokemonshowdown.com/{name}"
    print(f"Downloading {name}", flush=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--retry",
                "3",
                "--retry-all-errors",
                "--max-time",
                "120",
                url,
                "-o",
                tmp,
            ],
            check=True,
        )
        if not tmp.stat().st_size:
            raise ValueError(f"Empty client file: {name}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def setup_client():
    files = {
        "config/config.js",
        "favicon.ico",
        "iconbeta.png",
        "pokemonshowdownbeta.png",
        "pokemonshowdownbeta@2x.png",
        "js/client-connection-worker.js",
        "style/battle-log.css",
        "style/fonts/fontawesome-webfont.woff2",
        *(f"data/text/{lang}.js" for lang in TEXT_LANGUAGES),
    }
    for name in TEMPLATES:
        fetch(name)
        template = (WEB / name).read_text(encoding="utf-8")
        files.update(re.findall(r'(?:src|href|linkStyle\()="?(?:https://play\.pokemonshowdown\.com/)?((?:js|style|data|src)/[a-zA-Z0-9./_-]+)', template))
        files.update(re.findall(r'linkStyle\("((?:style)/[a-zA-Z0-9./_-]+)"\)', template))
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, sorted(files)))
        css = "".join(p.read_text(encoding="utf-8") for p in (WEB / "style").glob("*.css"))
        list(pool.map(fetch, sorted(set(re.findall(r"url\(\.\./(fx/[a-z0-9.-]+)\)", css)))))


if __name__ == "__main__":
    setup_client()
