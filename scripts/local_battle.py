"""Launch a local Showdown client, server and checkpoint opponent."""

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from setup_ps_client import setup_client

import pokax
from pokax.common.constants import default_teams_dir
from pokax.common.ps_bridge import ShowdownServerBot, pack_showdown_team
from pokax.rl.eval import make_actor_from_checkpoint

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "third_party/pokemon-showdown"
FORMAT_JSON = ROOT / "pokax/data/formats/gen9championsbssregmd.json"
DEFAULT_CHECKPOINT = ROOT / "dist/cpu-smoke/step_000500.npz"
WEIGHTS_REPO = "pokax/weights"
WEIGHTS_TAG = "demo-checkpoint-v1"
WEIGHTS_ASSET = "step_000500.npz"
DEFAULT_CHECKPOINT_SHA256 = "fd4df35b5e65a8afc173b7cf0a84bef9c523e6846ca626462b8fa3fafe3e7a7b"


def _download_private_release_asset(token: str, dest: Path) -> None:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "pokax-local-battle",
    }
    meta_req = urllib.request.Request(
        f"https://api.github.com/repos/{WEIGHTS_REPO}/releases/tags/{WEIGHTS_TAG}",
        headers=headers,
    )
    with urllib.request.urlopen(meta_req, timeout=30) as resp:
        release = json.loads(resp.read().decode("utf-8"))
    asset_url = next((a["url"] for a in release.get("assets", []) if a.get("name") == WEIGHTS_ASSET), None)
    if not asset_url:
        raise RuntimeError(f"Asset {WEIGHTS_ASSET} not found in {WEIGHTS_REPO}@{WEIGHTS_TAG}")

    class _StripAuthOnRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, hdrs, newurl):
            redirected = super().redirect_request(req, fp, code, msg, hdrs, newurl)
            if redirected is not None:
                redirected.remove_header("Authorization")
            return redirected

    opener = urllib.request.build_opener(_StripAuthOnRedirect)
    asset_req = urllib.request.Request(
        asset_url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/octet-stream",
            "User-Agent": "pokax-local-battle",
        },
    )
    with opener.open(asset_req, timeout=600) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)


def ensure_default_checkpoint(path: Path) -> None:
    if path.is_file() or path.resolve() != DEFAULT_CHECKPOINT.resolve():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading checkpoint from private repo {WEIGHTS_REPO} ({WEIGHTS_TAG}) ...", flush=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        if shutil.which("gh"):
            res = subprocess.run(
                [
                    "gh",
                    "release",
                    "download",
                    WEIGHTS_TAG,
                    "--repo",
                    WEIGHTS_REPO,
                    "--pattern",
                    WEIGHTS_ASSET,
                    "--output",
                    str(tmp),
                    "--clobber",
                ],
                check=False,
            )
            if res.returncode != 0:
                if token:
                    _download_private_release_asset(token, tmp)
                else:
                    raise RuntimeError(
                        f"Could not download {WEIGHTS_ASSET} from private repo {WEIGHTS_REPO}. "
                        "Authenticate with `gh auth login` (or set GH_TOKEN), or pass `--checkpoint PATH`."
                    )
        elif token:
            _download_private_release_asset(token, tmp)
        else:
            raise RuntimeError(
                f"Default checkpoint missing: {path}. "
                f"Weights are stored in private repo {WEIGHTS_REPO}; authenticate with `gh auth login` "
                "(or set GH_TOKEN with repo access), or pass `--checkpoint PATH`."
            )
        digest = hashlib.sha256()
        with tmp.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != DEFAULT_CHECKPOINT_SHA256:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {digest.hexdigest()}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


async def serve(args, env, actor, teams):
    url = f"http://127.0.0.1:{args.port}/"
    log_dir = ROOT / "battle-logs/local" / datetime.now().strftime("%Y%m%d-%H%M%S")
    bot = ShowdownServerBot(
        "Pokax",
        actor,
        teams,
        dex=env.dex,
        log_dir=log_dir,
        server_url=f"ws://127.0.0.1:{args.port}/showdown/websocket",
    )
    exports = {
        p.stem.replace("_", " "): pack_showdown_team(p.read_text())
        for split in ("regmd_eval", "regmd_train")
        for p in sorted(default_teams_dir(split).glob("*.txt"))
    }
    proc = await asyncio.create_subprocess_exec(
        "node",
        ROOT / "scripts/local_ps.cjs",
        str(args.port),
        cwd=SERVER,
        env={
            **os.environ,
            "POKAX_TEAMS": json.dumps(exports),
            "POKAX_LOG_DIR": str(log_dir),
            "POKAX_PYTHON": sys.executable,
        },
        stdout=asyncio.subprocess.PIPE,
    )
    tasks = []
    try:
        async with asyncio.timeout(45):
            while line := await proc.stdout.readline():
                print(line.decode().rstrip())
                if f"now listening on 127.0.0.1:{args.port}".encode() in line:
                    break
            else:
                raise RuntimeError("Showdown failed to start")
        ready = asyncio.Event()
        play = asyncio.create_task(bot.run(max_games=1_000_000, reconnects=3, ready=ready))
        server = asyncio.create_task(proc.wait())
        login = asyncio.create_task(ready.wait())
        output = asyncio.create_task(drain(proc.stdout))
        tasks = [play, server, login, output]
        await asyncio.wait([play, server, login], return_when=asyncio.FIRST_COMPLETED, timeout=40)
        if not ready.is_set():
            if play.done():
                play.result()
            if server.done():
                raise RuntimeError(f"Showdown exited with status {server.result()}")
            raise RuntimeError("Local Pokax login failed")
        print(f"Pokax 已就绪 · {url}  选队后点击「挑战 Pokax」。按 Ctrl+C 停止。", flush=True)
        if not args.no_browser:
            await asyncio.to_thread(webbrowser.open, url)
        done, _ = await asyncio.wait([play, server], return_when=asyncio.FIRST_COMPLETED)
        if server in done:
            raise RuntimeError(f"Showdown exited with status {server.result()}")
        play.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if proc.returncode is None:
            proc.terminate()
            await proc.wait()


async def drain(stream):
    while line := await stream.readline():
        print(line.decode().rstrip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--team", type=Path, default=default_teams_dir("regmd_train"), help="Bot team or directory")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    ensure_default_checkpoint(args.checkpoint)
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint missing: {args.checkpoint}. Supply --checkpoint PATH")
    if not (SERVER / "dist/server/index.js").exists():
        subprocess.run(["bash", ROOT / "scripts/setup_showdown.sh"], cwd=ROOT, check=True)
    if not FORMAT_JSON.is_file():
        subprocess.run(["bash", ROOT / "scripts/bundle_data.sh"], cwd=ROOT, check=True)
    setup_client()
    env = pokax.make("champions_singles_regmd")
    actor = make_actor_from_checkpoint(args.checkpoint, env, greedy=not args.sample)
    paths = sorted(args.team.glob("*.txt")) if args.team.is_dir() else [args.team]
    if not paths:
        parser.error(f"No team files found in {args.team}")
    teams = [p.read_text() for p in paths]
    for team in teams:
        env.reset(team, team, seed=0, official=True)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        asyncio.run(serve(args, env, actor, teams))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
