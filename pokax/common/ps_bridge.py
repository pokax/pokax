"""Local Pokémon Showdown bridges backed by native Rust `ShowdownAdapter` + `Tracker`.

Zero Python protocol parsing and zero Python JSON dict round-trips in the live battle loop.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pokax._core import Dex, Tracker
from pokax._core.pkai import ShowdownAdapter
from pokax.arena import Actor
from pokax.singles_63.observation import decode_single_obs


class ShowdownRefClient:
    """Subprocess RPC client for `refsim/server.js` (pinned Pokémon Showdown oracle)."""

    def __init__(self, repo_root: Optional[Path] = None):
        root = repo_root or Path(__file__).resolve().parent.parent.parent
        server_js = root / "refsim" / "server.js"
        if not server_js.exists():
            raise FileNotFoundError(f"refsim/server.js not found at {server_js}")
        self._proc = subprocess.Popen(
            ["node", str(server_js)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(root),
        )

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"refsim/server.js exited unexpectedly: {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"Showdown refsim error: {resp.get('error')}")
        return resp

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()
            self._proc.wait(timeout=5)

    def __enter__(self) -> "ShowdownRefClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def run_pkai_match_on_showdown(
    client: ShowdownRefClient,
    dex: Dex,
    actors: Tuple[Actor, Actor],
    teams: Tuple[str, str],
    *,
    battle_id: str = "ps_pkai_1",
    format_id: str = "gen9championsbssregmd",
    sodium_seed: str = "sodium,0123456789abcdef0123456789abcdef",
    seed: int = 0,
    max_steps: int = 200,
) -> Dict[str, Any]:
    """Run two PkAI actors directly against real Pokémon Showdown via native Rust `ShowdownAdapter`."""
    adapters = [
        ShowdownAdapter(0, format_id=format_id),
        ShowdownAdapter(1, format_id=format_id),
    ]
    trackers = [Tracker(dex, 0), Tracker(dex, 1)]
    rngs = [np.random.default_rng(seed * 2 + 1), np.random.default_rng(seed * 2 + 2)]

    resp = client.call(
        {
            "cmd": "start",
            "id": battle_id,
            "format": format_id,
            "seed": sodium_seed,
            "p1": {"name": "P1", "team": teams[0]},
            "p2": {"name": "P2", "team": teams[1]},
        }
    )
    obs_ps = resp["obs"]
    pending_reqs: List[Optional[Dict[str, Any]]] = [obs_ps["requests"]["p1"], obs_ps["requests"]["p2"]]

    def _feed(side: int, logs: List[str], req: Optional[Dict[str, Any]]) -> None:
        req_str = None if req is None else json.dumps(req, separators=(",", ":"))
        adapters[side].feed_tracker(trackers[side], logs, req_str)

    _feed(0, obs_ps["logs"]["p1"], pending_reqs[0])
    _feed(1, obs_ps["logs"]["p2"], pending_reqs[1])

    steps = 0
    while not obs_ps["ended"] and steps < max_steps:
        steps += 1
        for side, side_name in ((0, "p1"), (1, "p2")):
            cand = trackers[side].action_candidate()
            req = pending_reqs[side]
            if req is None or not cand.can_act:
                continue
            obs = decode_single_obs(trackers[side].observe_raw())
            act_idx = int(actors[side](obs, rngs[side]))
            choice_txt = adapters[side].index_to_showdown(cand.phase, act_idx)
            pending_reqs[side] = None
            resp = client.call(
                {"cmd": "choose", "id": battle_id, "side": side_name, "choice": choice_txt}
            )
            obs_ps = resp["obs"]
            if obs_ps["errors"]["p1"] or obs_ps["errors"]["p2"]:
                raise RuntimeError(f"Showdown rejected choice '{choice_txt}': {obs_ps['errors']}")
            if obs_ps["requests"]["p1"] is not None:
                pending_reqs[0] = obs_ps["requests"]["p1"]
            if obs_ps["requests"]["p2"] is not None:
                pending_reqs[1] = obs_ps["requests"]["p2"]
            _feed(0, obs_ps["logs"]["p1"], obs_ps["requests"]["p1"])
            _feed(1, obs_ps["logs"]["p2"], obs_ps["requests"]["p2"])
            if obs_ps["ended"]:
                break

    client.call({"cmd": "close", "id": battle_id})
    return {
        "ended": obs_ps["ended"],
        "winner": obs_ps["winner"],
        "turns": obs_ps["turn"],
        "steps": steps,
    }
