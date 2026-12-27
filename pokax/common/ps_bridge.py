"""Pokémon Showdown bridges backed by native Rust `ShowdownAdapter` + `Tracker`.

Provides:
1. `ShowdownRefClient` + `run_pkai_match_on_showdown`: direct subprocess RPC bridge to the
   pinned `refsim/server.js` Showdown oracle for bit-exact differential verification.
2. `ShowdownServerBot`: zero-dependency RFC-6455 async WebSocket client for live play on a
   guest server or with a Showdown login assertion over WSS.
3. `pack_showdown_team`: lightweight Showdown export -> packed `/utm` team encoder.

Zero Python protocol parsing in the live battle loop — every room log chunk & `|request|`
JSON payload is fed directly into native Rust `ShowdownAdapter` + `Tracker`.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import http.client
import json
import logging
import os
import re
import ssl
import struct
import subprocess
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlencode, urlparse

import numpy as np

from pokax._core import Dex, Tracker
from pokax._core.pkai import ShowdownAdapter
from pokax.arena import Actor
from pokax.common.constants import format_json_path
from pokax.common.env import load_dex
from pokax.singles_63.observation import decode_single_obs

logger = logging.getLogger(__name__)

_MAX_CHOICE_RETRIES = 8
_TRAPPING_META_CACHE: Dict[str, Dict[str, Any]] = {}


def _get_trapping_metadata(format_id: str) -> Dict[str, Any]:
    """Load 1-based Dex ID metadata needed for public Shadow Tag mask alignment."""
    if format_id in _TRAPPING_META_CACHE:
        return _TRAPPING_META_CACHE[format_id]
    try:
        raw = json.loads(format_json_path(format_id).read_text(encoding="utf-8"))
    except FileNotFoundError:
        meta: Dict[str, Any] = {
            "shadowtag_ab_id": -1,
            "runaway_ab_id": -1,
            "shedshell_it_id": -1,
            "shadowtag_species_ids": set(),
            "ghost_species_ids": set(),
        }
        _TRAPPING_META_CACHE[format_id] = meta
        return meta

    shadowtag_ab_id = -1
    runaway_ab_id = -1
    for i, ab in enumerate(raw.get("abilities") or ()):
        ab_id = ab.get("id")
        if ab_id == "shadowtag":
            shadowtag_ab_id = i + 1
        elif ab_id == "runaway":
            runaway_ab_id = i + 1

    shedshell_it_id = -1
    for i, it in enumerate(raw.get("items") or ()):
        if it.get("id") == "shedshell":
            shedshell_it_id = i + 1
            break

    shadowtag_species_ids: Set[int] = set()
    ghost_species_ids: Set[int] = set()
    for i, sp in enumerate(raw.get("species") or ()):
        sp_idx = i + 1
        types = sp.get("types") or ()
        if "Ghost" in types:
            ghost_species_ids.add(sp_idx)
        # Only mark species where Shadow Tag is the sole unrevealed ability (e.g., Gengar-Mega).
        ab_vals = {to_ps_id(v) for v in (sp.get("abilities") or {}).values()}
        if ab_vals == {"shadowtag"}:
            shadowtag_species_ids.add(sp_idx)

    meta = {
        "shadowtag_ab_id": shadowtag_ab_id,
        "runaway_ab_id": runaway_ab_id,
        "shedshell_it_id": shedshell_it_id,
        "shadowtag_species_ids": shadowtag_species_ids,
        "ghost_species_ids": ghost_species_ids,
    }
    _TRAPPING_META_CACHE[format_id] = meta
    return meta


def _align_deployment_mask(
    obs: Dict[str, Any],
    format_id: str,
    rejected_actions: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """Return a copy of `obs` with deployment Shadow Tag alignment and rejected actions masked.

    1. Shadow Tag alignment: Showdown only sends `maybeTrapped: true` for Shadow Tag (never
       `trapped: true`). In Reg M-D only `Gengar-Mega` has Shadow Tag (single ability, publicly
       broadcast Mega Evolution). Mask out switches `8..13` when the opponent's active mon has
       revealed or publicly-inferable Shadow Tag, unless our active mon is Ghost-type, holds
       `Shed Shell`, or has `Shadow Tag` / `Run Away`.
    2. Rejected actions mask: masks out any action previously rejected by Showdown on this
       decision step (plus its paired Mega/non-Mega move slot for moves `0..3` <-> `4..7`).
    """
    phase = int(obs.get("phase", 1))
    if phase == 0:
        return obs

    mask = np.asarray(obs["battle_mask"], dtype=np.bool_).copy()
    meta = _get_trapping_metadata(format_id)

    mon_ent = np.asarray(obs["pokemon_entities"])
    mon_ids = np.asarray(obs["pokemon_ids"])
    opp_active = np.flatnonzero((mon_ent[1, :, 0] > 0.5) & (mon_ent[1, :, 1] > 0.5))
    own_active = np.flatnonzero((mon_ent[0, :, 0] > 0.5) & (mon_ent[0, :, 1] > 0.5))

    if phase == 1 and len(opp_active) > 0 and len(own_active) > 0 and meta["shadowtag_ab_id"] > 0:
        o_row = mon_ids[1, int(opp_active[0])]
        o_sp, o_ab = int(o_row[0]), int(o_row[1])
        opp_has_shadowtag = (o_ab == meta["shadowtag_ab_id"]) or (
            o_ab == 0 and o_sp in meta["shadowtag_species_ids"]
        )
        if opp_has_shadowtag:
            m_row = mon_ids[0, int(own_active[0])]
            m_sp, m_ab, m_it = int(m_row[0]), int(m_row[1]), int(m_row[2])
            own_immune = (
                m_sp in meta["ghost_species_ids"]
                or m_ab == meta["shadowtag_ab_id"]
                or m_ab == meta["runaway_ab_id"]
                or (meta["shedshell_it_id"] > 0 and m_it == meta["shedshell_it_id"])
            )
            if not own_immune:
                mask[8:14] = False

    if rejected_actions:
        for rej in rejected_actions:
            if 0 <= rej < len(mask):
                mask[rej] = False
            if 0 <= rej < 4:
                mask[rej + 4] = False
            elif 4 <= rej < 8:
                mask[rej - 4] = False
        if phase == 1 and not np.any(mask):
            # If all moves & switches are disabled/rejected in Turn phase, Struggle is mandatory.
            mask[14] = True

    out = dict(obs)
    out["battle_mask"] = mask
    return out


def to_ps_id(text: str) -> str:
    """Canonical Pokémon Showdown alphanumeric lowercase identifier."""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def pack_showdown_team(team_export: str) -> str:
    """Encode a Showdown export-format team string into PS `/utm` packed format.

    If `team_export` already appears to be packed (contains `|` and no newlines),
    it is returned unchanged.
    """
    stripped = team_export.strip()
    if not stripped:
        return ""
    if "\n" not in stripped and "|" in stripped:
        return stripped

    stat_order = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")
    blocks = re.split(r"\r?\n\s*\r?\n", stripped)
    packed_mons: List[str] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue

        header = lines[0]
        item = ""
        if " @ " in header:
            header, item_part = header.split(" @ ", 1)
            item = to_ps_id(item_part)

        gender = ""
        if header.endswith(" (M)"):
            gender = "M"
            header = header[:-4].strip()
        elif header.endswith(" (F)"):
            gender = "F"
            header = header[:-4].strip()

        nickname = ""
        species = header.strip()
        m_nick = re.match(r"^(.*?)\s+\(([^()]+)\)$", species)
        if m_nick:
            nickname = m_nick.group(1).strip()
            species = m_nick.group(2).strip()

        ability = ""
        level = ""
        nature = ""
        shiny = ""
        happiness = ""
        evs = [""] * 6
        ivs = [""] * 6
        moves: List[str] = []

        for ln in lines[1:]:
            if ln.startswith("Ability:"):
                ability = to_ps_id(ln.split(":", 1)[1])
            elif ln.startswith("Level:"):
                lv = ln.split(":", 1)[1].strip()
                level = "" if lv == "100" else lv
            elif ln.startswith("Shiny:"):
                shiny = "S" if ln.split(":", 1)[1].strip().lower() == "yes" else ""
            elif ln.startswith("Happiness:"):
                hpv = ln.split(":", 1)[1].strip()
                happiness = "" if hpv == "255" else hpv
            elif ln.startswith("EVs:"):
                for part in ln.split(":", 1)[1].split("/"):
                    toks = part.strip().split()
                    if len(toks) == 2 and toks[1] in stat_order:
                        evs[stat_order.index(toks[1])] = toks[0]
            elif ln.startswith("IVs:"):
                for part in ln.split(":", 1)[1].split("/"):
                    toks = part.strip().split()
                    if len(toks) == 2 and toks[1] in stat_order:
                        ivs[stat_order.index(toks[1])] = toks[0]
            elif ln.endswith(" Nature"):
                nature = ln[:-7].strip()
            elif ln.startswith("- "):
                moves.append(to_ps_id(ln[2:]))

        species_field = species if not nickname else to_ps_id(species)
        name_field = nickname or species
        if name_field == species:
            species_field = ""
        ev_str = ",".join(evs) if any(evs) else ""
        iv_str = ",".join(ivs) if any(ivs) else ""
        fields = [
            name_field,
            species_field,
            item,
            ability,
            ",".join(moves),
            nature,
            ev_str,
            gender,
            iv_str,
            shiny,
            level,
            happiness,
        ]
        packed_mons.append("|".join(fields))

    return "]".join(packed_mons)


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

    seat_actors: List[Actor] = [
        actors[0],
        actors[1].clone() if (actors[0] is actors[1] and hasattr(actors[1], "clone")) else actors[1],
    ]
    for act in seat_actors:
        if hasattr(act, "reset"):
            act.reset()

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

            rejected: Set[int] = set()
            pending_reqs[side] = None
            accepted = False
            for attempt in range(_MAX_CHOICE_RETRIES + 1):
                cand = trackers[side].action_candidate()
                obs = decode_single_obs(trackers[side].observe_raw())
                obs = _align_deployment_mask(obs, format_id, rejected)
                snap = (
                    seat_actors[side].snapshot_state()
                    if hasattr(seat_actors[side], "snapshot_state")
                    else None
                )
                act_idx = int(seat_actors[side](obs, rngs[side]))
                choice_txt = adapters[side].index_to_showdown(cand.phase, act_idx)
                resp = client.call(
                    {"cmd": "choose", "id": battle_id, "side": side_name, "choice": choice_txt}
                )
                obs_ps = resp["obs"]
                if obs_ps["requests"]["p1"] is not None:
                    pending_reqs[0] = obs_ps["requests"]["p1"]
                if obs_ps["requests"]["p2"] is not None:
                    pending_reqs[1] = obs_ps["requests"]["p2"]
                _feed(0, obs_ps["logs"]["p1"], obs_ps["requests"]["p1"])
                _feed(1, obs_ps["logs"]["p2"], obs_ps["requests"]["p2"])

                own_err = obs_ps["errors"][side_name]
                opp_name = "p2" if side == 0 else "p1"
                if obs_ps["errors"][opp_name]:
                    logger.warning(
                        "[%s] Showdown error for %s: %s", battle_id, opp_name, obs_ps["errors"][opp_name]
                    )
                if not own_err:
                    accepted = True
                    break

                logger.warning(
                    "[%s] Showdown rejected choice '%s' (act=%d, attempt=%d) for %s: %s",
                    battle_id,
                    choice_txt,
                    act_idx,
                    attempt + 1,
                    side_name,
                    own_err,
                )
                if "[Unavailable choice]" in own_err or "[Invalid choice]" in own_err:
                    if snap is not None and hasattr(seat_actors[side], "restore_state"):
                        seat_actors[side].restore_state(snap)
                    rejected.add(act_idx)
                    if obs_ps["requests"][side_name] is not None:
                        pending_reqs[side] = None
                    if attempt >= _MAX_CHOICE_RETRIES:
                        raise RuntimeError(
                            f"Exceeded max retries ({_MAX_CHOICE_RETRIES}) for {side_name} after: {own_err}"
                        )
                    continue
                # Non-choice error: log and continue without crashing.
                accepted = True
                break

            if not accepted or obs_ps["ended"]:
                break

    client.call({"cmd": "close", "id": battle_id})
    return {
        "ended": obs_ps["ended"],
        "winner": obs_ps["winner"],
        "turns": obs_ps["turn"],
        "steps": steps,
    }


# ---------------------------------------------------------------------------
# Zero-dependency RFC-6455 async WebSocket client + Live PS Private Server Bot
# ---------------------------------------------------------------------------

_WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class _AsyncWebSocketClient:
    """Minimal stdlib RFC-6455 WebSocket client (supports `ws://` and `wss://`)."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._reader = reader
        self._writer = writer
        self._closed = False

    @classmethod
    async def connect(cls, url: str, timeout: float = 10.0) -> "_AsyncWebSocketClient":
        parsed = urlparse(url)
        if parsed.scheme not in ("ws", "wss"):
            raise ValueError(f"Unsupported WebSocket URL scheme: {url}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        ssl_ctx = ssl.create_default_context() if parsed.scheme == "wss" else None

        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_ctx), timeout=timeout
        )
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + _WS_MAGIC).encode("ascii")).digest()
        ).decode("ascii")

        req_headers = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"\r\n"
        )
        writer.write(req_headers.encode("ascii"))
        await writer.drain()

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if b"101" not in status_line:
            writer.close()
            raise ConnectionError(f"WebSocket upgrade rejected: {status_line.decode(errors='replace').strip()}")

        accept_header = ""
        while True:
            hdr = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if hdr in (b"\r\n", b"\n", b""):
                break
            text = hdr.decode("latin-1").strip()
            if ":" in text:
                k, v = text.split(":", 1)
                if k.strip().lower() == "sec-websocket-accept":
                    accept_header = v.strip()

        if accept_header != expected_accept:
            writer.close()
            raise ConnectionError("Invalid Sec-WebSocket-Accept header in WebSocket handshake")

        return cls(reader, writer)

    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self._closed:
            return
        mask = os.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length < (1 << 16):
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self._writer.write(bytes(header) + masked)
        await self._writer.drain()

    async def send_text(self, message: str) -> None:
        await self._send_frame(0x1, message.encode("utf-8"))

    async def recv_text(self, timeout: Optional[float] = None) -> Optional[str]:
        """Receive next text frame (auto-handling pings & fragmented frames). Returns None on close."""
        chunks: List[bytes] = []
        awaiting_pong = False
        while True:
            try:
                head = await asyncio.wait_for(self._reader.readexactly(2), timeout=timeout)
            except asyncio.TimeoutError:
                if awaiting_pong or chunks:
                    raise
                await asyncio.wait_for(self._send_frame(0x9, b"pokax"), timeout)
                awaiting_pong = True
                continue
            except (asyncio.IncompleteReadError, ConnectionError):
                return None
            awaiting_pong = False
            b0, b1 = head[0], head[1]
            fin = (b0 & 0x80) != 0
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F
            async with asyncio.timeout(timeout):
                if length == 126:
                    length = struct.unpack("!H", await self._reader.readexactly(2))[0]
                elif length == 127:
                    length = struct.unpack("!Q", await self._reader.readexactly(8))[0]
                mask_key = await self._reader.readexactly(4) if masked else b""
                data = await self._reader.readexactly(length) if length > 0 else b""
            if masked:
                data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))

            if opcode == 0x8:  # Close
                await self.close()
                return None
            if opcode == 0x9:  # Ping
                await self._send_frame(0xA, data)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode in (0x1, 0x2, 0x0):
                chunks.append(data)
                if fin:
                    return b"".join(chunks).decode("utf-8", errors="replace")

    async def close(self) -> None:
        if not self._closed:
            try:
                await self._send_frame(0x8, b"")
            except Exception:
                pass
            self._closed = True
            self._writer.close()
            try:
                await self._writer.wait_closed()
            except Exception:
                pass


@dataclass(frozen=True)
class ServerMatchResult:
    """Outcome summary of one live battle on a local Pokémon Showdown server."""

    room_id: str
    side: int
    format_id: str
    winner_name: Optional[str]
    won: Optional[bool]
    turns: int
    steps: int


class _LiveRoomSession:
    """Per-room native Rust `ShowdownAdapter` + `Tracker` + isolated actor state."""

    def __init__(self, room_id: str, format_id: str, dex: Dex, bot_user_id: str, actor: Actor):
        self.room_id = room_id
        self.format_id = format_id
        self.dex = dex
        self.bot_user_id = bot_user_id
        self.actor: Actor = actor.clone() if hasattr(actor, "clone") else actor
        if hasattr(self.actor, "reset"):
            self.actor.reset()
        self.side: Optional[int] = None
        self.adapter: Optional[ShowdownAdapter] = None
        self.tracker: Optional[Tracker] = None
        self.buffered_lines: List[str] = []
        self.pending_request_json: Optional[str] = None
        self.last_rqid: Optional[int] = None
        self.turns: int = 0
        self.steps: int = 0
        self.ended: bool = False
        self.winner_name: Optional[str] = None
        self.last_action_idx: Optional[int] = None
        self.pre_action_actor_state: Any = None
        self.rejected_actions: Set[int] = set()
        self.awaiting_retry_request: bool = False
        self.retry_count: int = 0
        self.timer_requested = False

    def ensure_initialized(self, side: int) -> None:
        if self.side is not None:
            return
        self.side = side
        self.adapter = ShowdownAdapter(side, format_id=self.format_id)
        self.tracker = Tracker(self.dex, side)
        if self.buffered_lines:
            self.adapter.feed_tracker(self.tracker, self.buffered_lines, None)
            self.buffered_lines.clear()


def _login_assertion(username: str, password: str, challenge: str, timeout: float) -> str:
    """Exchange the server challenge at the fixed HTTPS login endpoint without redirects."""
    body = urlencode({"name": username, "pass": password, "challstr": challenge})
    conn = http.client.HTTPSConnection("play.pokemonshowdown.com", timeout=timeout)
    try:
        conn.request("POST", "/api/login", body, {"Content-Type": "application/x-www-form-urlencoded"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"Showdown login returned HTTP {response.status}")
        try:
            data = json.loads(response.read().decode().removeprefix("]"))
        except ValueError:
            raise ValueError("invalid Showdown login response") from None
        token = data.get("assertion") if isinstance(data, dict) else None
        if not isinstance(token, str) or not token or token.startswith(";") or "\n" in token or "\r" in token:
            raise ValueError("Showdown login failed")
        return token
    finally:
        conn.close()


class ShowdownServerBot:
    """Guest or authenticated WebSocket play with one isolated tracker per battle."""

    def __init__(
        self,
        username: str,
        actor: Actor,
        team: str | list[str],
        *,
        log_dir: Optional[Path] = None,
        server_url: str = "ws://127.0.0.1:8000/showdown/websocket",
        format_id: str = "gen9championsbssregmd",
        dex: Optional[Dex] = None,
        seed: int = 0,
        password: Optional[str] = None,
    ):
        if password is not None and urlparse(server_url).scheme != "wss":
            raise ValueError("authenticated play requires wss://")
        self._password = password
        self.username = username
        self.user_id = to_ps_id(username)
        self.actor = actor
        teams = [team] if isinstance(team, str) else team
        if not teams or not all(t.strip() for t in teams):
            raise ValueError("expected at least one nonempty team")
        self._teams = cycle([pack_showdown_team(t) for t in teams])
        self.log_dir = log_dir
        if log_dir:
            log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.server_url = server_url
        self.format_id = format_id
        self.dex = dex if dex is not None else load_dex(format_id)
        self.rng = np.random.default_rng(seed)

    async def _send_room(self, ws: _AsyncWebSocketClient, room_id: str, cmd: str) -> None:
        if any(ch in room_id or ch in cmd for ch in ("\n", "\r")):
            raise ValueError("expected a single Showdown command")
        prefix = f"{room_id}|" if room_id else "|"
        await ws.send_text(f"{prefix}{cmd}")

    async def _handle_battle_chunk(
        self,
        ws: _AsyncWebSocketClient,
        room_id: str,
        lines: List[str],
        rooms: Dict[str, _LiveRoomSession],
        completed: List[ServerMatchResult],
    ) -> None:
        sess = rooms.get(room_id)
        if sess is None:
            sess = _LiveRoomSession(room_id, self.format_id, self.dex, self.user_id, self.actor)
            rooms[room_id] = sess

        log_lines: List[str] = []
        req_json: Optional[str] = None
        saw_unavailable_error = False
        saw_invalid_choice_error = False
        prev_rqid = sess.last_rqid
        new_rqid: Optional[int] = None
        for ln in lines:
            if not ln:
                continue
            if ln.startswith("|player|"):
                parts = ln.split("|")
                if len(parts) >= 4 and parts[3]:
                    if to_ps_id(parts[3]) == self.user_id:
                        sess.ensure_initialized(0 if parts[2] == "p1" else 1)
                log_lines.append(ln)
            elif ln.startswith("|request|"):
                payload = ln[len("|request|") :].strip()
                if payload:
                    req_obj = json.loads(payload)
                    if not req_obj:
                        continue
                    side_id = (req_obj.get("side") or {}).get("id")
                    if side_id in ("p1", "p2"):
                        sess.ensure_initialized(0 if side_id == "p1" else 1)
                    new_rqid = req_obj.get("rqid")
                    sess.last_rqid = new_rqid
                    req_json = payload
            elif ln.startswith("|turn|"):
                try:
                    sess.turns = int(ln.split("|")[2])
                except (IndexError, ValueError):
                    pass
                log_lines.append(ln)
            elif ln.startswith("|win|"):
                parts = ln.split("|")
                sess.winner_name = parts[2] if len(parts) >= 3 else ""
                sess.ended = True
                log_lines.append(ln)
            elif ln == "|tie" or ln.startswith("|tie|"):
                sess.winner_name = None
                sess.ended = True
                log_lines.append(ln)
            elif ln.startswith("|error|"):
                logger.warning("[%s] Showdown error in %s: %s", self.username, room_id, ln)
                if "[Unavailable choice]" in ln:
                    saw_unavailable_error = True
                    if sess.last_action_idx is not None:
                        sess.rejected_actions.add(sess.last_action_idx)
                    if sess.pre_action_actor_state is not None and hasattr(
                        sess.actor, "restore_state"
                    ):
                        sess.actor.restore_state(sess.pre_action_actor_state)
                        sess.pre_action_actor_state = None
                    sess.awaiting_retry_request = True
                elif "[Invalid choice]" in ln:
                    saw_invalid_choice_error = True
                    if sess.last_action_idx is not None:
                        sess.rejected_actions.add(sess.last_action_idx)
                    if sess.pre_action_actor_state is not None and hasattr(
                        sess.actor, "restore_state"
                    ):
                        sess.actor.restore_state(sess.pre_action_actor_state)
                        sess.pre_action_actor_state = None
            else:
                log_lines.append(ln)

        if sess.side is None:
            sess.buffered_lines.extend(log_lines)
            if req_json is not None:
                sess.pending_request_json = req_json
            return

        # Clear rejection state only when advancing to a fresh decision request (not an error retry).
        is_fresh_request = (
            req_json is not None
            and not saw_unavailable_error
            and not saw_invalid_choice_error
            and not sess.awaiting_retry_request
            and (new_rqid != prev_rqid or new_rqid is None)
        )
        if is_fresh_request:
            sess.rejected_actions.clear()
            sess.retry_count = 0
            sess.last_action_idx = None
            sess.pre_action_actor_state = None

        assert sess.adapter is not None and sess.tracker is not None
        active_req = req_json or sess.pending_request_json
        sess.pending_request_json = None
        sess.adapter.feed_tracker(sess.tracker, log_lines, active_req)

        if sess.ended:
            won: Optional[bool] = None
            if sess.winner_name is not None:
                won = to_ps_id(sess.winner_name) == self.user_id
            completed.append(
                ServerMatchResult(
                    room_id=room_id,
                    side=sess.side,
                    format_id=sess.format_id,
                    winner_name=sess.winner_name,
                    won=won,
                    turns=sess.turns,
                    steps=sess.steps,
                )
            )
            await self._send_room(ws, "", f"/leave {room_id}")
            rooms.pop(room_id, None)
            return

        if any(line.startswith("|sentchoice|") for line in lines):
            return
        should_retry_invalid = (
            saw_invalid_choice_error
            and not saw_unavailable_error
            and sess.last_action_idx is not None
            and sess.retry_count < _MAX_CHOICE_RETRIES
        )
        should_retry_unavailable = (
            sess.awaiting_retry_request
            and active_req is not None
            and sess.retry_count < _MAX_CHOICE_RETRIES
        )

        cand = sess.tracker.action_candidate()
        if ((active_req is not None and not sess.awaiting_retry_request) or should_retry_unavailable or should_retry_invalid) and cand.can_act:
            if should_retry_unavailable or should_retry_invalid:
                sess.retry_count += 1
            sess.awaiting_retry_request = False
            obs = decode_single_obs(sess.tracker.observe_raw())
            obs = _align_deployment_mask(obs, self.format_id, sess.rejected_actions)
            if cand.phase != 0 and not np.any(obs["battle_mask"]):
                logger.warning(
                    "[%s] No legal battle actions left in %s after masking rejected=%s; skipping send",
                    self.username,
                    room_id,
                    sorted(sess.rejected_actions),
                )
                return
            sess.pre_action_actor_state = (
                sess.actor.snapshot_state() if hasattr(sess.actor, "snapshot_state") else None
            )
            act_idx = int(sess.actor(obs, self.rng))
            sess.last_action_idx = act_idx
            choice = sess.adapter.index_to_showdown(cand.phase, act_idx)
            sess.steps += 1
            if sess.last_rqid is not None:
                await self._send_room(ws, room_id, f"/choose {choice}|{sess.last_rqid}")
            else:
                await self._send_room(ws, room_id, f"/choose {choice}")

    async def _start_game(self, ws, challenge_user, search):
        if search or challenge_user:
            await self._send_room(ws, "", f"/utm {next(self._teams)}")
            command = f"/search {self.format_id}" if search else f"/challenge {challenge_user}, {self.format_id}"
            await self._send_room(ws, "", command)

    async def run(
        self,
        *,
        challenge_user: Optional[str] = None,
        max_games: int = 1,
        timeout: float = 60.0,
        search: bool = False,
        timer: bool = False,
        reconnects: int = 0,
        ready: Optional[asyncio.Event] = None,
    ) -> List[ServerMatchResult]:
        """Play sequential games, optionally rejoining active rooms after connection loss."""
        if search and challenge_user:
            raise ValueError("choose either search or challenge_user")
        if reconnects < 0 or max_games < 1 or timeout <= 0:
            raise ValueError("invalid reconnect count, game count or timeout")
        completed: List[ServerMatchResult] = []
        active: Dict[str, int] = {}
        for attempt in range(reconnects + 1):
            if attempt:
                await asyncio.sleep(min(2 ** (attempt - 1), 15))
            ws = None
            try:
                ws = await _AsyncWebSocketClient.connect(self.server_url, timeout=timeout)
                # A rejoin supplies a fresh battle history. Rebuild the tracker once from that history.
                rooms: Dict[str, _LiveRoomSession] = {}
                logged_in = False
                pending = False
                while len(completed) < max_games:
                    if logged_in and not active:
                        # recv_text handles idle queue heartbeats without cancelling a partial frame.
                        raw = await ws.recv_text(timeout=timeout)
                    else:
                        raw = await asyncio.wait_for(ws.recv_text(timeout=timeout), timeout)
                    if raw is None:
                        raise ConnectionError("Showdown disconnected before match completion")
                    lines = raw.splitlines()
                    if not lines:
                        continue
                    room_id = lines.pop(0)[1:].strip() if lines[0].startswith(">") else ""
                    if room_id.startswith("battle-"):
                        if not re.fullmatch(r"battle-[a-zA-Z0-9-]+", room_id):
                            raise ValueError("invalid battle room ID")
                        if self.log_dir:
                            path = self.log_dir / f"{room_id}.log"
                            with path.open("a", encoding="utf-8") as stream:
                                print(raw, file=stream)
                        if any(line.startswith("|noinit|") for line in lines):
                            rooms.pop(room_id, None)
                            if active.pop(room_id, None) is not None and not active:
                                pending = False
                                await self._start_game(ws, challenge_user, search)
                            continue
                        if any(r.room_id == room_id for r in completed):
                            continue
                        if room_id not in rooms:
                            session = _LiveRoomSession(room_id, self.format_id, self.dex, self.user_id, self.actor)
                            session.steps = active.get(room_id, 0)
                            rooms[room_id] = session
                        active[room_id] = rooms[room_id].steps
                        previous = len(completed)
                        await self._handle_battle_chunk(ws, room_id, lines, rooms, completed)
                        if len(completed) > previous:
                            active.pop(room_id)
                            pending = False
                            if len(completed) < max_games and not active:
                                await self._start_game(ws, challenge_user, search)
                        else:
                            active[room_id] = rooms[room_id].steps
                        if timer and room_id in rooms and rooms[room_id].side is not None and not rooms[room_id].timer_requested:
                            await self._send_room(ws, room_id, "/timer on")
                            rooms[room_id].timer_requested = True
                        continue
                    if room_id:
                        continue
                    for ln in lines:
                        if ln.startswith("|challstr|") and not logged_in:
                            command = f"/trn {self.username},0"
                            if self._password is not None:
                                assertion = await asyncio.to_thread(
                                    _login_assertion, self.username, self._password, ln.split("|", 2)[2], timeout
                                )
                                command += "," + assertion
                            await self._send_room(ws, "", command)
                        elif ln.startswith("|nametaken|"):
                            raise ValueError("Showdown rejected the username or login assertion")
                        elif ln.startswith("|updateuser|") and not logged_in:
                            parts = ln.split("|")
                            if len(parts) < 4 or parts[3] != "1" or to_ps_id(parts[2].split("@")[0]) != self.user_id:
                                continue
                            logged_in = True
                            if ready is not None:
                                ready.set()
                            if active:
                                for room in sorted(active):
                                    await self._send_room(ws, "", f"/join {room}")
                            else:
                                await self._start_game(ws, challenge_user, search)
                        elif logged_in and not (challenge_user or search or active):
                            if ln.startswith("|updatechallenges|"):
                                info = json.loads(ln[len("|updatechallenges|") :] or "{}")
                                incoming = info.get("challengesFrom") or {}
                                if not any(fmt == self.format_id for fmt in incoming.values()):
                                    pending = False
                                    continue
                            elif ln.startswith("|pm|"):
                                # Current Showdown sends /challenge FORMAT|builder|... to both users.
                                parts = ln.split("|", 5)
                                if len(parts) < 5 or to_ps_id(parts[3]) != self.user_id:
                                    continue
                                if parts[4] == "/challenge":
                                    pending = False
                                    continue
                                if not parts[4].startswith("/challenge "):
                                    continue
                                incoming = {parts[2]: parts[4].removeprefix("/challenge ")}
                            else:
                                continue
                            if pending:
                                continue
                            for challenger, fmt in incoming.items():
                                if fmt == self.format_id:
                                    await self._send_room(ws, "", f"/utm {next(self._teams)}")
                                    await self._send_room(ws, "", f"/accept {to_ps_id(challenger)}")
                                    pending = True
                                    break
                return completed
            except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError):
                for result in completed:
                    active.pop(result.room_id, None)
                if len(completed) >= max_games:
                    return completed
                if attempt == reconnects:
                    raise
            finally:
                if ws is not None:
                    await ws.close()
        return completed


__all__ = [
    "ServerMatchResult",
    "ShowdownRefClient",
    "ShowdownServerBot",
    "_align_deployment_mask",
    "pack_showdown_team",
    "run_pkai_match_on_showdown",
    "to_ps_id",
]
