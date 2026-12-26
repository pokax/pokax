"""Local Pokémon Showdown bridges backed by native Rust `ShowdownAdapter` + `Tracker`.

Provides:
1. `ShowdownRefClient` + `run_pkai_match_on_showdown`: direct subprocess RPC bridge to the
   pinned `refsim/server.js` Showdown oracle for bit-exact differential verification.
2. `ShowdownServerBot`: zero-dependency RFC-6455 async WebSocket client for live play on a
   local Pokémon Showdown private server (`ws://127.0.0.1:8000/showdown/websocket`).
3. `pack_showdown_team`: lightweight Showdown export -> packed `/utm` team encoder.

Zero Python protocol parsing in the live battle loop — every room log chunk & `|request|`
JSON payload is fed directly into native Rust `ShowdownAdapter` + `Tracker`.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import ssl
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

from pokax._core import Dex, Tracker
from pokax._core.pkai import ShowdownAdapter
from pokax.arena import Actor
from pokax.common.env import load_dex
from pokax.singles_63.observation import decode_single_obs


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
        while True:
            try:
                head = await asyncio.wait_for(self._reader.readexactly(2), timeout=timeout)
            except (asyncio.IncompleteReadError, ConnectionError):
                self._closed = True
                return None
            b0, b1 = head[0], head[1]
            fin = (b0 & 0x80) != 0
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F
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
            self._closed = True
            try:
                await self._send_frame(0x8, b"")
            except Exception:
                pass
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
    """Per-room native Rust `ShowdownAdapter` + `Tracker` state."""

    def __init__(self, room_id: str, format_id: str, dex: Dex, bot_user_id: str):
        self.room_id = room_id
        self.format_id = format_id
        self.dex = dex
        self.bot_user_id = bot_user_id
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

    def ensure_initialized(self, side: int) -> None:
        if self.side is not None:
            return
        self.side = side
        self.adapter = ShowdownAdapter(side, format_id=self.format_id)
        self.tracker = Tracker(self.dex, side)
        if self.buffered_lines:
            self.adapter.feed_tracker(self.tracker, self.buffered_lines, None)
            self.buffered_lines.clear()


class ShowdownServerBot:
    """Live local Pokémon Showdown private-server bot powered by Rust `ShowdownAdapter` + `Tracker`.

    Connects over RFC-6455 WebSocket (e.g. `ws://127.0.0.1:8000/showdown/websocket`),
    runs any `pokax` `Actor` or `SplitActor(preview_actor, battle_actor)` with zero
    Python protocol parsing, and supports both challenging an opponent and accepting
    incoming challenges on a local PS server.
    """

    def __init__(
        self,
        username: str,
        actor: Actor,
        team: str,
        *,
        server_url: str = "ws://127.0.0.1:8000/showdown/websocket",
        format_id: str = "gen9championsbssregmd",
        dex: Optional[Dex] = None,
        seed: int = 0,
    ):
        self.username = username
        self.user_id = to_ps_id(username)
        self.actor = actor
        self.packed_team = pack_showdown_team(team)
        self.server_url = server_url
        self.format_id = format_id
        self.dex = dex if dex is not None else load_dex(format_id)
        self.rng = np.random.default_rng(seed)

    async def _send_room(self, ws: _AsyncWebSocketClient, room_id: str, cmd: str) -> None:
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
            sess = _LiveRoomSession(room_id, self.format_id, self.dex, self.user_id)
            rooms[room_id] = sess

        log_lines: List[str] = []
        req_json: Optional[str] = None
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
                    side_id = (req_obj.get("side") or {}).get("id")
                    if side_id in ("p1", "p2"):
                        sess.ensure_initialized(0 if side_id == "p1" else 1)
                    sess.last_rqid = req_obj.get("rqid")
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
                raise RuntimeError(f"[{self.username}] Showdown error in {room_id}: {ln}")
            else:
                log_lines.append(ln)

        if sess.side is None:
            sess.buffered_lines.extend(log_lines)
            if req_json is not None:
                sess.pending_request_json = req_json
            return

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

        cand = sess.tracker.action_candidate()
        if active_req is not None and cand.can_act:
            obs = decode_single_obs(sess.tracker.observe_raw())
            act_idx = int(self.actor(obs, self.rng))
            choice = sess.adapter.index_to_showdown(cand.phase, act_idx)
            sess.steps += 1
            if sess.last_rqid is not None:
                await self._send_room(ws, room_id, f"/choose {choice}|{sess.last_rqid}")
            else:
                await self._send_room(ws, room_id, f"/choose {choice}")

    async def run(
        self,
        *,
        challenge_user: Optional[str] = None,
        max_games: int = 1,
        timeout: float = 60.0,
    ) -> List[ServerMatchResult]:
        """Connect to the local Showdown server and play `max_games` battle(s)."""
        ws = await _AsyncWebSocketClient.connect(self.server_url, timeout=timeout)
        rooms: Dict[str, _LiveRoomSession] = {}
        completed: List[ServerMatchResult] = []
        logged_in = False
        challenge_sent = False

        try:
            while len(completed) < max_games:
                raw = await ws.recv_text(timeout=timeout)
                if raw is None:
                    break
                lines = raw.splitlines()
                if not lines:
                    continue

                room_id = ""
                if lines[0].startswith(">"):
                    room_id = lines[0][1:].strip()
                    lines = lines[1:]

                if room_id.startswith("battle-"):
                    await self._handle_battle_chunk(ws, room_id, lines, rooms, completed)
                    continue

                for ln in lines:
                    if ln.startswith("|challstr|") and not logged_in:
                        # Local private Showdown server guest login (no external loginserver needed)
                        await self._send_room(ws, "", f"/trn {self.username},0")
                    elif ln.startswith("|updateuser|"):
                        parts = ln.split("|")
                        if len(parts) >= 3 and to_ps_id(parts[2]) == self.user_id:
                            logged_in = True
                            if challenge_user and not challenge_sent:
                                await self._send_room(ws, "", f"/utm {self.packed_team}")
                                await self._send_room(
                                    ws, "", f"/challenge {challenge_user}, {self.format_id}"
                                )
                                challenge_sent = True
                    elif ln.startswith("|updatechallenges|") and challenge_user is None:
                        payload = ln[len("|updatechallenges|") :].strip()
                        if payload:
                            info = json.loads(payload)
                            incoming = info.get("challengesFrom") or {}
                            for challenger, fmt in incoming.items():
                                if fmt == self.format_id:
                                    await self._send_room(ws, "", f"/utm {self.packed_team}")
                                    await self._send_room(ws, "", f"/accept {challenger}")
                                    break
        finally:
            await ws.close()

        return completed


__all__ = [
    "ServerMatchResult",
    "ShowdownRefClient",
    "ShowdownServerBot",
    "pack_showdown_team",
    "run_pkai_match_on_showdown",
    "to_ps_id",
]
