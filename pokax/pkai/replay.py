"""Bidirectional replay utilities between Pokémon Showdown (.html/.json/.log) and PkAI v3.0."""

from __future__ import annotations

import gzip
import html
import json
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from pokax.pkai.io import read_pkai_jsonl
from pokax.pkai.ps_adapter import ShowdownAdapter
from pokax.pkai.schema import validate_viewer_isolation

_GZIP_MAGIC = b"\x1f\x8b"
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_TITLE_RE = re.compile(r"<title\b[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_KNOWN_REPLAY_SUFFIXES = (
    ".pkai.jsonl.zst",
    ".pkai.jsonl.gz",
    ".pkai.jsonl",
    ".pkai.zst",
    ".pkai.gz",
    ".pkai",
    ".jsonl.zst",
    ".jsonl.gz",
    ".jsonl",
    ".html.zst",
    ".html.gz",
    ".htm.zst",
    ".htm.gz",
    ".json.zst",
    ".json.gz",
    ".log.zst",
    ".log.gz",
    ".txt.zst",
    ".txt.gz",
    ".html",
    ".htm",
    ".json",
    ".log",
    ".txt",
    ".zst",
    ".gz",
)
_PROTOCOL_MARKER_PREFIXES = (
    "|player|",
    "|poke|",
    "|switch|",
    "|drag|",
    "|turn|",
    "|move|",
    "|start",
    "|teampreview",
    "|tier|",
    "|gen|",
    "|win|",
    "|tie",
    "|-damage|",
    "|faint|",
)

_HTML_LOG_PATTERNS = (
    re.compile(
        r'<script\b[^>]*class=["\'][^"\']*\bbattle-log-data\b[^"\']*["\'][^>]*>(.*?)</script>',
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r'<script\b[^>]*type=["\']text/plain["\'][^>]*class=["\'][^"\']*\blog\b[^"\']*["\'][^>]*>(.*?)</script>',
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r'<script\b[^>]*class=["\'][^"\']*\blog\b[^"\']*["\'][^>]*type=["\']text/plain["\'][^>]*>(.*?)</script>',
        re.IGNORECASE | re.DOTALL,
    ),
)
_REPLAY_ID_RE = re.compile(
    r'<input\b[^>]*name=["\']replayid["\'][^>]*value=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_REPLAY_ID_ALT_RE = re.compile(
    r'<input\b[^>]*value=["\']([^"\']+)["\'][^>]*name=["\']replayid["\']',
    re.IGNORECASE,
)

_WEATHER_TO_PS = {
    "sun": "SunnyDay",
    "rain": "RainDance",
    "sand": "Sandstorm",
    "snow": "Snowscape",
    "hail": "Hail",
}
_TERRAIN_TO_PS = {
    "electric": "Electric Terrain",
    "grassy": "Grassy Terrain",
    "misty": "Misty Terrain",
    "psychic": "Psychic Terrain",
}
_FIELD_EFFECT_TO_PS = {
    "trickroom": "move: Trick Room",
    "gravity": "move: Gravity",
    "magicroom": "move: Magic Room",
    "wonderroom": "move: Wonder Room",
    "mudsport": "move: Mud Sport",
    "watersport": "move: Water Sport",
    "fairylock": "move: Fairy Lock",
}
_SIDE_COND_TO_PS = {
    "stealthrock": "move: Stealth Rock",
    "spikes": "Spikes",
    "toxicspikes": "Toxic Spikes",
    "stickyweb": "move: Sticky Web",
    "reflect": "move: Reflect",
    "lightscreen": "move: Light Screen",
    "auroraveil": "move: Aurora Veil",
    "tailwind": "move: Tailwind",
    "safeguard": "move: Safeguard",
    "mist": "move: Mist",
    "luckychant": "move: Lucky Chant",
}
_STATUS_TO_PS = {
    "brn": "brn",
    "par": "par",
    "psn": "psn",
    "tox": "tox",
    "slp": "slp",
    "frz": "frz",
}
_STAT_ORDER = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
_SLOT_LETTERS = ("a", "b", "c")


def _to_ps_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def public_hp(line: str) -> str:
    """Project private Champions HP in bot room logs to Showdown spectator percentages."""
    fields = line.split("|")
    if len(fields) < 4 or fields[1] not in {"switch", "drag", "replace", "-damage", "-heal", "-sethp"}:
        return line
    for i in range(3, len(fields)):
        match = re.fullmatch(r"(\d+)/(\d+)( .*)?", fields[i])
        if not match:
            continue
        hp, maximum = map(int, match.group(1, 2))
        if not 0 < hp <= maximum or maximum == 100:
            continue
        pct = max(1, hp * 100 // maximum)
        color = ""
        if pct == 20:
            color = "y" if hp * 5 > maximum else "r"
        elif pct == 50:
            color = "g" if hp * 2 > maximum else "y"
        fields[i] = f"{pct}/100{color}{match[3] or ''}"
    return "|".join(fields)


def _infer_format_id(lines: Sequence[str], replay_id: str) -> str:
    for line in lines:
        if line.startswith("|tier|"):
            tier = line.split("|", 2)[2].strip()
            fid = _to_ps_id(tier)
            if fid:
                return fid
    m = re.match(r"^(?:battle-)?([a-z0-9]+)-\d+", replay_id)
    if m:
        return m.group(1)
    return "gen9championsbssregmd"


def extract_showdown_html_replay(raw_html: str, default_id: str = "replay") -> Tuple[str, str, List[str]]:
    """Extract `(replay_id, format_id, protocol_lines)` from a Showdown-exported `.html` replay."""
    log_body: Optional[str] = None
    for pat in _HTML_LOG_PATTERNS:
        m = pat.search(raw_html)
        if m:
            log_body = m.group(1)
            break
    if log_body is None:
        raise ValueError("Unrecognized Showdown HTML replay: missing <script class='battle-log-data'>")

    unescaped = log_body.replace(r"\/", "/")
    lines = [ln for ln in unescaped.splitlines() if ln.strip() or ln == "|"]

    rid_match = _REPLAY_ID_RE.search(raw_html) or _REPLAY_ID_ALT_RE.search(raw_html)
    replay_id = html.unescape(rid_match.group(1)).strip() if rid_match else default_id
    format_id = _infer_format_id(lines, replay_id)
    return replay_id, format_id, lines


def load_showdown_replay(path: Path) -> Tuple[str, str, List[str]]:
    """Return `(replay_id, format_id, protocol_lines)` from a `.html`, `.json`, or raw `.log`/`.txt` replay."""
    raw = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix in (".html", ".htm"):
        return extract_showdown_html_replay(raw, default_id=path.stem)
    if suffix == ".json":
        obj = json.loads(raw)
        rid = str(obj.get("id") or path.stem)
        fmt = str(obj.get("formatid") or obj.get("format") or "")
        lines = str(obj.get("log") or "").splitlines()
        return rid, fmt or _infer_format_id(lines, rid), lines

    lines = raw.splitlines()
    if lines and lines[0].startswith(">battle-"):
        # A rejoin provides the entire history again. Exclude private decisions
        # and room headers before replaying from spectator / both-side POV.
        start = max((i for i, line in enumerate(lines) if line == "|init|battle"), default=0)
        lines = [public_hp(line) for line in lines[start:] if not line.startswith((">", "|request|", "|sentchoice|"))]
    return path.stem, _infer_format_id(lines, path.stem), lines


def showdown_lines_to_pkai(
    lines: Sequence[str],
    *,
    format_id: str = "gen9championsbssregmd",
    viewer: str = "spectator",
    open_team_sheets: bool = False,
    verify_isolation: bool = True,
) -> List[str]:
    """Convert Showdown protocol lines into canonical PkAI v3.0 JSONL event strings."""
    if viewer not in ("spectator", "p1", "p2"):
        raise ValueError(f"Unsupported viewer: {viewer!r} (choose spectator, p1, or p2)")
    side = 1 if viewer == "p2" else 0
    adapter = ShowdownAdapter(side, format_id=format_id, open_team_sheets=open_team_sheets)
    events = adapter.parse_protocol_json(list(lines), None)
    if viewer == "spectator" and events:
        out: List[str] = []
        for ev_str in events:
            obj = json.loads(ev_str)
            if obj.get("type") == "start_battle":
                obj["viewer"] = "spectator"
                out.append(json.dumps(obj, separators=(",", ":")))
            else:
                out.append(ev_str)
        events = out
    if verify_isolation and events:
        leaks = validate_viewer_isolation(events, viewer)
        if leaks:
            raise ValueError(f"Viewer isolation violation ({viewer}): {leaks[0]}")
    return events


@lru_cache(maxsize=1)
def _default_display_names() -> Dict[str, Dict[str, str]]:
    """Load canonical ID -> Showdown display name maps from exported Reg M-D format JSON if available."""
    maps: Dict[str, Dict[str, str]] = {"species": {}, "moves": {}, "items": {}, "abilities": {}}
    fmt_path = Path(__file__).resolve().parents[1] / "data/formats/gen9championsbssregmd.json"
    if not fmt_path.is_file():
        return maps
    try:
        data = json.loads(fmt_path.read_text(encoding="utf-8"))
    except Exception:
        return maps
    for bucket in ("species", "moves", "items", "abilities"):
        entries = data.get(bucket, [])
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and entry.get("id") and entry.get("name"):
                    maps[bucket][str(entry["id"])] = str(entry["name"])
        elif isinstance(entries, dict):
            for k, entry in entries.items():
                if isinstance(entry, dict) and entry.get("name"):
                    maps[bucket][str(entry.get("id", k))] = str(entry["name"])
    return maps


def _pretty_name(bucket: str, canon_id: str, names: Dict[str, Dict[str, str]]) -> str:
    if not canon_id:
        return ""
    found = names.get(bucket, {}).get(canon_id)
    if found:
        return found
    return canon_id.replace("-", " ").replace("_", " ").title()


def _format_details(species: str, level: int = 50, gender: Optional[str] = None) -> str:
    parts = [species]
    if level and level != 100:
        parts.append(f"L{level}")
    if gender in ("M", "F"):
        parts.append(gender)
    return ", ".join(parts)


def _format_hp(hp_num: int, hp_den: int, status: Optional[str] = None) -> str:
    if hp_num <= 0:
        return "0 fnt"
    base = f"{hp_num}/{hp_den}"
    if status and status in _STATUS_TO_PS:
        return f"{base} {_STATUS_TO_PS[status]}"
    return base


def _slot_ident(side: int, slot: int, nick: str) -> str:
    letter = _SLOT_LETTERS[slot] if 0 <= slot < len(_SLOT_LETTERS) else "a"
    return f"p{side + 1}{letter}: {nick}"


def pkai_to_showdown_lines(
    events: Sequence[Union[str, Dict[str, Any]]],
    *,
    p1_name: str = "Player 1",
    p2_name: str = "Player 2",
    display_names: Optional[Dict[str, Dict[str, str]]] = None,
) -> List[str]:
    """Render PkAI v3.0 events into semantically equivalent Showdown protocol lines.

    Note: This is a semantic replay projection (suitable for Showdown playback and
    re-parsing), not a byte-identical reconstruction of original chat/timestamps.
    """
    names = display_names if display_names is not None else _default_display_names()
    parsed: List[Dict[str, Any]] = []
    for ev in events:
        obj = json.loads(ev) if isinstance(ev, str) else ev
        if isinstance(obj, dict) and isinstance(obj.get("event"), dict) and isinstance(obj["event"].get("type"), str):
            obj = obj["event"]
        if isinstance(obj, dict):
            parsed.append(obj)

    player_names = [p1_name, p2_name]
    mon_info: Dict[Tuple[int, int], Dict[str, Any]] = {}
    active_mon: Dict[Tuple[int, int], int] = {}
    side_status: Dict[Tuple[int, int], Optional[str]] = {}
    lines: List[str] = []
    started = False
    current_terrain: Optional[str] = None

    has_start_battle = any(ev.get("type") == "start_battle" for ev in parsed)
    if parsed and not has_start_battle:
        lines.extend(
            [
                "|init|battle",
                f"|title|{p1_name} vs. {p2_name}",
                f"|player|p1|{p1_name}|1|",
                f"|player|p2|{p2_name}|2|",
                "|gametype|singles",
                "|gen|9",
            ]
        )

    def mon_nick(side: int, mon_id: int, fallback_species: str = "") -> str:
        info = mon_info.get((side, mon_id))
        if info and info.get("nick"):
            return str(info["nick"])
        if fallback_species:
            return _pretty_name("species", fallback_species, names).split("-")[0]
        return f"Mon{mon_id + 1}"

    def active_ident(side: int, slot: int, mon_id: Optional[int] = None) -> str:
        mid = mon_id if mon_id is not None else active_mon.get((side, slot), 0)
        return _slot_ident(side, slot, mon_nick(side, mid))

    for ev in parsed:
        etype = ev.get("type")
        if etype == "start_battle":
            game_type = ev.get("game_type", "singles")
            fmt_id = str(ev.get("format_id", "gen9championsbssregmd"))
            ruleset = ev.get("ruleset") or {}
            gen = int(ruleset.get("generation", 9))
            tier = "[Gen 9 Champions] BSS Reg M-D" if fmt_id == "gen9championsbssregmd" else fmt_id
            lines.extend(
                [
                    "|init|battle",
                    f"|title|{p1_name} vs. {p2_name}",
                    f"|player|p1|{p1_name}|1|",
                    f"|player|p2|{p2_name}|2|",
                    f"|gametype|{game_type}",
                    f"|gen|{gen}",
                    f"|tier|{tier}",
                ]
            )
            if ruleset.get("species_clause", True):
                lines.append("|rule|Species Clause: Limit one of each Pokémon")
            if ruleset.get("item_clause", True):
                lines.append("|rule|Item Clause: Limit 1 of each item")
            lines.append("|clearpoke")
        elif etype == "team_preview":
            teams = ev.get("teams") or [[], []]
            for s in (0, 1):
                for m in teams[s]:
                    mid = int(m["mon_id"])
                    sp_name = _pretty_name("species", str(m["species"]), names)
                    lvl = int(m.get("level", 50))
                    gender = m.get("gender")
                    nick = sp_name.split("-")[0]
                    mon_info[(s, mid)] = {"species": sp_name, "level": lvl, "gender": gender, "nick": nick}
                    lines.append(f"|poke|p{s + 1}|{_format_details(sp_name, lvl, gender)}|")
            bring_size = 3
            for prev in parsed:
                if prev.get("type") == "start_battle":
                    bring_size = int((prev.get("shape") or {}).get("bring_size", 3))
                    break
            lines.append(f"|teampreview|{bring_size}")
            lines.append("|start")
            started = True
        elif etype == "turn":
            if not started:
                lines.append("|start")
                started = True
            lines.append(f"|turn|{int(ev['turn'])}")
        elif etype == "switch":
            if not started:
                lines.append("|start")
                started = True
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            sp_name = _pretty_name("species", str(ev["species"]), names)
            disguised_as = ev.get("disguised_as")
            display_mid = int(disguised_as) if disguised_as is not None else mid
            info = mon_info.setdefault(
                (s, display_mid),
                {"species": sp_name, "level": 50, "gender": None, "nick": sp_name.split("-")[0]},
            )
            if disguised_as is None:
                info["species"] = sp_name
            active_mon[(s, slot)] = display_mid
            st = ev.get("status")
            side_status[(s, mid)] = st
            cmd = "drag" if ev.get("reason") == "drag" else "switch"
            details = _format_details(sp_name, int(info.get("level", 50)), info.get("gender"))
            hp_str = _format_hp(int(ev["hp_num"]), int(ev["hp_den"]), st)
            lines.append(f"|{cmd}|{_slot_ident(s, slot, info['nick'])}|{details}|{hp_str}")
        elif etype == "replace":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["true_mon_id"])
            sp_name = _pretty_name("species", str(ev["species"]), names)
            info = mon_info.setdefault(
                (s, mid), {"species": sp_name, "level": 50, "gender": None, "nick": sp_name.split("-")[0]}
            )
            info["species"] = sp_name
            active_mon[(s, slot)] = mid
            st = ev.get("status")
            side_status[(s, mid)] = st
            details = _format_details(sp_name, int(info.get("level", 50)), info.get("gender"))
            hp_str = _format_hp(int(ev["hp_num"]), int(ev["hp_den"]), st)
            lines.append(f"|replace|{_slot_ident(s, slot, info['nick'])}|{details}|{hp_str}")
            lines.append("|-end|{}|Illusion".format(_slot_ident(s, slot, info["nick"])))
        elif etype == "swap_positions":
            s = int(ev["side"])
            sa, sb = int(ev["slot_a"]), int(ev["slot_b"])
            ma, mb = active_mon.get((s, sa)), active_mon.get((s, sb))
            if ma is not None:
                active_mon[(s, sb)] = ma
            if mb is not None:
                active_mon[(s, sa)] = mb
            lines.append(f"|swap|{active_ident(s, sa)}|{sb}")
        elif etype == "mega":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            new_sp = _pretty_name("species", str(ev["new_species"]), names)
            item_name = _pretty_name("items", str(ev["item"]), names)
            info = mon_info.setdefault(
                (s, mid), {"species": new_sp, "level": 50, "gender": None, "nick": new_sp.split("-")[0]}
            )
            base_sp = str(info["species"]).split("-")[0]
            info["species"] = new_sp
            ident = _slot_ident(s, slot, info["nick"])
            details = _format_details(new_sp, int(info.get("level", 50)), info.get("gender"))
            lines.append(f"|detailschange|{ident}|{details}")
            lines.append(f"|-mega|{ident}|{base_sp}|{item_name}")
        elif etype == "terastallize":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            tera = str(ev["tera_type"]).capitalize()
            lines.append(f"|-terastallize|{active_ident(s, slot, mid)}|{tera}")
        elif etype == "dynamax":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            tag = "-start" if ev.get("active", True) else "-end"
            lines.append(f"|{tag}|{active_ident(s, slot, mid)}|Dynamax")
        elif etype == "forme_change":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            new_sp = _pretty_name("species", str(ev["new_species"]), names)
            info = mon_info.setdefault(
                (s, mid), {"species": new_sp, "level": 50, "gender": None, "nick": new_sp.split("-")[0]}
            )
            info["species"] = new_sp
            details = _format_details(new_sp, int(info.get("level", 50)), info.get("gender"))
            cmd = "detailschange" if ev.get("permanent") else "-formechange"
            lines.append(f"|{cmd}|{_slot_ident(s, slot, info['nick'])}|{details}")
        elif etype == "type_change":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            types_str = "/".join(str(t).capitalize() for t in (ev.get("types") or []))
            cmd = "-typeadd" if ev.get("added") else "-start"
            if ev.get("added"):
                lines.append(f"|{cmd}|{active_ident(s, slot, mid)}|{types_str}")
            else:
                lines.append(f"|-start|{active_ident(s, slot, mid)}|typechange|{types_str}")
        elif etype == "ability_change":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            ab = _pretty_name("abilities", str(ev["ability"]), names)
            lines.append(f"|-ability|{active_ident(s, slot, mid)}|{ab}")
        elif etype == "move":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            mv = _pretty_name("moves", str(ev["move"]), names)
            targets = ev.get("targets") or []
            if targets:
                t0 = targets[0]
                t_ident = active_ident(int(t0["side"]), int(t0.get("slot", 0)))
            else:
                t_ident = active_ident(1 - s, 0)
            line = f"|move|{active_ident(s, slot, mid)}|{mv}|{t_ident}"
            if ev.get("spread"):
                line += "|[spread] " + ",".join(
                    f"p{int(t['side']) + 1}{_SLOT_LETTERS[int(t.get('slot', 0))]}" for t in targets
                )
            lines.append(line)
            if ev.get("failed"):
                lines.append(f"|-fail|{active_ident(s, slot, mid)}")
        elif etype == "miss":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            ts, tslot = int(ev["target_side"]), int(ev.get("target_slot", 0))
            lines.append(f"|-miss|{active_ident(s, slot, mid)}|{active_ident(ts, tslot)}")
        elif etype == "immune":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            lines.append(f"|-immune|{active_ident(s, slot, mid)}")
        elif etype == "activate":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            eff = str(ev["effect"])
            if eff == "protect":
                lines.append(f"|-singleturn|{active_ident(s, slot, mid)}|Protect")
            else:
                lines.append(f"|-activate|{active_ident(s, slot, mid)}|{eff}")
        elif etype == "damage":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            ident = active_ident(s, slot, mid)
            eff = int(ev.get("effectiveness", 0))
            if ev.get("crit"):
                lines.append(f"|-crit|{ident}")
            if eff > 0:
                lines.append(f"|-supereffective|{ident}")
            elif eff < 0:
                lines.append(f"|-resisted|{ident}")
            hp_str = _format_hp(int(ev["hp_num"]), int(ev["hp_den"]), side_status.get((s, mid)))
            src = str(ev.get("source") or "")
            extra = f"|[from] {src}" if src and src != "move" else ""
            lines.append(f"|-damage|{ident}|{hp_str}{extra}")
        elif etype == "heal":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            ident = active_ident(s, slot, mid)
            hp_str = _format_hp(int(ev["hp_num"]), int(ev["hp_den"]), side_status.get((s, mid)))
            src = str(ev.get("source") or "")
            extra = f"|[from] {src}" if src and src != "move" else ""
            lines.append(f"|-heal|{ident}|{hp_str}{extra}")
        elif etype == "status":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            st = _STATUS_TO_PS.get(str(ev["status"]), str(ev["status"]))
            side_status[(s, mid)] = st
            lines.append(f"|-status|{active_ident(s, slot, mid)}|{st}")
        elif etype == "cure_status":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            st = _STATUS_TO_PS.get(str(ev["status"]), str(ev["status"]))
            side_status[(s, mid)] = None
            lines.append(f"|-curestatus|{active_ident(s, slot, mid)}|{st}")
        elif etype == "cant":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            lines.append(f"|cant|{active_ident(s, slot, mid)}|{ev['reason']}")
        elif etype == "boost":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            delta = int(ev["delta"])
            stat = str(ev["stat"])
            if delta > 0:
                lines.append(f"|-boost|{active_ident(s, slot, mid)}|{stat}|{delta}")
            elif delta < 0:
                lines.append(f"|-unboost|{active_ident(s, slot, mid)}|{stat}|{-delta}")
        elif etype == "set_boosts":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            boosts = ev.get("boosts") or []
            if all(int(b) == 0 for b in boosts):
                lines.append(f"|-clearboost|{active_ident(s, slot, mid)}")
            else:
                for stat, val in zip(_STAT_ORDER, boosts):
                    lines.append(f"|-setboost|{active_ident(s, slot, mid)}|{stat}|{int(val)}")
        elif etype == "weather":
            w = str(ev.get("weather", "none"))
            ps_w = _WEATHER_TO_PS.get(w, "none")
            lines.append(f"|-weather|{ps_w}")
        elif etype == "terrain":
            t = str(ev.get("terrain", "none"))
            if t == "none":
                ended = _TERRAIN_TO_PS.get(current_terrain, "Terrain") if current_terrain else "Terrain"
                lines.append(f"|-fieldend|move: {ended}")
                current_terrain = None
            else:
                current_terrain = t
                lines.append(f"|-fieldstart|move: {_TERRAIN_TO_PS.get(t, t)}")
        elif etype == "field_effect":
            eff = _FIELD_EFFECT_TO_PS.get(str(ev["effect"]), str(ev["effect"]))
            tag = "-fieldstart" if ev.get("active") else "-fieldend"
            lines.append(f"|{tag}|{eff}")
        elif etype == "side_condition":
            s = int(ev["side"])
            cond = _SIDE_COND_TO_PS.get(str(ev["condition"]), str(ev["condition"]))
            layers = int(ev.get("layers", 0))
            tag = "-sidestart" if layers > 0 else "-sideend"
            lines.append(f"|{tag}|p{s + 1}: {player_names[s]}|{cond}")
        elif etype == "slot_condition":
            s, slot = int(ev["side"]), int(ev.get("slot", 0))
            cond = _pretty_name("moves", str(ev["condition"]), names)
            tag = "-start" if ev.get("active") else "-end"
            lines.append(f"|{tag}|{active_ident(s, slot)}|move: {cond}")
        elif etype == "volatile":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            vol = str(ev["volatile"])
            tag = "-start" if ev.get("active") else "-end"
            detail = ev.get("detail")
            suffix = f"|{detail}" if detail else ""
            lines.append(f"|{tag}|{active_ident(s, slot, mid)}|{vol}{suffix}")
        elif etype == "reveal_ability":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            ab = _pretty_name("abilities", str(ev["ability"]), names)
            lines.append(f"|-ability|{active_ident(s, slot, mid)}|{ab}")
        elif etype == "reveal_item":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            it = _pretty_name("items", str(ev["item"]), names)
            state = str(ev.get("state", "held"))
            if state == "held":
                lines.append(f"|-item|{active_ident(s, slot, mid)}|{it}")
            else:
                lines.append(f"|-enditem|{active_ident(s, slot, mid)}|{it}")
        elif etype == "revive":
            s, mid = int(ev["side"]), int(ev["mon_id"])
            lines.append(f"|-heal|p{s + 1}: {mon_nick(s, mid)}|{int(ev['hp_num'])}/{int(ev['hp_den'])}|[from] move: Revival Blessing")
        elif etype == "faint":
            s, slot, mid = int(ev["side"]), int(ev.get("slot", 0)), int(ev["mon_id"])
            side_status[(s, mid)] = None
            lines.append(f"|faint|{active_ident(s, slot, mid)}")
        elif etype == "end_battle":
            winner = ev.get("winner")
            if winner in (0, 1):
                lines.append(f"|win|{player_names[int(winner)]}")
            else:
                lines.append("|tie|")

    return lines


def render_showdown_html(
    lines: Sequence[str],
    *,
    replay_id: str = "pokax-replay",
    tier: str = "[Gen 9 Champions] BSS Reg M-D",
    p1_name: str = "Player 1",
    p2_name: str = "Player 2",
) -> str:
    """Wrap Showdown protocol lines into a Showdown-compatible standalone `.html` replay file."""
    escaped_log = "\n".join(lines).replace("/", r"\/")
    esc_tier = html.escape(tier)
    esc_p1 = html.escape(p1_name)
    esc_p2 = html.escape(p2_name)
    esc_rid = html.escape(replay_id)
    return (
        "<!DOCTYPE html>\n"
        '<meta charset="utf-8" />\n'
        "<!-- version 1 -->\n"
        f"<title>{esc_tier} replay: {esc_p1} vs. {esc_p2}</title>\n"
        '<div class="wrapper replay-wrapper" style="max-width:1180px;margin:0 auto">\n'
        f'<input type="hidden" name="replayid" value="{esc_rid}" />\n'
        '<div class="battle"></div><div class="battle-log"></div>'
        '<div class="replay-controls"></div><div class="replay-controls-2"></div>\n'
        f'<h1 style="font-weight:normal;text-align:center"><strong>{esc_tier}</strong><br />'
        f"{esc_p1} vs. {esc_p2}</h1>\n"
        f'<script type="text/plain" class="battle-log-data">{escaped_log}</script>\n'
        "</div>\n"
        "<script>\n"
        "let daily = Math.floor(Date.now()/1000/60/60/24);"
        'document.write(\'<script src="https://play.pokemonshowdown.com/js/replay-embed.js?version\'+daily+\'"></\'+\'script>\');\n'
        "</script>\n"
    )


def _strip_replay_suffix(filename: str) -> str:
    base = Path(filename).name if filename else "imported-replay"
    lower = base.lower()
    for suffix in _KNOWN_REPLAY_SUFFIXES:
        if lower.endswith(suffix):
            stripped = base[: -len(suffix)]
            return stripped or "imported-replay"
    return Path(base).stem or "imported-replay"


def _unwrap_pkai_event(obj: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("type"), str):
        return obj
    inner = obj.get("event")
    if isinstance(inner, dict) and isinstance(inner.get("type"), str):
        return inner
    return None


def _decompress_zstd_fallback(data: bytes) -> Optional[bytes]:
    try:
        from compression import zstd as std_zstd  # type: ignore[import-not-found]

        return std_zstd.decompress(data)
    except Exception:
        pass
    try:
        import zstandard  # type: ignore[import-not-found]

        return zstandard.ZstdDecompressor().decompress(data)
    except Exception:
        pass
    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        res = subprocess.run([zstd_bin, "-dc"], input=data, capture_output=True, check=False)
        if res.returncode == 0:
            return res.stdout
    return None


def _sanitize_playback_lines(lines: Sequence[str], *, apply_public_hp: bool = False) -> List[str]:
    raw_lines = [ln.rstrip("\r") for ln in lines]
    init_indices = [i for i, ln in enumerate(raw_lines) if ln == "|init|battle"]
    if init_indices:
        raw_lines = raw_lines[init_indices[-1] + 1 :]
    out: List[str] = []
    for ln in raw_lines:
        if not ln:
            continue
        if ln.startswith((">", "|init|", "|deinit", "|noinit|", "|request|", "|sentchoice|")):
            continue
        out.append(public_hp(ln) if apply_public_hp else ln)
    return out


def _validate_protocol_lines(lines: Sequence[str]) -> None:
    if not any(ln.startswith(_PROTOCOL_MARKER_PREFIXES) for ln in lines):
        raise ValueError(
            "Unrecognized battle log format: expected Pokémon Showdown (.html/.json/.log) "
            "or PkAI (.pkai/.pkai.gz/.pkai.zst/.pkai.jsonl[.gz|.zst]) content."
        )


def _extract_html_title(raw_html: str) -> Optional[str]:
    m = _TITLE_RE.search(raw_html)
    if not m:
        return None
    title = html.unescape(m.group(1)).strip()
    colon_idx = title.find(":")
    if colon_idx >= 0:
        hyphen_idx = title.rfind(" - ")
        if hyphen_idx > colon_idx + 2:
            title = title[colon_idx + 1 : hyphen_idx].strip()
        else:
            title = title[colon_idx + 1 :].strip()
    return title or None


def _build_playback_payload(
    lines: Sequence[str],
    *,
    replay_id: str,
    format_id: str,
    source_format: str,
    title_hint: Optional[str] = None,
    apply_public_hp: bool = False,
) -> Dict[str, Any]:
    clean = _sanitize_playback_lines(lines, apply_public_hp=apply_public_hp)
    _validate_protocol_lines(clean)

    p1: Optional[str] = None
    p2: Optional[str] = None
    tier: Optional[str] = None
    proto_title: Optional[str] = None
    turns = 0

    for ln in clean:
        if ln.startswith("|player|p1|"):
            parts = ln.split("|")
            if len(parts) > 3 and parts[3]:
                p1 = parts[3]
        elif ln.startswith("|player|p2|"):
            parts = ln.split("|")
            if len(parts) > 3 and parts[3]:
                p2 = parts[3]
        elif ln.startswith("|tier|"):
            parts = ln.split("|", 2)
            if len(parts) > 2 and parts[2]:
                tier = parts[2].strip()
        elif ln.startswith("|title|"):
            parts = ln.split("|", 2)
            if len(parts) > 2 and parts[2]:
                proto_title = parts[2].strip()
        elif ln.startswith("|turn|"):
            parts = ln.split("|")
            if len(parts) > 2 and parts[2].isdigit():
                turns = max(turns, int(parts[2]))

    players = [p1 or "Player 1", p2 or "Player 2"]
    resolved_format = format_id or _infer_format_id(clean, replay_id)

    if title_hint:
        title = title_hint
    elif proto_title:
        title = f"{tier} {proto_title}" if tier and not proto_title.startswith("[") else proto_title
    elif p1 and p2:
        prefix = f"{tier} " if tier else ""
        title = f"{prefix}{p1} vs. {p2}"
    else:
        title = replay_id or "Imported replay"

    return {
        "title": title,
        "replay_id": replay_id,
        "format_id": resolved_format,
        "source_format": source_format,
        "players": players,
        "turns": turns,
        "log": "\n".join(clean),
    }


def load_replay_for_playback(
    data: bytes,
    filename: str = "",
    *,
    p1_name: str = "Player 1",
    p2_name: str = "Player 2",
) -> Dict[str, Any]:
    """Parse any supported Showdown or PkAI replay payload into Showdown frontend playback JSON.

    Supports magic-byte and content-based auto-detection across:
    - Pokémon Showdown `.html` / `.htm` (modern `battle-log-data` and legacy `log`)
    - Pokémon Showdown `.json` (`replay.pokemonshowdown.com/<id>.json`)
    - Pokémon Showdown raw protocol `.log` / `.txt` (including local bot room logs)
    - PkAI v3.0 `.pkai`, `.pkai.gz`, `.pkai.zst`, `.pkai.jsonl`, `.pkai.jsonl.gz`, `.pkai.jsonl.zst`,
      JSON arrays / `{"events": [...]}` envelopes, and `EventExt` records.
    """
    if not data:
        raise ValueError("Empty replay file")

    lower_name = Path(filename).name.lower() if filename else ""
    stem = _strip_replay_suffix(filename)
    compressed_ext = ""

    if data.startswith(_ZSTD_MAGIC):
        tmp_path: Optional[Path] = None
        rust_err: Optional[Exception] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pkai.zst", delete=False) as tf:
                tf.write(data)
                tmp_path = Path(tf.name)
            events = read_pkai_jsonl(tmp_path, as_json_str=False)
            if events:
                lines = pkai_to_showdown_lines(events, p1_name=p1_name, p2_name=p2_name)
                src_fmt = "pkai.jsonl.zst" if ".jsonl." in lower_name else "pkai.zst"
                return _build_playback_payload(
                    lines,
                    replay_id=stem,
                    format_id=_infer_format_id(lines, stem),
                    source_format=src_fmt,
                )
        except Exception as exc:
            rust_err = exc
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        decompressed = _decompress_zstd_fallback(data)
        if decompressed is None:
            raise ValueError(f"Failed to parse Zstd replay: {rust_err or 'empty Zstd archive'}") from rust_err
        data = decompressed
        compressed_ext = ".zst"
    elif data.startswith(_GZIP_MAGIC):
        try:
            data = gzip.decompress(data)
        except Exception as exc:
            raise ValueError(f"Invalid gzip archive: {exc}") from exc
        compressed_ext = ".gz"

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Unsupported binary file: expected UTF-8 text, gzip, or zstd replay") from exc

    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty replay content")

    # 1. Showdown HTML replay (modern or legacy)
    if any(pat.search(text) for pat in _HTML_LOG_PATTERNS):
        rid, fmt, lines = extract_showdown_html_replay(text, default_id=stem)
        return _build_playback_payload(
            lines,
            replay_id=rid,
            format_id=fmt,
            source_format=f"html{compressed_ext}",
            title_hint=_extract_html_title(text),
        )

    # 2. Single JSON document (Showdown replay JSON or PkAI JSON array/envelope)
    if stripped[0] in ("{", "["):
        try:
            parsed_json = json.loads(stripped)
        except json.JSONDecodeError:
            parsed_json = None

        if isinstance(parsed_json, dict):
            if isinstance(parsed_json.get("log"), str):
                rid = str(parsed_json.get("id") or stem)
                fmt = str(parsed_json.get("formatid") or parsed_json.get("format") or "")
                players = parsed_json.get("players")
                title_hint: Optional[str] = None
                if isinstance(players, list) and len(players) >= 2:
                    joined = " vs. ".join(str(p) for p in players if p)
                    fmt_label = str(parsed_json.get("format") or "")
                    title_hint = f"[{fmt_label}] {joined}" if fmt_label and not fmt_label.startswith("[") else (
                        f"{fmt_label} {joined}" if fmt_label else joined
                    )
                return _build_playback_payload(
                    parsed_json["log"].splitlines(),
                    replay_id=rid,
                    format_id=fmt,
                    source_format=f"json{compressed_ext}",
                    title_hint=title_hint,
                )

            if isinstance(parsed_json.get("events"), list):
                unwrapped = [_unwrap_pkai_event(ev) for ev in parsed_json["events"]]
                if unwrapped and all(ev is not None for ev in unwrapped):
                    events_list = [ev for ev in unwrapped if ev is not None]
                    lines = pkai_to_showdown_lines(events_list, p1_name=p1_name, p2_name=p2_name)
                    return _build_playback_payload(
                        lines,
                        replay_id=stem,
                        format_id=_infer_format_id(lines, stem),
                        source_format=f"pkai.json{compressed_ext}",
                    )

            single_ev = _unwrap_pkai_event(parsed_json)
            if single_ev is not None:
                lines = pkai_to_showdown_lines([single_ev], p1_name=p1_name, p2_name=p2_name)
                return _build_playback_payload(
                    lines,
                    replay_id=stem,
                    format_id=_infer_format_id(lines, stem),
                    source_format=f"pkai{compressed_ext}",
                )

        elif isinstance(parsed_json, list) and parsed_json:
            unwrapped = [_unwrap_pkai_event(ev) for ev in parsed_json]
            if all(ev is not None for ev in unwrapped):
                events_list = [ev for ev in unwrapped if ev is not None]
                lines = pkai_to_showdown_lines(events_list, p1_name=p1_name, p2_name=p2_name)
                return _build_playback_payload(
                    lines,
                    replay_id=stem,
                    format_id=_infer_format_id(lines, stem),
                    source_format=f"pkai.json{compressed_ext}",
                )

    # 3. JSONL PkAI stream (.pkai, .pkai.gz, .pkai.jsonl, .pkai.jsonl.gz, EventExt)
    if stripped.startswith("{"):
        non_empty = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        pkai_events: List[Dict[str, Any]] = []
        parse_ok = True
        for ln in non_empty:
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                parse_ok = False
                break
            ev = _unwrap_pkai_event(obj)
            if ev is None:
                parse_ok = False
                break
            pkai_events.append(ev)
        if parse_ok and pkai_events:
            lines = pkai_to_showdown_lines(pkai_events, p1_name=p1_name, p2_name=p2_name)
            base_fmt = "pkai.jsonl" if ".jsonl" in lower_name else "pkai"
            return _build_playback_payload(
                lines,
                replay_id=stem,
                format_id=_infer_format_id(lines, stem),
                source_format=f"{base_fmt}{compressed_ext}",
            )

    # 4. Raw Pokémon Showdown protocol log (.log / .txt / bot room logs)
    raw_lines = text.splitlines()
    has_private_lines = any(
        ln.startswith((">battle-", "|request|", "|sentchoice|")) for ln in raw_lines
    )
    return _build_playback_payload(
        raw_lines,
        replay_id=stem,
        format_id="",
        source_format=f"log{compressed_ext}",
        apply_public_hp=has_private_lines,
    )


__all__ = [
    "extract_showdown_html_replay",
    "load_replay_for_playback",
    "load_showdown_replay",
    "pkai_to_showdown_lines",
    "public_hp",
    "render_showdown_html",
    "showdown_lines_to_pkai",
]
