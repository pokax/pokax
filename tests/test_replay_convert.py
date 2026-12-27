"""Tests for Showdown HTML replay parsing and bidirectional Showdown <-> PkAI conversion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import pokax
from pokax.pkai import (
    extract_showdown_html_replay,
    load_showdown_replay,
    pkai_to_showdown_lines,
    read_pkai_jsonl,
    render_showdown_html,
    showdown_lines_to_pkai,
)
from scripts.convert_replay import convert_one
from scripts.verify_replays import audit_replay

SAMPLE_PROTOCOL = [
    "|init|battle",
    "|title|Player vs. Pokax",
    "|player|p1|Player|1|",
    "|player|p2|Pokax|2|",
    "|gametype|singles",
    "|gen|9",
    "|tier|[Gen 9 Champions] BSS Reg M-D",
    "|clearpoke",
    "|poke|p1|Gengar, L50, M|",
    "|poke|p1|Incineroar, L50, M|",
    "|poke|p1|Dragonite, L50, F|",
    "|poke|p1|Rotom-Wash, L50|",
    "|poke|p1|Gholdengo, L50|",
    "|poke|p1|Garchomp, L50, F|",
    "|poke|p2|Charizard, L50, F|",
    "|poke|p2|Garchomp, L50, F|",
    "|poke|p2|Incineroar, L50, F|",
    "|poke|p2|Gholdengo, L50|",
    "|poke|p2|Dragonite, L50, F|",
    "|poke|p2|Rotom-Wash, L50|",
    "|teampreview|3",
    "|start",
    "|switch|p1a: Gengar|Gengar, L50, M|100/100",
    "|switch|p2a: Rotom|Rotom-Wash, L50|100/100",
    "|turn|1",
    "|detailschange|p1a: Gengar|Gengar-Mega, L50, M",
    "|-mega|p1a: Gengar|Gengar|Gengarite",
    "|move|p1a: Gengar|Shadow Ball|p2a: Rotom",
    "|-damage|p2a: Rotom|43/100",
    "|-unboost|p2a: Rotom|spd|1",
    "|move|p2a: Rotom|Volt Switch|p1a: Gengar",
    "|-damage|p1a: Gengar|62/100",
    "|switch|p2a: Gholdengo|Gholdengo, L50|100/100",
    "|turn|2",
    "|switch|p1a: Incineroar|Incineroar, L50, M|100/100",
    "|-ability|p1a: Incineroar|Intimidate|boost",
    "|-unboost|p2a: Gholdengo|atk|1",
    "|move|p2a: Gholdengo|Shadow Ball|p1a: Incineroar",
    "|-resisted|p1a: Incineroar",
    "|-damage|p1a: Incineroar|79/100",
    "|turn|3",
    "|win|Pokax",
]


def test_extract_showdown_html_replay_modern_and_legacy():
    html_modern = render_showdown_html(
        SAMPLE_PROTOCOL,
        replay_id="gen9championsbssregmd-999001",
        tier="[Gen 9 Champions] BSS Reg M-D",
        p1_name="Player",
        p2_name="Pokax",
    )
    rid, fmt, lines = extract_showdown_html_replay(html_modern)
    assert rid == "gen9championsbssregmd-999001"
    assert fmt == "gen9championsbssregmd"
    assert "|win|Pokax" in lines
    assert "|-damage|p2a: Rotom|43/100" in lines

    escaped = "\n".join(SAMPLE_PROTOCOL).replace("/", r"\/")
    html_legacy = f'<!DOCTYPE html><script type="text/plain" class="log">{escaped}</script>'
    rid2, fmt2, lines2 = extract_showdown_html_replay(html_legacy, default_id="legacy-1")
    assert rid2 == "legacy-1"
    assert fmt2 == "gen9championsbssregmd"
    assert lines2 == SAMPLE_PROTOCOL

    with pytest.raises(ValueError, match="battle-log-data"):
        extract_showdown_html_replay("<html><body>not a replay</body></html>")


def test_html_replay_audit_and_roundtrip_via_pkai(tmp_path: Path):
    html_path = tmp_path / "battle-gen9championsbssregmd-42.html"
    html_path.write_text(
        render_showdown_html(
            SAMPLE_PROTOCOL,
            replay_id="battle-gen9championsbssregmd-42",
            p1_name="Player",
            p2_name="Pokax",
        ),
        encoding="utf-8",
    )

    rid, fmt, lines = load_showdown_replay(html_path)
    assert rid == "battle-gen9championsbssregmd-42"
    assert fmt == "gen9championsbssregmd"

    env = pokax.make("champions_singles_regmd")
    res = audit_replay(env.dex, rid, fmt, lines)
    assert res["ok"], res["errors"]
    assert res["turns"] == 3
    assert res["events"] >= 18

    # Convert HTML -> .pkai.gz (default) and plain .pkai -> playable .html -> re-audit with Rust Tracker
    pkai_gz = tmp_path / "battle.pkai.gz"
    n_events = convert_one(html_path, pkai_gz, target_fmt="pkai.gz", viewer="spectator")
    assert n_events == res["events"]
    assert pkai_gz.read_bytes()[:2] == b"\x1f\x8b"

    pkai_plain = tmp_path / "battle.pkai"
    assert convert_one(html_path, pkai_plain, target_fmt="pkai", viewer="spectator") == res["events"]
    assert read_pkai_jsonl(pkai_plain) == read_pkai_jsonl(pkai_gz)

    events = read_pkai_jsonl(pkai_gz)
    assert events[0]["type"] == "start_battle"
    assert events[0]["viewer"] == "spectator"
    assert events[-1]["type"] == "end_battle"
    assert events[-1]["winner"] == 1

    rebuilt_html = tmp_path / "rebuilt.html"
    n_lines = convert_one(pkai_gz, rebuilt_html, target_fmt="html", p1_name="Player", p2_name="Pokax")
    assert n_lines > 20

    r_rid, r_fmt, r_lines = load_showdown_replay(rebuilt_html)
    assert r_fmt == "gen9championsbssregmd"
    re_audit = audit_replay(env.dex, r_rid, r_fmt, r_lines)
    assert re_audit["ok"], re_audit["errors"]
    assert re_audit["turns"] == 3

    re_events = [json.loads(s) for s in showdown_lines_to_pkai(r_lines, format_id=r_fmt, viewer="spectator")]
    assert [e["type"] for e in re_events] == [e["type"] for e in events]
    assert re_events[-1]["winner"] == events[-1]["winner"]


def test_pkai_to_showdown_lines_covers_special_events():
    events = [
        {"type": "start_battle", "format_id": "gen9championsbssregmd", "game_type": "singles", "shape": {"bring_size": 3}},
        {
            "type": "team_preview",
            "teams": [
                [{"mon_id": 0, "species": "zoroarkhisui", "level": 50, "gender": "F"}],
                [{"mon_id": 0, "species": "heatran", "level": 50, "gender": "M"}],
            ],
        },
        {"type": "switch", "side": 0, "slot": 0, "mon_id": 0, "species": "zoroarkhisui", "hp_num": 100, "hp_den": 100},
        {"type": "switch", "side": 1, "slot": 0, "mon_id": 0, "species": "heatran", "hp_num": 100, "hp_den": 100},
        {"type": "turn", "turn": 1},
        {"type": "weather", "weather": "sun"},
        {"type": "terrain", "terrain": "grassy"},
        {"type": "side_condition", "side": 1, "condition": "stealthrock", "layers": 1},
        {"type": "status", "side": 1, "slot": 0, "mon_id": 0, "status": "brn"},
        {"type": "faint", "side": 1, "slot": 0, "mon_id": 0},
        {"type": "end_battle", "winner": 0, "turns": 1},
    ]
    lines = pkai_to_showdown_lines(events, p1_name="Alice", p2_name="Bob")
    assert "|-weather|SunnyDay" in lines
    assert "|-fieldstart|move: Grassy Terrain" in lines
    assert "|-sidestart|p2: Bob|move: Stealth Rock" in lines
    assert "|-status|p2a: Heatran|brn" in lines
    assert "|faint|p2a: Heatran" in lines
    assert "|win|Alice" in lines
