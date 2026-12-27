import subprocess
import sys

import pytest

from pokax.common.constants import Phase
from pokax.common.ps_bridge import pack_showdown_team
from pokax.singles_63.env import Singles63Env
from pokax.singles_63.play import TEAMS

TEAM = (TEAMS / "regmd_train/01_sun_zardy_offense.txt").read_text()
OTHER = (TEAMS / "regmd_eval/01_eval_mega_gengar_core.txt").read_text()


def start(**kwargs):
    env = Singles63Env()
    env.reset(TEAM, OTHER, official=True, **kwargs)
    return env


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("Garchomp @", "Charizard @", "Species Clause"),
        ("Focus Sash", "Leftovers", "Item Clause"),
        ("Blaze", "Intimidate", "ability"),
        ("Flamethrower", "Spore", "move"),
        ("Flamethrower", "Air Slash", "move"),
        ("Flamethrower", "Flamethrower\n- Fire Blast", "moves"),
        ("32 Spe", "33 Spe", "SP"),
        ("2 HP", "3 HP", "SP"),
        ("2 HP", "256 HP", "stat"),
        ("Timid Nature", "IVs: 0 Atk\nTimid Nature", "IVs"),
        ("Charizard @", "Charizard-Mega-Y @", "form"),
        ("Charizard @", "Mew @", "species"),
        ("Charizard @", "Garchomp (Charizard) @", "Nickname"),
    ],
)
def test_invalid(old, new, error):
    with pytest.raises(ValueError, match=error):
        Singles63Env().reset(TEAM, TEAM.replace(old, new, 1), official=True)


def test_team_size_nicknames_level_and_pool():
    env = Singles63Env()
    with pytest.raises(ValueError, match="exactly 6"):
        env.reset(TEAM.split("\n\n")[0], TEAM, official=True)
    with pytest.raises(ValueError, match="Nickname"):
        env.reset(
            TEAM.replace("Charizard @", "Ace (Charizard) @").replace("Garchomp @", "Ace (Garchomp) @"),
            TEAM,
            official=True,
        )
    for path in TEAMS.glob("*/*.txt"):
        env.reset(path.read_text().replace("Level: 50", "Level: 5"), TEAM, official=True)
        assert all(mon["level"] == 50 for mon in env.drain_pkai_events()[1]["teams"][0])


def test_packed_team():
    packed = pack_showdown_team(TEAM)
    env = Singles63Env()
    env.reset(packed.replace("|blaze|", "|H|"), packed, official=True)
    assert env.drain_pkai_events()[1]["teams"][0][0]["ability"] == "solarpower"
    for bad in ("-1", "33", "256"):
        with pytest.raises(ValueError, match="SP"):
            env.reset(packed.replace("|2,,,", f"|{bad},,,", 1), packed, official=True)


def test_cancel_and_forfeit():
    env = start(record_log=True)
    env.drain_pkai_events()
    with pytest.raises(ValueError):
        env.step((0, 0))
    with pytest.raises(ValueError):
        env.submit_choice(0, 120)
    env.advance_time(500)
    assert env.submit_choice(0, 2).needs_action == (False, True)
    assert not env.drain_pkai_events()
    assert not env.observe(0)["needs_action"]
    assert not env.observe(0)["preview_mask"].any()
    env.advance_time(500)
    env.cancel_choice(0)
    assert env.clock["decision_ms"] == [89500, 89000]
    assert env.observe(0)["preview_mask"].all()
    env.submit_choice(0, 0)
    env.submit_choice(1, 0)
    with pytest.raises(ValueError):
        env.cancel_choice(0)
    assert env.clock["personal_ms"] == [420000] * 2
    assert env.forfeit(1).rewards == (1, -1)
    assert env.full_pkai_log()[-1]["reason"] == "forfeit"
    with pytest.raises(ValueError):
        env.forfeit(0)
    assert env.advance_time(100).rewards == (0, 0)


def test_auto_and_forced_switch():
    env = start()
    env.advance_time(90000 + 3000)
    assert env.phase == Phase.TURN
    assert list(env.engine.party_order(0)) == [0, 1, 2]
    env.submit_choice(1, 0)
    env.advance_time(52000)
    assert env.clock["personal_ms"] == [365000, 417000]
    for _ in range(50):
        if env.phase == Phase.FORCE_SWITCH and env.engine.needs_action(0) != env.engine.needs_action(1):
            waiting = int(env.engine.needs_action(0))
            before = env.clock["personal_ms"]
            env.advance_time(55000)
            assert env.clock["personal_ms"][waiting] == before[waiting]
            assert env.clock["personal_ms"][1 - waiting] == before[1 - waiting] - 55000
            return
        for s in range(2):
            if env.engine.needs_action(s):
                env.submit_choice(s, env.observe(s)["battle_mask"].nonzero()[0][0])
    pytest.fail("expected a forced switch")


def test_disconnect_and_match_deadlines():
    env = start()
    env.set_connected(0, False)
    env.advance_time(100000)
    assert env.clock["decision_ms"] == [90000, 0]
    with pytest.raises(ValueError):
        env.cancel_choice(1)
    env.set_connected(0, True)
    env.submit_choice(0, 0)
    env.set_connected(0, False)
    assert env.advance_time(200000).winner == 1
    assert env.drain_pkai_events()[-1]["reason"] == "timeout"
    env = start(match_ms=91000)
    result = env.advance_time(92000)
    assert result.terminated and env.clock["match_ms"] == 0
    assert env.clock["personal_ms"] == [419000] * 2


def test_personal_clock():
    # Repeated Protect keeps both sides alive for the whole personal bank.
    team = TEAM.replace("- Flamethrower", "- Protect").replace("- Solar Beam\n- Protect", "- Solar Beam")
    for both in [False, True]:
        env = Singles63Env()
        env.reset(team, team, official=True)
        env.advance_time(90000)
        for _ in range(8):
            if not both:
                env.submit_choice(1, 0)
            result = env.advance_time(55000)
        assert result.terminated and env.engine.end_reason == "timeout"
        assert result.winner == (None if both else 1)


def test_cli():
    commands = "1 2 3\n" + ("0\n9\n10\n" * 100)
    run = subprocess.run(
        [sys.executable, "-m", "pokax.singles_63.play"],
        input=commands,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert "Turn 1" in run.stdout and run.stdout.strip().endswith("ko")


def test_whole_match_judge_uses_hp():
    env = Singles63Env()
    env.reset(TEAM, TEAM, official=True, match_ms=100)
    env.submit_choice(0, 0)
    env.submit_choice(1, 0)
    env.submit_choice(0, 0)  # Flamethrower hits while the other Charizard charges Solar Beam.
    env.submit_choice(1, 2)
    assert env.advance_time(100).winner == 0
    assert env.engine.end_reason == "timeout"


def test_cancel_during_turn_preserves_time_and_rng():
    env = start()
    env.advance_time(90000)
    seed = env.engine.showdown_seed
    mask = env.observe(0)["battle_mask"]
    env.advance_time(3000)
    env.submit_choice(0, 0)
    env.advance_time(4000)
    assert not env.observe(0)["battle_mask"].any()
    env.cancel_choice(0)
    assert (env.observe(0)["battle_mask"] == mask).all()
    assert env.clock["personal_ms"] == [417000, 413000]
    assert env.engine.showdown_seed == seed
    env.submit_choice(0, 1)
    env.submit_choice(1, 0)
    with pytest.raises(ValueError):
        env.cancel_choice(0)
