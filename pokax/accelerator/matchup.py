"""Compile a checked direct-damage singles matchup for the device kernel."""

import json
from enum import IntEnum
from typing import NamedTuple

import numpy as np

from pokax.common.constants import format_json_path


class Item(IntEnum):
    NONE = 0
    FOCUS_SASH = 1
    SITRUS_BERRY = 2
    ORAN_BERRY = 3
    LEFTOVERS = 4
    SHELL_BELL = 5
    ROCKY_HELMET = 6


ITEM_NAMES = ("", "focussash", "sitrusberry", "oranberry", "leftovers", "shellbell", "rockyhelmet")
CONSUMABLES = {"focussash", "sitrusberry", "oranberry"}


class Member(NamedTuple):
    species: str
    ability: str
    moves: tuple[str, ...]
    item: str = ""


class Matchup(NamedTuple):
    hp: np.ndarray           # [side, mon]
    speed: np.ndarray
    pp: np.ndarray           # [side, mon, move]
    priority: np.ndarray
    accuracy: np.ndarray     # 0 means no accuracy roll
    crit: np.ndarray         # denominator
    stab: np.ndarray
    base: np.ndarray         # [side, mon, move, opposing mon]
    pivot: np.ndarray        # successful hit requests a mid-turn replacement
    effectiveness: np.ndarray  # quarter units, 0 = immune
    items: np.ndarray | None  # omit item state entirely for item-free kernels
    # Permanent items cannot move or be consumed in this subset. Compile their
    # effects only for batches that use them, indexed by stable member IDs.
    helmet_damage: np.ndarray | None  # [side, attacker, move] for hits into a helmet
    shell_bell: np.ndarray | None
    leftovers: np.ndarray | None


class MatchupPool(NamedTuple):
    """One leading table axis for unique matchups, one integer per game."""

    tables: Matchup
    ids: np.ndarray


def compile_pool(pairs: list[tuple[tuple[Member, ...], tuple[Member, ...]]], ids: np.ndarray) -> MatchupPool:
    """Validate the schedule on the host before device gathers can clamp bad indices."""
    ids = np.asarray(ids)
    if not pairs or ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu":
        raise ValueError("expected matchups and a nonempty vector of integer matchup IDs")
    if ids.min() < 0 or ids.max() >= len(pairs):
        raise ValueError("matchup ID out of range")
    matches = [compile_matchup(*pair) for pair in pairs]

    def stack(values):
        sample = next((v for v in values if v is not None), None)
        if sample is None:
            return None
        return np.stack([np.zeros_like(sample) if v is None else v for v in values])

    tables = Matchup(*(stack(values) for values in zip(*matches, strict=True)))
    return MatchupPool(tables, ids.astype(np.int32))


# In this subset there are no weather, terrain, status or stat changes.
# No incoming ability may react to damage, new targets, or switches.
_ABILITIES = set("""
chlorophyll solarpower raindish immunity sandveil innerfocus snowcloak
lightmetal rockhead guts unnerve unburden damp sandrush icebody leafguard
synchronize quickfeet hydration telepathy competitive steadfast
""".split())
_MOVES = set("""
aerialace aquajet brickbreak bulletpunch crosschop dragonclaw dragonpulse
drillrun earthquake extremespeed hypervoice iceshard leafblade megahorn
nightslash powergem psychocut quickattack seedbomb shadowclaw slash
smartstrike stoneedge surf xscissor uturn voltswitch flipturn
""".split())


def reference_team(team: tuple[Member, ...]) -> str:
    """Use fixed gender and Hardy to mark zero stat points as intentional in Showdown."""
    return "\n\n".join(
        f"{m.species} (M)" + (f" @ {m.item}" if m.item else "")
        + f"\nAbility: {m.ability}\nLevel: 50\nHardy Nature\n"
        + "\n".join(f"- {move}" for move in m.moves)
        for m in team
    )


def compile_matchup(left: tuple[Member, ...], right: tuple[Member, ...]) -> Matchup:
    """Use canonical dex IDs, neutral nature, zero SP and supported held items."""
    data = json.loads(format_json_path("gen9championsbssregmd").read_text())
    species = {s["id"]: s for s in data["species"]}
    moves = {m["id"]: m for m in data["moves"]}
    teams = (left, right)
    for side, team in enumerate(teams):
        held = [m.item for m in team if m.item]
        if len(held) != len(set(held)):
            raise ValueError("duplicate held item")
        if any(item in ("sitrusberry", "oranberry") for item in held) and any(
            m.ability == "unnerve" for m in teams[1 - side]
        ):
            raise ValueError("berries against Unnerve require the full engine")
        if len(team) != 6 or len({m.species for m in team}) != 6:
            raise ValueError("expected six distinct species per team")
        for m in team:
            sp = species.get(m.species)
            if not sp or sp["forme"] or sp["battleOnly"] or sp["gender"] in ("F", "N"):
                raise ValueError(f"unsupported species: {m.species}")
            abilities = {a.lower().replace(" ", "") for a in sp["abilities"].values()}
            if m.ability not in _ABILITIES or m.ability not in abilities:
                raise ValueError(f"unsupported ability: {m.ability}")
            if m.item not in ITEM_NAMES or (m.item in CONSUMABLES and m.ability == "unburden"):
                raise ValueError(f"unsupported held item or interaction: {m.item}/{m.ability}")
            if len(m.moves) != 4 or len(set(m.moves)) != 4:
                raise ValueError("expected four distinct moves per member")
            for move in m.moves:
                if move not in _MOVES or move not in data["learnsets"][m.species]:
                    raise ValueError(f"unsupported move: {m.species}/{move}")

    hp = np.empty((2, 6), np.int32)
    speed = np.empty_like(hp)
    pp, priority, accuracy, crit, stab = (np.empty((2, 6, 4), np.int32) for _ in range(5))
    base = np.empty((2, 6, 4, 6), np.int32)
    eff = np.empty_like(base)
    pivot = np.zeros_like(pp, dtype=np.bool_)
    contact = np.zeros_like(pivot)
    for s, team in enumerate(teams):
        for i, member in enumerate(team):
            me = species[member.species]
            hp[s, i] = me["baseStats"]["hp"] + 75
            speed[s, i] = me["baseStats"]["spe"] + 20
            for slot, name in enumerate(member.moves):
                mv = moves[name]
                ix = (s, i, slot)
                pp[ix] = (min(20, mv["pp"]) // 5 + 1) * 4
                priority[ix] = mv["priority"]
                pivot[ix] = mv.get("selfSwitch") is True
                contact[ix] = bool(mv["flags"].get("contact"))
                accuracy[ix] = 0 if mv["accuracy"] is True else mv["accuracy"]
                crit[ix] = {1: 24, 2: 8}[mv["critRatio"]]
                stab[ix] = mv["type"] in me["types"]
                a, d = ("atk", "def") if mv["category"] == "Physical" else ("spa", "spd")
                power = 22 * mv["basePower"] * (me["baseStats"][a] + 20)
                for j, target in enumerate(teams[1 - s]):
                    foe = species[target.species]
                    base[ix][j] = power // (foe["baseStats"][d] + 20) // 50 + 2
                    multiplier = 4
                    for element in foe["types"]:
                        code = data["typechart"][element].get(mv["type"], 0)
                        multiplier = multiplier * (2, 4, 1, 0)[code] // 2
                    eff[ix][j] = multiplier
    if np.intersect1d(speed[0], speed[1]).size:
        raise ValueError("opposing speed ties require the full engine")
    items = np.array([[ITEM_NAMES.index(m.item) for m in team] for team in teams], np.int32)
    helmet_damage = None
    if (items == Item.ROCKY_HELMET).any():
        helmet_damage = contact * np.maximum(1, hp[:, :, None] // 6)
    shell_bell = items == Item.SHELL_BELL
    leftovers = (items == Item.LEFTOVERS) * np.maximum(1, hp // 16)
    return Matchup(
        hp, speed, pp, priority, accuracy, crit, stab, base, pivot, eff,
        items if items.any() else None, helmet_damage,
        shell_bell if shell_bell.any() else None, leftovers if leftovers.any() else None,
    )
