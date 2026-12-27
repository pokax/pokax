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
STAT_NAMES = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")


class Member(NamedTuple):
    species: str
    ability: str
    moves: tuple[str, ...]
    item: str = ""
    nature: str = "hardy"
    sp: tuple[int, ...] = (0, 0, 0, 0, 0, 0)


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
    contact_damage: np.ndarray | None  # [side, attacker, move, defender]
    multiscale: np.ndarray | None
    shell_bell: np.ndarray | None
    leftovers: np.ndarray | None
    entry_boosts: np.ndarray | None  # [target side, target, entrant, Atk/SpA]
    move_kind: np.ndarray | None  # 0 physical, 1 special, 2 Swords Dance
    staged_base: np.ndarray | None  # base damage with an extra axis for -6..+6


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
    if any(m.staged_base is not None for m in matches):
        # Lanes without stat changes still need their neutral damage table.
        matches = [
            m if m.staged_base is not None else m._replace(staged_base=np.broadcast_to(m.base[..., None], (*m.base.shape, 13)))
            for m in matches
        ]

    def stack(values):
        sample = next((v for v in values if v is not None), None)
        if sample is None:
            return None
        return np.stack([np.zeros_like(sample) if v is None else v for v in values])

    tables = Matchup(*(stack(values) for values in zip(*matches, strict=True)))
    return MatchupPool(tables, ids.astype(np.int32))


# In this subset there are no weather, terrain or nonvolatile status changes.
# Abilities and types cannot be suppressed or changed in this subset.
_ABILITIES = set("""
chlorophyll solarpower raindish immunity sandveil innerfocus snowcloak
lightmetal rockhead guts unnerve unburden damp sandrush icebody leafguard
synchronize quickfeet hydration telepathy competitive steadfast
roughskin ironbarbs levitate multiscale intimidate
""".split())
_MOVES = set("""
aerialace aquajet brickbreak bulletpunch crosschop dragonclaw dragonpulse
drillrun earthquake extremespeed hypervoice iceshard leafblade megahorn
nightslash powergem psychocut quickattack seedbomb shadowclaw slash
smartstrike stoneedge surf xscissor uturn voltswitch flipturn swordsdance
""".split())


def reference_team(team: tuple[Member, ...]) -> str:
    """Showdown's Champions format reads stat points from the EVs line."""
    sets = []
    for m in team:
        name = f"{m.species} (M)" + (f" @ {m.item}" if m.item else "")
        lines = [name, f"Ability: {m.ability}", "Level: 50"]
        spread = [f"{n} {stat}" for n, stat in zip(m.sp, STAT_NAMES, strict=True) if n]
        if spread:
            lines.append("EVs: " + " / ".join(spread))
        lines.append(f"{m.nature.capitalize()} Nature")
        lines.extend(f"- {move}" for move in m.moves)
        sets.append("\n".join(lines))
    return "\n\n".join(sets)


def _stats(member, base, natures):
    """Level-50 Champions SP, matching rust/src/ruleset.rs compute_stats."""
    if member.nature not in natures:
        raise ValueError(f"unknown nature: {member.nature}")
    if len(member.sp) != 6 or any(type(v) is not int or not 0 <= v <= 32 for v in member.sp) or sum(member.sp) > 66:
        raise ValueError("expected six integer stat points in 0..32 totaling at most 66")
    nature = natures[member.nature]
    result = {}
    for stat, points in zip(STAT_NAMES, member.sp, strict=True):
        key = stat.lower()
        if key == "hp":
            result[key] = 1 if base[key] == 1 else base[key] + points + 75
        else:
            percent = 110 if nature["plus"] == key else 90 if nature["minus"] == key else 100
            result[key] = (base[key] + points + 20) * percent // 100
    return result


def compile_matchup(left: tuple[Member, ...], right: tuple[Member, ...]) -> Matchup:
    """Compile stats and damage tables on the host using canonical dex IDs."""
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

    stats = [[_stats(m, species[m.species]["baseStats"], data["natures"]) for m in team] for team in teams]
    hp = np.empty((2, 6), np.int32)
    speed = np.empty_like(hp)
    pp, priority, accuracy, crit, stab = (np.empty((2, 6, 4), np.int32) for _ in range(5))
    base = np.empty((2, 6, 4, 6), np.int32)
    use_stages = any(m.ability == "intimidate" or "swordsdance" in m.moves for team in teams for m in team)
    staged_base = np.empty((*base.shape, 13), np.int32) if use_stages else None
    move_kind = np.empty_like(pp) if use_stages else None
    entry_boosts = np.zeros((2, 6, 6, 2), np.int32) if use_stages else None
    levels = np.arange(-6, 7, dtype=np.int32)
    eff = np.empty_like(base)
    pivot = np.zeros_like(pp, dtype=np.bool_)
    contact = np.zeros_like(pivot)
    for s, team in enumerate(teams):
        for i, member in enumerate(team):
            me = species[member.species]
            hp[s, i] = stats[s][i]["hp"]
            speed[s, i] = stats[s][i]["spe"]
            if use_stages and member.ability != "innerfocus":
                for j, entrant in enumerate(teams[1 - s]):
                    if entrant.ability == "intimidate":
                        entry_boosts[s, i, j] = (-1, 2 if member.ability == "competitive" else 0)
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
                power = 22 * mv["basePower"] * stats[s][i][a]
                if use_stages:
                    move_kind[ix] = 2 if name == "swordsdance" else int(a == "spa")
                    # Rust rounds the modified attack stat before applying move power.
                    modified = stats[s][i][a] * (2 + np.maximum(levels, 0)) // (2 + np.maximum(-levels, 0))
                    stage_power = 22 * mv["basePower"] * np.maximum(1, modified)
                for j, target in enumerate(teams[1 - s]):
                    foe = species[target.species]
                    base[ix][j] = power // stats[1 - s][j][d] // 50 + 2
                    if use_stages:
                        staged_base[ix][j] = stage_power // stats[1 - s][j][d] // 50 + 2
                    multiplier = 4
                    for element in foe["types"]:
                        code = data["typechart"][element].get(mv["type"], 0)
                        multiplier = multiplier * (2, 4, 1, 0)[code] // 2
                    if mv["type"] == "Ground" and target.ability == "levitate":
                        multiplier = 0
                    eff[ix][j] = multiplier
    if np.intersect1d(speed[0], speed[1]).size:
        raise ValueError("opposing speed ties require the full engine")
    items = np.array([[ITEM_NAMES.index(m.item) for m in team] for team in teams], np.int32)
    abilities = np.array([[m.ability for m in team] for team in teams])
    multiscale = abilities == "multiscale"
    # Both effects use the attacker's maximum HP, rounded independently.
    # No supported effect can remove a helmet or change the target's ability.
    rough = np.isin(abilities[::-1], ("roughskin", "ironbarbs"))
    helmet = items[::-1] == Item.ROCKY_HELMET
    recoil = np.maximum(1, hp[:, :, None] // 8) * rough[:, None, :]
    recoil += np.maximum(1, hp[:, :, None] // 6) * helmet[:, None, :]
    contact_damage = contact[..., None] * recoil[:, :, None, :]
    shell_bell = items == Item.SHELL_BELL
    leftovers = (items == Item.LEFTOVERS) * np.maximum(1, hp // 16)
    return Matchup(
        hp, speed, pp, priority, accuracy, crit, stab, base, pivot, eff,
        items if items.any() else None, contact_damage if contact_damage.any() else None,
        multiscale if multiscale.any() else None,
        shell_bell if shell_bell.any() else None, leftovers if leftovers.any() else None,
        entry_boosts, move_kind, staged_base,
    )
