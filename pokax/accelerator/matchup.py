"""Compile a checked direct-damage singles matchup for the device kernel."""

import json
from enum import IntEnum
from functools import cache
from typing import NamedTuple

import numpy as np

import pokax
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
    gender: str = "M"  # empty requests a battle RNG draw for variable-gender species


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
    genders: np.ndarray | None  # -1 random, 0 male, 1 female, 2 genderless
    guards: np.ndarray | None  # Protect and Detect share the same success counter
    tie_buckets: np.ndarray | None  # residual handler bitmask, omitted when no speeds can tie


class MatchupPool(NamedTuple):
    """One leading table axis for unique matchups, one integer per game."""

    tables: Matchup
    ids: np.ndarray


def sample_pool(teams: list[tuple[Member, ...]], games: int, seed: int) -> MatchupPool:
    """Sample both seats independently with replacement, compiling only sampled pairs.

    The schedule RNG is independent of the per-game battle and policy streams.
    """
    if not teams or games < 1:
        raise ValueError("expected nonempty teams and a positive game count")
    seats = np.random.default_rng(seed).integers(len(teams), size=(games, 2))
    unique, ids = np.unique(seats, axis=0, return_inverse=True)
    pairs = [(teams[a], teams[b]) for a, b in unique]
    return compile_pool(pairs, ids.reshape(-1))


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
smartstrike stoneedge surf xscissor uturn voltswitch flipturn swordsdance protect detect
""".split())


def reference_team(team: tuple[Member, ...]) -> str:
    """Showdown's Champions format reads stat points from the EVs line."""
    sets = []
    for m in team:
        suffix = f" ({m.gender})" if m.gender in ("M", "F") else ""
        name = m.species + suffix + (f" @ {m.item}" if m.item else "")
        lines = [name, f"Ability: {m.ability}", "Level: 50"]
        spread = [f"{n} {stat}" for n, stat in zip(m.sp, STAT_NAMES, strict=True) if n]
        if spread:
            lines.append("EVs: " + " / ".join(spread))
        lines.append(f"{m.nature.capitalize()} Nature")
        lines.extend(f"- {move}" for move in m.moves)
        sets.append("\n".join(lines))
    return "\n\n".join(sets)


@cache
def _validation_data():
    data = json.loads(format_json_path("gen9championsbssregmd").read_text())
    return {s["id"]: s for s in data["species"]}, data["learnsets"], data["natures"]


def compile_matchup(left: tuple[Member, ...], right: tuple[Member, ...]) -> Matchup:
    """Compile stats and damage tables on the host using canonical dex IDs."""
    species, learnsets, natures = _validation_data()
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
            if m.nature not in natures:
                raise ValueError(f"unknown nature: {m.nature}")
            if len(m.sp) != 6 or any(type(v) is not int or not 0 <= v <= 32 for v in m.sp) or sum(m.sp) > 66:
                raise ValueError("expected six integer stat points in 0..32 totaling at most 66")
            sp = species.get(m.species)
            if not sp or sp["forme"] or sp["battleOnly"]:
                raise ValueError(f"unsupported species: {m.species}")
            if m.gender and m.gender not in ((sp["gender"],) if sp["gender"] else ("M", "F")):
                raise ValueError(f"invalid gender for {m.species}")
            abilities = {a.lower().replace(" ", "") for a in sp["abilities"].values()}
            if m.ability not in _ABILITIES or m.ability not in abilities:
                raise ValueError(f"unsupported ability: {m.ability}")
            if m.item not in ITEM_NAMES or (m.item in CONSUMABLES and m.ability == "unburden"):
                raise ValueError(f"unsupported held item or interaction: {m.item}/{m.ability}")
            if not 1 <= len(m.moves) <= 4 or len(set(m.moves)) != len(m.moves):
                raise ValueError("expected one to four distinct moves per member")
            for move in m.moves:
                if move not in _MOVES or move not in learnsets[m.species]:
                    raise ValueError(f"unsupported move: {m.species}/{move}")

    # Use the full engine's team parser, level, nature, PP, damage and type
    # calculations once, before tracing. JIT execution never calls the host.
    env = pokax.make("champions_singles_regmd")
    env.reset(reference_team(left), reference_team(right), seed=0)
    use_stages = any(m.ability == "intimidate" or "swordsdance" in m.moves for team in teams for m in team)
    tables = env.engine._device_tables(use_stages)
    hp = np.asarray(tables["hp"], np.int32).reshape(2, 6)
    speed = np.asarray(tables["speed"], np.int32).reshape(2, 6)
    moves = np.asarray(tables["moves"], np.int32).reshape(2, 6, 5, 8)
    pp, priority, accuracy, crit, stab, pivot, contact, category = np.moveaxis(moves, -1, 0).copy()
    pp = pp[..., :4].copy()  # index 4 is the implicit Struggle attack
    pivot = pivot.astype(np.bool_)
    eff = np.asarray(tables["effectiveness"], np.int32).reshape(2, 6, 5, 6)
    damage = np.asarray(tables["damage"], np.int32)
    staged_base = damage.reshape(*eff.shape, 13) if use_stages else None
    base = staged_base[..., 6].copy() if use_stages else damage.reshape(eff.shape)
    guards = np.zeros_like(pivot)
    for s, team in enumerate(teams):
        for i, member in enumerate(team):
            for slot, move in enumerate(member.moves):
                guards[s, i, slot] = move in ("protect", "detect")
    move_kind = category if use_stages else None
    entry_boosts = None
    if use_stages:
        entry_boosts = np.zeros((2, 6, 6, 2), np.int32)
        for s, team in enumerate(teams):
            for i, member in enumerate(team):
                for j, entrant in enumerate(teams[1 - s]):
                    if entrant.ability == "intimidate" and member.ability != "innerfocus":
                        entry_boosts[s, i, j] = (-1, 2 if member.ability == "competitive" else 0)
    genders = np.array([[{"": -1, "M": 0, "F": 1, "N": 2}[m.gender or species[m.species]["gender"]]
                         for m in team] for team in teams], np.int32)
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
    buckets = None
    if np.intersect1d(speed[0], speed[1]).size:
        buckets = (leftovers > 0).astype(np.int32) | ((abilities == "hydration").astype(np.int32) << 1)
    return Matchup(
        hp, speed, pp, priority, accuracy, crit, stab, base, pivot, eff,
        items if items.any() else None, contact_damage if contact_damage.any() else None,
        multiscale if multiscale.any() else None,
        shell_bell if shell_bell.any() else None, leftovers if leftovers.any() else None,
        entry_boosts, move_kind, staged_base, genders if genders.any() else None,
        guards if guards.any() else None, buckets,
    )
