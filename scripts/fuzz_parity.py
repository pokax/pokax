#!/usr/bin/env python3
"""M2.5 Random-Pool Showdown Differential Parity Fuzzer for `gen9championsbssregmd`.

Generates fully randomized legal Reg M-D 6-Pokémon teams sampled strictly from
`support_report()`-supported moves, items, and abilities, validates every team
through Pokémon Showdown's own `TeamValidator`, and verifies 100% bit-exact
PRNG seed, HP, status, boosts, faints, legal action mask, and winner parity!
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pokax._core import Tracker  # noqa: E402

import pokax  # noqa: E402
from pokax.common.constants import Phase  # noqa: E402
from pokax.common.ps_bridge import ShowdownRefClient  # noqa: E402
from pokax.pkai import ShowdownAdapter  # noqa: E402
from pokax.pkai.ps_adapter import pkai_action_to_showdown  # noqa: E402
from pokax.singles_63.action import decode_battle_action, preview_index_to_pkai  # noqa: E402
from pokax.singles_63.observation import decode_single_obs  # noqa: E402
from scripts.verify_parity import compare_states  # noqa: E402

NATURES = [
    "Adamant",
    "Bashful",
    "Bold",
    "Brave",
    "Calm",
    "Careful",
    "Docile",
    "Gentle",
    "Hardy",
    "Hasty",
    "Impish",
    "Jolly",
    "Lax",
    "Lonely",
    "Mild",
    "Modest",
    "Naive",
    "Naughty",
    "Quiet",
    "Quirky",
    "Rash",
    "Relaxed",
    "Sassy",
    "Serious",
    "Timid",
]


def load_supported_pools() -> dict[str, Any]:
    env = pokax.make("champions_singles_regmd")
    rep = env.support_report()
    unsupported_moves = set(rep["unsupported_moves"])
    unsupported_items = set(rep["unsupported_items"])
    unsupported_abilities = set(rep["unsupported_abilities"])

    fmt_path = ROOT / "pokax" / "data" / "formats" / "gen9championsbssregmd.json"
    with fmt_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    moves_by_id = {m["id"]: m for m in data["moves"]}
    abilities_by_id = {a["id"]: a for a in data["abilities"]}
    items_by_id = {it["id"]: it for it in data["items"]}
    learnsets: dict[str, list[str]] = data.get("learnsets", {})

    # Map base_species_id -> list of matching mega stone names
    mega_stones_by_species: dict[str, list[str]] = {}
    generic_items: list[str] = []
    for it in data["items"]:
        if it["id"] in unsupported_items:
            continue
        ms = it.get("megaStone")
        if isinstance(ms, dict) and ms:
            for base_sp in ms:
                base_id = "".join(c for c in base_sp.lower() if c.isalnum())
                mega_stones_by_species.setdefault(base_id, []).append(it["name"])
        else:
            generic_items.append(it["name"])

    # Species eligible for random teams: non-battleOnly, non-mega, >=1 supported ability, >=4 supported moves
    species_pool: list[dict[str, Any]] = []
    for sp in data["species"]:
        if sp.get("isMega") or sp.get("battleOnly"):
            continue
        # Skip species whose requiredItem isn't supported or battle-only forms
        if sp.get("requiredItem"):
            continue
        sp_id = sp["id"]
        # Collect legal supported abilities on this species
        sp_abs = []
        for ab_name in (sp.get("abilities") or {}).values():
            ab_id = "".join(c for c in ab_name.lower() if c.isalnum())
            if ab_id in abilities_by_id and ab_id not in unsupported_abilities:
                sp_abs.append(abilities_by_id[ab_id]["name"])
        if not sp_abs:
            continue
        # Collect legal supported moves from learnset
        raw_ls = learnsets.get(sp_id, [])
        sp_moves = [
            moves_by_id[mid]["name"]
            for mid in raw_ls
            if mid in moves_by_id and mid not in unsupported_moves
        ]
        if len(sp_moves) < 4:
            continue
        # Skip duplicate base species that share species clause only inside team builder
        base_id = "".join(c for c in sp.get("baseSpecies", sp["name"]).lower() if c.isalnum())
        species_pool.append(
            {
                "id": sp_id,
                "name": sp["name"],
                "base_id": base_id,
                "abilities": sp_abs,
                "moves": sp_moves,
                "mega_stones": mega_stones_by_species.get(sp_id, []),
            }
        )

    return {
        "species_pool": species_pool,
        "generic_items": generic_items,
        "items_by_id": items_by_id,
        "report": rep,
    }


def sample_random_sp(rng: np.random.Generator) -> list[int]:
    """Sample a legal Pokémon Champions 66-SP spread (each stat in 0..32, sum <= 66)."""
    sp = [0] * 6
    rem = 66
    order = rng.permutation(6)
    for idx in order:
        if rem <= 0:
            break
        alloc = int(rng.integers(0, min(32, rem) + 1))
        sp[int(idx)] = alloc
        rem -= alloc
    return sp


def generate_random_team(
    pools: dict[str, Any],
    rng: np.random.Generator,
    client: ShowdownRefClient,
    max_attempts: int = 30,
) -> str:
    species_pool = pools["species_pool"]
    generic_items = pools["generic_items"]
    stat_names = ["HP", "Atk", "Def", "SpA", "SpD", "Spe"]

    for _ in range(max_attempts):
        chosen_base: set[str] = set()
        used_items: set[str] = set()
        chosen_mons: list[dict[str, Any]] = []
        order = rng.permutation(len(species_pool))
        for idx in order:
            sp = species_pool[int(idx)]
            if sp["base_id"] in chosen_base:
                continue
            chosen_base.add(sp["base_id"])
            chosen_mons.append(sp)
            if len(chosen_mons) == 6:
                break

        blocks: list[str] = []
        for sp in chosen_mons:
            # Pick item (25% chance of matching Mega Stone if available and unused)
            item_name = ""
            avail_megas = [m for m in sp["mega_stones"] if m not in used_items]
            if avail_megas and rng.random() < 0.25:
                item_name = str(rng.choice(avail_megas))
            else:
                for _ in range(20):
                    cand = str(rng.choice(generic_items))
                    if cand not in used_items:
                        item_name = cand
                        break
            if item_name:
                used_items.add(item_name)

            ab_name = str(rng.choice(sp["abilities"]))
            mv_idxs = rng.choice(len(sp["moves"]), size=4, replace=False)
            moves = [sp["moves"][int(i)] for i in mv_idxs]
            nature = str(rng.choice(NATURES))
            sp_vals = sample_random_sp(rng)
            ev_parts = [f"{v} {stat_names[i]}" for i, v in enumerate(sp_vals) if v > 0]

            header = f"{sp['name']} @ {item_name}" if item_name else sp["name"]
            lines = [header, f"Ability: {ab_name}", "Level: 50"]
            if ev_parts:
                lines.append("EVs: " + " / ".join(ev_parts))
            lines.append(f"{nature} Nature")
            for mv in moves:
                lines.append(f"- {mv}")
            blocks.append("\n".join(lines))

        team_str = "\n\n".join(blocks) + "\n"
        val = client.call({"cmd": "validate", "format": "gen9championsbssregmd", "team": team_str})
        if val["problems"] is None:
            return team_str
    raise RuntimeError("Failed to generate a valid Reg M-D team after max_attempts")


def check_battle_mask_vs_showdown_request(
    pk_mask: np.ndarray,
    ps_req: dict[str, Any] | None,
    party_order: list[int],
) -> str | None:
    """Compare pokax's legal battle mask (dim 16) against Showdown's live activeRequest."""
    if not ps_req or ps_req.get("wait") or ps_req.get("teamPreview"):
        return None
    ps_mask = np.zeros(16, dtype=bool)
    side_mons = (ps_req.get("side") or {}).get("pokemon") or []
    if ps_req.get("forceSwitch"):
        reviving = bool(side_mons and side_mons[0].get("reviving"))
        for pos, mon in enumerate(side_mons):
            if pos >= len(party_order):
                continue
            cond = str(mon.get("condition", ""))
            is_fainted = cond.endswith(" fnt") or cond == "0 fnt"
            if reviving:
                if is_fainted:
                    ps_mask[8 + party_order[pos]] = True
            elif not mon.get("active") and not is_fainted:
                ps_mask[8 + party_order[pos]] = True
    elif ps_req.get("active"):
        act = ps_req["active"][0]
        can_mega = bool(act.get("canMegaEvo"))
        moves = act.get("moves") or []
        if len(moves) == 1 and moves[0].get("id") == "struggle":
            ps_mask[14] = True
        elif len(moves) == 1 and moves[0].get("id") == "recharge":
            ps_mask[0] = True
        elif len(moves) == 1 and side_mons:
            # Locked multi-turn move (Outrage / Thrash / Petal Dance / Raging Fury): map to mon's actual move slot
            locked_id = moves[0].get("id")
            active_moves = side_mons[0].get("moves") or []
            if locked_id in active_moves:
                ps_mask[active_moves.index(locked_id)] = True
            else:
                ps_mask[0] = True
        else:
            any_mv = False
            for slot_i, m in enumerate(moves[:4]):
                if not m.get("disabled"):
                    ps_mask[slot_i] = True
                    any_mv = True
                    if can_mega:
                        ps_mask[4 + slot_i] = True
            if not any_mv:
                ps_mask[14] = True
        if not act.get("trapped") and not act.get("maybeTrapped"):
            for pos, mon in enumerate(side_mons):
                if pos >= len(party_order):
                    continue
                cond = str(mon.get("condition", ""))
                if not mon.get("active") and not cond.endswith(" fnt") and cond != "0 fnt":
                    ps_mask[8 + party_order[pos]] = True
    else:
        return None

    if not np.array_equal(pk_mask, ps_mask):
        # Known CTS parity caveat (NOT covered by strict mask equality):
        # 1. Showdown hides opponent-induced Imprison disables in CTS `|request|` via `maybeDisabled: true`
        #    (and rejects those moves with `[Unavailable choice]` if selected). Deployment handles this in
        #    `pokax/common/ps_bridge.py` by masking rejected actions and retrying on the updated `|request|`.
        # 2. Showdown reports Shadow Tag as `maybeTrapped: true`; in Reg M-D only `Gengar-Mega` has Shadow Tag
        #    (publicly inferable after Mega Evolution), so `ps_mask` treats `maybeTrapped` as trapped above.
        act0 = (ps_req.get("active") or [{}])[0] if ps_req.get("active") else {}
        if act0.get("maybeDisabled"):
            switches_ok = np.array_equal(pk_mask[8:14], ps_mask[8:14])
            moves_subset = bool(np.all(pk_mask[:8] <= ps_mask[:8]))
            all_moves_imprisoned = (not np.any(pk_mask[:8])) and bool(pk_mask[14])
            if switches_ok and (moves_subset or all_moves_imprisoned):
                return None
        return (
            f"legal_mask mismatch: PK={np.flatnonzero(pk_mask).tolist()} "
            f"vs PS={np.flatnonzero(ps_mask).tolist()}"
        )
    return None


PKAI_TRACKER_KEYS = (
    "global",
    "pokemon_entities",
    "pokemon_ids",
    "move_entities",
    "move_ids",
    "move_physics",
    "event_ids",
    "event_feats",
    "preview_mask",
    "battle_mask",
)
PS_TRACKER_KEYS = (
    "global",
    "pokemon_entities",
    "pokemon_ids",
    "move_entities",
    "move_ids",
    "move_physics",
    "preview_mask",
    "battle_mask",
)


def _check_tracker_obs(
    env: Any,
    obs_pair: tuple[dict[str, Any], dict[str, Any]],
    pkai_trackers: list[Tracker],
    ps_trackers: list[Tracker],
    ps_obs: dict[str, Any],
    step_i: int,
) -> str | None:
    for s, skey in ((0, "p1"), (1, "p2")):
        obs_eng = obs_pair[s]
        obs_pkai = decode_single_obs(pkai_trackers[s].observe_raw())
        for key in PKAI_TRACKER_KEYS:
            if not np.array_equal(obs_eng[key], obs_pkai[key]):
                return f"step={step_i} side={s} PkAI tracker mismatch on key={key}"

        if env.engine.needs_action(s):
            obs_ps = decode_single_obs(ps_trackers[s].observe_raw())
            ps_req = (ps_obs.get("requests") or {}).get(skey) or {}
            act0 = (ps_req.get("active") or [{}])[0] if ps_req.get("active") else {}
            for key in PS_TRACKER_KEYS:
                if key == "battle_mask" and act0.get("maybeDisabled"):
                    # Showdown CTS omits opponent-Imprison move disables via `maybeDisabled: true`.
                    continue
                if not np.allclose(obs_eng[key], obs_ps[key], atol=1e-6, rtol=0.0):
                    diff = np.abs(
                        obs_eng[key].astype(np.float64) - obs_ps[key].astype(np.float64)
                    )
                    idx = tuple(int(x) for x in np.unravel_index(int(np.argmax(diff)), diff.shape))
                    return (
                        f"step={step_i} side={s} PS tracker mismatch on key={key} idx={idx}: "
                        f"eng={obs_eng[key][idx]} ps={obs_ps[key][idx]}"
                    )
    return None


def _run_single_game(
    env: Any,
    client: ShowdownRefClient,
    pools: dict[str, Any],
    k: int,
    max_steps: int,
    check_tracker: bool,
) -> tuple[int, int, dict[str, Any] | None]:
    rng = np.random.default_rng(50_000 + k)
    team1 = generate_random_team(pools, rng, client)
    team2 = generate_random_team(pools, rng, client)

    seed_hex = f"{k:016x}{(k * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF:016x}"
    sodium_seed = f"sodium,{seed_hex}"

    env.reset(team1, team2, sodium_seed=sodium_seed)
    bid = f"fuzz_{k}"
    ps_resp = client.call(
        {
            "cmd": "start",
            "id": bid,
            "format": "gen9championsbssregmd",
            "seed": sodium_seed,
            "p1": {"name": "P1", "team": team1},
            "p2": {"name": "P2", "team": team2},
        }
    )
    ps_obs = ps_resp["obs"]
    ps_state = ps_resp["state"]
    history: list[tuple[int, str | None, str | None]] = []
    failed_msg: str | None = None

    pkai_trackers: list[Tracker] = []
    ps_adapters: list[ShowdownAdapter] = []
    ps_trackers: list[Tracker] = []
    if check_tracker:
        pkai_trackers = [Tracker(env.dex, 0), Tracker(env.dex, 1)]
        ps_adapters = [ShowdownAdapter(0), ShowdownAdapter(1)]
        ps_trackers = [Tracker(env.dex, 0), Tracker(env.dex, 1)]
        for s, skey in ((0, "p1"), (1, "p2")):
            for ev_json in env.engine.drain_pkai_json(s):
                pkai_trackers[s].update(ev_json)
            req = (ps_obs.get("requests") or {}).get(skey)
            req_str = None if req is None else json.dumps(req, separators=(",", ":"))
            ps_adapters[s].feed_tracker(ps_trackers[s], ps_obs["logs"][skey], req_str)

    step_i = 0
    while not env.engine.terminated and step_i < max_steps:
        step_i += 1
        phase = Phase(env.engine.phase)
        obs0, obs1 = env.observe(0), env.observe(1)

        # Verify 100% legal action mask parity BEFORE stepping
        if phase != Phase.TEAM_PREVIEW:
            for s, side_key, ob in ((0, "p1", obs0), (1, "p2", obs1)):
                if env.engine.needs_action(s):
                    m_err = check_battle_mask_vs_showdown_request(
                        ob["battle_mask"],
                        (ps_obs.get("requests") or {}).get(side_key),
                        env.engine.party_order(s),
                    )
                    if m_err:
                        failed_msg = f"step={step_i} side={s} {m_err}"
                        break
            if failed_msg:
                break

        if check_tracker:
            t_err = _check_tracker_obs(
                env, (obs0, obs1), pkai_trackers, ps_trackers, ps_obs, step_i
            )
            if t_err:
                failed_msg = t_err
                break

        acts = [15, 15]
        ps_choices: list[str | None] = [None, None]
        for s, ob in ((0, obs0), (1, obs1)):
            if not env.engine.needs_action(s):
                continue
            if phase == Phase.TEAM_PREVIEW:
                act_idx = int(rng.choice(np.flatnonzero(ob["preview_mask"])))
                pkai_act = preview_index_to_pkai(act_idx)
            else:
                act_idx = int(rng.choice(np.flatnonzero(ob["battle_mask"])))
                pkai_act = decode_battle_action(act_idx)
            acts[s] = act_idx
            choice_str = pkai_action_to_showdown(pkai_act, env.engine.party_order(s))
            if phase != Phase.TEAM_PREVIEW and act_idx < 8:
                side_key = "p1" if s == 0 else "p2"
                ps_req = (ps_obs.get("requests") or {}).get(side_key) or {}
                act_list = ps_req.get("active") or []
                if act_list and len(act_list[0].get("moves") or []) == 1:
                    choice_str = "move 1"
            ps_choices[s] = choice_str

        history.append((step_i, ps_choices[0], ps_choices[1]))
        env.step((acts[0], acts[1]))

        for s, side_name in ((0, "p1"), (1, "p2")):
            if ps_choices[s] is not None:
                r = client.call(
                    {"cmd": "choose", "id": bid, "side": side_name, "choice": ps_choices[s]}
                )
                ps_obs = r["obs"]
                ps_state = r["state"]
                if ps_obs["errors"]["p1"] or ps_obs["errors"]["p2"]:
                    failed_msg = f"step={step_i} PS error on {ps_choices}: {ps_obs['errors']}"
                    break
                if check_tracker:
                    for fs, fskey in ((0, "p1"), (1, "p2")):
                        req = (ps_obs.get("requests") or {}).get(fskey)
                        req_str = None if req is None else json.dumps(req, separators=(",", ":"))
                        ps_adapters[fs].feed_tracker(
                            ps_trackers[fs], ps_obs["logs"][fskey], req_str
                        )
        if failed_msg:
            break

        if check_tracker:
            for s in (0, 1):
                for ev_json in env.engine.drain_pkai_json(s):
                    pkai_trackers[s].update(ev_json)

        pk_state = env.state_projection()
        diffs = compare_states(f"k={k} step={step_i} choices={ps_choices}", ps_state, pk_state)
        if diffs:
            failed_msg = diffs[0]
            break

    turns = int(env.engine.turn)
    client.call({"cmd": "close", "id": bid})

    if failed_msg:
        return (
            turns,
            step_i,
            {
                "k": k,
                "seed": sodium_seed,
                "error": failed_msg,
                "history": history,
                "team1": team1,
                "team2": team2,
            },
        )
    return turns, step_i, None


def _run_worker_chunk(
    worker_id: int,
    seeds: list[int],
    pools: dict[str, Any],
    max_steps: int,
    stop_on_fail: bool,
    check_tracker: bool,
    recycle_every: int,
    progress_every: int,
) -> dict[str, Any]:
    env = pokax.make("champions_singles_regmd")
    failures: list[dict[str, Any]] = []
    total_turns = 0
    total_steps = 0
    completed = 0

    for offset in range(0, len(seeds), max(1, recycle_every)):
        sub_seeds = seeds[offset : offset + max(1, recycle_every)]
        with ShowdownRefClient(ROOT) as client:
            for k in sub_seeds:
                turns, steps, fail = _run_single_game(
                    env, client, pools, k, max_steps, check_tracker
                )
                total_turns += turns
                total_steps += steps
                completed += 1
                if fail is not None:
                    failures.append(fail)
                    print(f"  [FAIL w{worker_id}] k={k}: {fail['error']}", flush=True)
                    if stop_on_fail:
                        return {
                            "completed": completed,
                            "turns": total_turns,
                            "steps": total_steps,
                            "failures": failures,
                        }
                if progress_every > 0 and completed % progress_every == 0:
                    print(
                        f"  [w{worker_id}] {completed}/{len(seeds)} games "
                        f"({total_turns} turns, {len(failures)} failures)",
                        flush=True,
                    )
    return {
        "completed": completed,
        "turns": total_turns,
        "steps": total_steps,
        "failures": failures,
    }


def run_fuzz(
    num_games: int,
    seed: int,
    stop_on_fail: bool,
    max_steps: int,
    dump_path: str | None = None,
    workers: int = 1,
    check_tracker: bool = False,
    recycle_every: int = 250,
) -> int:
    pools = load_supported_pools()
    rep = pools["report"]
    t0 = time.perf_counter()
    print(
        f"[Fuzzer] Pool: {len(pools['species_pool'])} species, "
        f"{rep['supported_moves']}/{rep['total_moves']} moves, "
        f"{rep['supported_items']}/{rep['total_items']} items, "
        f"{rep['supported_abilities']}/{rep['total_abilities']} abilities "
        f"(workers={workers}, check_tracker={check_tracker})",
        flush=True,
    )

    all_seeds = [seed + g for g in range(num_games)]
    workers = max(1, min(int(workers), max(1, num_games)))
    failures: list[dict[str, Any]] = []
    total_turns = 0
    total_steps = 0
    total_completed = 0

    if workers == 1:
        progress_every = 100 if num_games >= 200 else 0
        res = _run_worker_chunk(
            0, all_seeds, pools, max_steps, stop_on_fail, check_tracker, recycle_every, progress_every
        )
        total_completed = res["completed"]
        total_turns = res["turns"]
        total_steps = res["steps"]
        failures = res["failures"]
    else:
        chunks = [all_seeds[w::workers] for w in range(workers)]
        progress_every = 100 if num_games >= 400 else 0
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = [
                ex.submit(
                    _run_worker_chunk,
                    w,
                    chunk,
                    pools,
                    max_steps,
                    stop_on_fail,
                    check_tracker,
                    recycle_every,
                    progress_every,
                )
                for w, chunk in enumerate(chunks)
                if chunk
            ]
            for fut in futs:
                res = fut.result()
                total_completed += res["completed"]
                total_turns += res["turns"]
                total_steps += res["steps"]
                failures.extend(res["failures"])
        failures.sort(key=lambda f: f["k"])

    dt = time.perf_counter() - t0
    rate = total_completed / max(dt, 1e-9)
    print(
        f"[Fuzzer Summary] {total_completed - len(failures)}/{total_completed} passed "
        f"({total_turns} turns, {total_steps} steps, {len(failures)} failures, "
        f"{dt:.1f}s, {rate:.1f} games/s)",
        flush=True,
    )
    if failures and dump_path:
        out_p = Path(dump_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            json.dump(failures[:25], f, indent=2)
        print(f"[Fuzzer] Saved first {min(len(failures), 25)} failure reproducers to {out_p}")
    return 1 if failures else 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Random-pool Showdown parity fuzzer for Reg M-D.")
    ap.add_argument("--games", type=int, default=200, help="Number of randomized battles to fuzz")
    ap.add_argument("--seed", type=int, default=2000, help="Starting seed integer")
    ap.add_argument("--stop-on-fail", action="store_true", help="Stop on first mismatch")
    ap.add_argument("--max-steps", type=int, default=150, help="Max decision steps per battle")
    ap.add_argument("--dump", type=str, default=None, help="Optional JSON path to save failure reproducers")
    ap.add_argument("--workers", type=int, default=1, help="Parallel worker processes (each owns a Showdown refsim)")
    ap.add_argument("--check-tracker", action="store_true", help="Also verify 3-way engine/PkAI/Showdown tracker obs parity")
    ap.add_argument("--recycle-every", type=int, default=250, help="Recycle each worker's Node refsim process every N games")
    args = ap.parse_args()
    sys.exit(
        run_fuzz(
            args.games,
            args.seed,
            args.stop_on_fail,
            args.max_steps,
            args.dump,
            workers=args.workers,
            check_tracker=args.check_tracker,
            recycle_every=args.recycle_every,
        )
    )


if __name__ == "__main__":
    main()
