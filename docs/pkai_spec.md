# PkAI v2.0 Protocol Specification (Multi-Mode & Multi-Ruleset)

`PkAI` (Pokémon AI Protocol) is a canonical, strongly typed, viewer-isolated event and action protocol implemented purely in Rust (`rust/src/pkai/` → `pokax._core.pkai`), modeled after **Equim-chan/Mortal (`libriichi/src/mjai`)**, **Pokémon Showdown**, **OpenSpiel**, and **AlphaStar**.

`PkAI v2.0` is explicitly designed to express complete, lossless battles across **all competitive formats and rulesets** without breaking changes:
- **6-choose-3 Singles** (Pokémon Champions Ranked Reg M-D, SV Battle Stadium Singles)
- **6-choose-4 Doubles** (Pokémon Champions VGC Reg M-D Bo1/Bo3, SV VGC)
- **6-choose-6 Singles / Doubles** (Smogon OU / DOU)
- **Closed Team Sheets (CTS) & Open Team Sheets (OTS)**
- **Multi-generation gimmicks** (Champions Mega Evolution, SV Terastallization, mixed/none)

---

## 1. Core Design Guarantees

1. **Self-Describing Ruleset Header**: `start_battle` embeds a full `ruleset` object (`stat_system`, `status_ruleset`, `gimmick`, `pp_ruleset`, `level_cap`, `species_clause`, `item_clause`, `best_of`, `game_index`), so any `.pkai.jsonl(.zst|.gz)` replay or live client knows the exact rules from line 1.
2. **Deserialization-Time Bound Validation (Mortal Pattern)**: Rust `serde` strictly rejects out-of-range `side ∉ 0..=1`, `slot ∉ 0..=1`, `mon_id ∉ 0..=5`, `move_slot ∉ 0..=3`, `boost delta ∉ -6..=6`, and invalid `gimmick`/`target` tokens at parse time.
3. **Zero Hidden-Information Leakage by Construction**:
   - Every stream has an explicit `viewer` (`"p1" | "p2" | "spectator" | "omniscient"`).
   - Under CTS, opponent `ability`/`item`/`nature`/`sp`/`evs`/`ivs`/`stats`/`moves`/`tera_type` are `null`, opponent HP is quantized to `0..100 / 100`, RNG `seed` is `null`, and `choice` events of opponent are NEVER emitted.
   - Under `Illusion` (Zoroark / Zoroark-Hisui), `switch` carries the disguised apparent `mon_id`/`species`; only when Illusion breaks does `replace` reveal `true_mon_id`.
4. **100% Self-Contained Offline RL / BC Replays (`choice` Event)**:
   - Unlike MJAI (where every chosen action immediately becomes public), Pokémon is simultaneous-move: a slower Pokémon's chosen move can be cancelled by faint, flinch, sleep, freeze, or paralysis before `move` ever fires.
   - `PkAI v2.0` emits `choice { actor, action }` **strictly to `viewer == actor` and `viewer == omniscient`**, giving `ReplayLoader` exact ground-truth `(obs, action, mask)` pairs at EVERY decision point (including Team Preview and cancelled turns) with zero opponent leakage.
5. **Native Multi-Slot Doubles Representation**:
   - `request` carries per-slot `slot_requests: [SlotRequest]` (`slot`, `mon_id`, `force_switch`, `can_mega`, `can_tera`, `trapped`, `legal_move_mask`, `can_struggle`, `can_revive`) plus `legal_switch_mask`, `legal_revive_mask`, and optional private `own_stats` updates, cleanly representing asymmetric slot trapping, single-slot force switches, Revival Blessing, and joint constraints (no double-Mega, no switching both slots to the same bench mon).
   - `move` carries `targets: [{side, slot}]` and `spread: bool`; per-target outcomes (`damage`, `heal`, `miss`, `immune`, `activate`) are atomic events targeting a specific `(side, slot, mon_id)`.
   - Doubles positional/state mechanics are first-class: `swap_positions` (`Ally Switch`), `slot_condition` (`Wish` / `Future Sight` / `Healing Wish`), `forme_change`, `type_change`, `ability_change`, `move_set_change` (`Transform` / `Imposter` / `Mimic` / `Sketch`), `set_boosts` (`Haze` / `Clear Smog` / `Belly Drum` / `Topsy-Turvy` / `Psych Up` / `White Herb`), `replace` (`Illusion`), `revive` (`Revival Blessing`), `pp_change`.

---

## 2. Event Schema (`PkAI v2.0`)

### 2.1 Match Header & Team Preview

#### `start_battle`
```json
{
  "type": "start_battle",
  "pkai_version": "2.0",
  "format_id": "gen9championsbssregmd",
  "game_type": "singles",
  "active_slots": 1,
  "team_size": 6,
  "bring_size": 3,
  "open_team_sheets": false,
  "ruleset": {
    "stat_system": "champions_sp",
    "status_ruleset": "champions",
    "gimmick": "mega_only",
    "pp_ruleset": "champions_cap20",
    "level_cap": 50,
    "species_clause": true,
    "item_clause": true,
    "best_of": 1,
    "game_index": 1
  },
  "viewer": "p1",
  "seed": null
}
```

#### `team_preview`
`PreviewMon` supports both Champions SP (`sp`) and Mainline SV (`evs`, `ivs`, `tera_type`), all hidden (`null`) on `opp_team` under CTS.

### 2.2 Decision Gate & Private Action Record

#### `request`
```json
{
  "type": "request",
  "turn": 1,
  "phase": "turn",
  "actor": 0,
  "needs_action": true,
  "active_slots": 2,
  "slot_requests": [
    {"slot": 0, "mon_id": 0, "force_switch": false, "can_mega": true, "can_tera": false, "trapped": false, "legal_move_mask": 15, "can_struggle": false},
    {"slot": 1, "mon_id": 2, "force_switch": false, "can_mega": false, "can_tera": false, "trapped": true, "legal_move_mask": 15, "can_struggle": false}
  ],
  "legal_switch_mask": 40,
  "active_mon_ids": [0, 2],
  "brought_mon_ids": [0, 2, 3, 5],
  "legal_actions": []
}
```
> In Singles, `legal_actions` is populated explicitly; in Doubles, `slot_requests` + `legal_switch_mask` compactly specify the full joint legal action set without bloating logs.

#### `choice` (Private to `actor` and `omniscient` ONLY)
```json
{"type": "choice", "actor": 0, "action": {"type": "move", "slot": 0, "move_slot": 1, "gimmick": "mega", "target": "none"}}
```

### 2.3 Complete Atomic Battle Events

| Event `type` | Key Fields | Purpose / Multi-Mode Coverage |
|---|---|---|
| `turn` | `turn` | Turn boundary |
| `switch` | `side`, `slot`, `mon_id`, `species`, `hp_num`, `hp_den`, `status`, `reason` | Lead / switch / pivot / drag (apparent mon under Illusion) |
| `replace` | `side`, `slot`, `true_mon_id`, `species`, `hp_num`, `hp_den`, `status` | Illusion break (Zoroark / Zoroark-Hisui) |
| `swap_positions` | `side`, `slot_a`, `slot_b` | Doubles `Ally Switch` |
| `mega` | `side`, `slot`, `mon_id`, `new_species`, `item` | Mega Evolution (Champions / NatDex) |
| `terastallize` | `side`, `slot`, `mon_id`, `tera_type` | Terastallization (SV Mainline / VGC) |
| `forme_change` | `side`, `slot`, `mon_id`, `new_species`, `permanent` | Battle Bond, Disguise, Palafin, Transform, Aegislash |
| `type_change` | `side`, `slot`, `mon_id`, `types` | Protean, Libero, Color Change, Soak |
| `ability_change` | `side`, `slot`, `mon_id`, `ability`, `old_ability` | Skill Swap, Trace, Mummy, Entrainment |
| `move_set_change` | `side`, `slot`, `mon_id`, `moves: [(move_id, pp)]` | Transform, Imposter, Mimic, Sketch |
| `move` | `side`, `slot`, `mon_id`, `move`, `targets: [{side, slot}]`, `spread`, `failed` | Single-target, ally-target, and spread moves |
| `miss` | `side`, `slot`, `mon_id`, `target_side`, `target_slot`, `move` | Per-target miss (essential for Doubles spread moves) |
| `immune` | `side`, `slot`, `mon_id`, `reason` | Per-target type / ability immunity |
| `activate` | `side`, `slot`, `mon_id`, `effect` | Protect, Substitute, Focus Sash, Sturdy, Commander, etc. |
| `damage` / `heal` | `side`, `slot`, `mon_id`, `hp_num`, `hp_den`, `source`, (`crit`, `effectiveness`) | Exact HP for self/omniscient; `0..100/100` for opp |
| `status` / `cure_status` | `side`, `slot`, `mon_id`, `status`, `source` | Major status transitions |
| `cant` | `side`, `slot`, `mon_id`, `reason` | Par, Slp, Frz, Flinch, Recharge, Taunt |
| `boost` | `side`, `slot`, `mon_id`, `stat`, `delta (-6..=6)` | Incremental stat stage delta |
| `set_boosts` | `side`, `slot`, `mon_id`, `boosts: [i8; 7]`, `source` | Absolute stat reset/copy (`Haze`, `Clear Smog`, `Belly Drum`, `Heart Swap`) |
| `weather` / `terrain` | `weather`/`terrain`, `source` | Field weather & terrain |
| `field_effect` | `effect`, `active` | Trick Room, Gravity, Magic Room, Wonder Room |
| `side_condition` | `side`, `condition`, `layers` | Hazards, Screens, Tailwind, Wide/Quick Guard |
| `slot_condition` | `side`, `slot`, `condition`, `active` | Wish, Future Sight, Healing Wish |
| `volatile` | `side`, `slot`, `mon_id`, `volatile`, `active` | Substitute, Taunt, Encore, Disable, Leech Seed, Flash Fire, Commanding |
| `reveal_ability` | `side`, `slot`, `mon_id`, `ability` | Ability reveal |
| `reveal_item` | `side`, `slot`, `mon_id`, `item`, `state` (`held \| consumed \| removed \| tricked \| restored`) | Item reveal & ownership mutation |
| `pp_change` | `side`, `slot`, `mon_id`, `move`, `delta` | Spite, Eerie Spell, Pressure deductions |
| `revive` | `side`, `mon_id`, `hp_num`, `hp_den` | Revival Blessing |
| `faint` | `side`, `slot`, `mon_id` | Knockout |
| `end_battle` | `winner`, `turns`, `reason` | Match termination |

---

## 3. Action Schema (`PkAIAction`)

- `{"type": "team_select", "order": [2, 0, 5]}` (length `bring_size`: 3 for 63 Singles, 4 for 64 Doubles, 6 for 66 Singles)
- `{"type": "move", "slot": 0, "move_slot": 1, "gimmick": "none" | "mega" | "tera" | "dynamax" | "zmove", "target": "none" | "opp_0" | "opp_1" | "ally_0" | "ally_1"}`
- `{"type": "switch", "slot": 0, "to_mon": 4}`
- `{"type": "revive", "slot": 0, "to_mon": 4}` (`Revival Blessing` target selection)
- `{"type": "struggle", "slot": 0}`
- `{"type": "noop"}` (pass / empty slot / inactive side)
- `{"type": "joint", "slot_actions": [action_slot_0, action_slot_1]}` (Doubles simultaneous per-slot pair)

---

## 4. Implementation Architecture (Single Source of Truth in Rust)

Modeled after **Equim-chan/Mortal (`libriichi/src/mjai`)**, 100% of `PkAI v2.0` lives in Rust (`rust/src/pkai/`) and is exposed via `pokax._core.pkai`:
- `rust/src/pkai/event.rs`: All typed events/actions, `RulesetSpec`, `SlotRequest`, `ActionCandidate` (multi-slot + fast Singles bitmasks), `EventExt`/`Metadata`, serde bound validation, and `validate_viewer_isolation` (strictly blocking opponent `choice`, secret `PreviewMon` fields, RNG seed, and exact opp HP).
- `rust/src/pkai/codec.rs`: Canonical `singles_63` (120/60 preview + 16 battle) and multi-mode `pkai_to_showdown_choice` (Mega, Tera, Doubles targets, Joint pairs).
- `rust/src/pkai/ps_adapter.rs`: Native Rust `ShowdownAdapter` supporting both Singles (`active_slots=1`) and Doubles (`active_slots=2`, `p1a`/`p1b`/`p2a`/`p2b`).
- `rust/src/pkai/io.rs`: Native Rust `.pkai.jsonl`/`.zst`/`.gz` I/O and Rayon-parallel `ReplayLoader` extracting `(decision_obs, chosen_action_index)` directly from `request` + `choice` streams!
