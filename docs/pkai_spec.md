# PkAI v1.0 Protocol Specification

`PkAI` (Pokémon AI Protocol) is a canonical, strongly typed, viewer-isolated event and action protocol for Pokémon battles. It is inspired by **MJAI** (Mahjong AI), **Pokémon Showdown's battle protocol**, **OpenSpiel**, and **StarCraft II / AlphaStar entity interfaces**.

## 1. Design Goals

1. **Single Canonical Bus**: The Rust simulator (`pokax_core`), local Pokémon Showdown private servers (`ps_adapter`), offline replay datasets (`.pkai.jsonl` / `.pkai.jsonl.zst`), and RL/search agents all communicate exclusively in `PkAI`.
2. **Zero Hidden-Information Leakage by Schema**: Every `PkAI` stream is scoped to an explicit `viewer` (`"p1" | "p2" | "spectator" | "omniscient"`). Under Closed Team Sheets (CTS), a player's stream never contains opponent unrevealed items, abilities, moves, or Stat Points (SP).
3. **No Ambiguous Implicit Passes (Fixing MJAI's Decode Gap)**: Unlike MJAI where declined calls leave no event trace, `PkAI` emits explicit `request` events at every decision point with exact phase, `needs_action`, and legal action sets.
4. **Stable Entity Identity (`mon_id`)**: Every Pokémon on a 6-mon roster keeps a fixed `mon_id ∈ {0, 1, 2, 3, 4, 5}` from Team Preview through battle end. Unlike Pokémon Showdown's party array (which swaps slots on every switch), `mon_id` never shifts—enabling permutation-equivariant neural networks and pointer-aligned switch actions.
5. **Format-Agnostic Schema (`singles_63` now, `doubles_64` next)**: Actions carry `slot` (`0` in singles; `0 | 1` in doubles) and optional `target` (`"none" | "opp_0" | "opp_1" | "ally_0" | "ally_1"`).

---

## 2. Wire & Archive Format

- **Streaming / RPC**: Newline-delimited UTF-8 JSON (`NDJSON` / `.pkai.jsonl`), one event or action object per line.
- **Offline Replay Archives**: Zstandard-compressed `.pkai.jsonl.zst` (mirroring Mahjax `.mjai.json.zst`), optionally storing paired `p1`, `p2`, and `omniscient` records for supervised BeliefNet / Behavioral Cloning training.
- Every event object carries `"type": "<event_name>"` and optional `"seq": <int>` (monotonic per battle).

---

## 3. Core Identifiers

- `side`: `0` (Player 1 / `p1`) or `1` (Player 2 / `p2`).
- `mon_id`: `0..5` (fixed roster index from Team Preview).
- `slot`: active battlefield position (`0` in Singles; `0 | 1` in Doubles).
- `move_slot`: `0..3` (index within a Pokémon's 4 moveset slots).
- `target`: `"none"` (singles / self / spread / field) or `"opp_0" | "opp_1" | "ally_0" | "ally_1"` (doubles).
- `viewer`: `"p1" | "p2" | "spectator" | "omniscient"`.

---

## 4. Event Schema (Engine / Server → Agent / Logger)

### 4.1 Lifecycle & Team Preview

#### `start_battle`
Emitted once at battle start.
```json
{
  "type": "start_battle",
  "pkai_version": "1.0",
  "format_id": "gen9championsbssregmd",
  "game_type": "singles",
  "active_slots": 1,
  "team_size": 6,
  "bring_size": 3,
  "open_team_sheets": false,
  "viewer": "p1",
  "seed": null
}
```
> `seed` is populated ONLY when `viewer == "omniscient"`.

#### `team_preview`
Emitted right after `start_battle`.
- `own_team`: full known sets for `viewer` (`p1` or `p2`), length `team_size`.
- `opp_team`: under CTS, ONLY `mon_id`, `species`, `forme`, `level`, `gender` (`item`/`ability`/`moves`/`stats` are `null`). Under OTS (or `omniscient`), full visible fields are populated.
```json
{
  "type": "team_preview",
  "own_side": 0,
  "own_team": [
    {
      "mon_id": 0,
      "species": "fluttermane",
      "level": 50,
      "gender": "N",
      "ability": "protosynthesis",
      "item": "choicespecs",
      "nature": "timid",
      "sp": [4, 0, 0, 32, 0, 30],
      "stats": [131, 54, 75, 187, 155, 203],
      "moves": ["moonblast", "shadowball", "mysticalfire", "protect"]
    }
  ],
  "opp_team": [
    {
      "mon_id": 0,
      "species": "heatran",
      "level": 50,
      "gender": "M",
      "ability": null,
      "item": null,
      "moves": null,
      "stats": null
    }
  ]
}
```

### 4.2 Decision Request (Explicit Action Gate)

#### `request`
Emitted whenever the engine or PS server awaits input from `actor` (or at phase boundaries).
```json
{
  "type": "request",
  "turn": 1,
  "phase": "turn",
  "actor": 0,
  "needs_action": true,
  "can_mega": true,
  "trapped": false,
  "active_mon_ids": [2],
  "brought_mon_ids": [2, 0, 5],
  "legal_actions": [
    {"type": "move", "slot": 0, "move_slot": 0, "mega": false, "target": "none"},
    {"type": "move", "slot": 0, "move_slot": 0, "mega": true, "target": "none"},
    {"type": "switch", "slot": 0, "to_mon": 0}
  ]
}
```
Phases:
- `"team_preview"`: choose `bring_size` Pokémon in order (`[lead, back1, back2]` for 63 Singles).
- `"turn"`: normal simultaneous turn action (`move`, `move+mega`, `switch`, or `struggle`).
- `"force_switch"`: replacement after faint or pivot (`U-turn`, `Volt Switch`, `Flip Turn`, `Parting Shot`, `Eject Button`, etc.).
- `"terminal"`: battle finished (`needs_action: false`).

### 4.3 Turn & Public Battle Events

| Event `type` | Required Fields | Viewer Filtering Rule |
|---|---|---|
| `turn` | `turn: int` | Public |
| `switch` | `side`, `slot`, `mon_id`, `species`, `hp_num`, `hp_den`, `status`, `reason` (`"lead" \| "switch" \| "drag" \| "pivot"`) | Opponent HP quantized to `0..100 / 100` (PS percent), exact HP for own side & `omniscient` |
| `mega` | `side`, `slot`, `mon_id`, `new_species`, `item` | Public (also reveals Mega Stone) |
| `move` | `side`, `slot`, `mon_id`, `move`, `target_side`, `target_slot`, `miss`, `failed` | Public (reveals move in opponent's known moveset) |
| `damage` | `side`, `slot`, `mon_id`, `hp_num`, `hp_den`, `source` (`"move" \| "burn" \| "poison" \| "sandstorm" \| "stealthrock" \| "recoil" \| "lifeorb" \| ...`), `crit`, `effectiveness` | Own exact HP; opp `0..100/100` |
| `heal` | `side`, `slot`, `mon_id`, `hp_num`, `hp_den`, `source` | Own exact HP; opp `0..100/100` |
| `status` | `side`, `slot`, `mon_id`, `status` (`"brn" \| "par" \| "psn" \| "tox" \| "slp" \| "frz"`), `source` | Public |
| `cure_status` | `side`, `slot`, `mon_id`, `status`, `source` | Public |
| `cant` | `side`, `slot`, `mon_id`, `reason` (`"par" \| "slp" \| "frz" \| "flinch" \| "recharge" \| ...`) | Public |
| `boost` | `side`, `slot`, `mon_id`, `stat` (`"atk" \| "def" \| "spa" \| "spd" \| "spe" \| "acc" \| "eva"`), `delta` (`-6..+6`) | Public |
| `weather` | `weather` (`"none" \| "sun" \| "rain" \| "sand" \| "snow"`), `source` | Public |
| `terrain` | `terrain` (`"none" \| "electric" \| "grassy" \| "misty" \| "psychic"`), `source` | Public |
| `field_effect` | `effect` (`"trickroom" \| "gravity" \| ...`), `active: bool` | Public |
| `side_condition` | `side`, `condition` (`"stealthrock" \| "spikes" \| "toxicspikes" \| "stickyweb" \| "reflect" \| "lightscreen" \| "auroraveil" \| "tailwind"`), `layers: int` | Public |
| `volatile` | `side`, `slot`, `mon_id`, `volatile`, `active: bool` | Public |
| `reveal_ability` | `side`, `slot`, `mon_id`, `ability` | Public |
| `reveal_item` | `side`, `slot`, `mon_id`, `item`, `consumed: bool` | Public |
| `faint` | `side`, `slot`, `mon_id` | Public |
| `end_battle` | `winner: 0 \| 1 \| null`, `turns: int`, `reason` (`"ko" \| "forfeit" \| "tie" \| "turn_limit"`) | Public |

---

## 5. Action Schema (Agent → Engine / PS Server)

### 5.1 Canonical Typed `PkAIAction`

- **Team Selection**:
  ```json
  {"type": "team_select", "order": [2, 0, 5]}
  ```
  `order` is a list of `bring_size` distinct `mon_id`s (`0..5`), with `order[0]` as lead (and `order[0..2]` as leads in Doubles).
- **Use Move**:
  ```json
  {"type": "move", "slot": 0, "move_slot": 1, "mega": false, "target": "none"}
  ```
- **Switch**:
  ```json
  {"type": "switch", "slot": 0, "to_mon": 4}
  ```
- **Struggle**:
  ```json
  {"type": "struggle", "slot": 0}
  ```
- **No-op** (valid ONLY when `needs_action == false` in simultaneous batched steps):
  ```json
  {"type": "noop"}
  ```
- **Doubles Joint Action (Forward-Compatible Extension)**:
  ```json
  {"type": "joint", "slot_actions": [action_slot_0, action_slot_1]}
  ```

### 5.2 Quantized Action Spaces for `singles_63`

To keep neural networks clean, decoupled, and permutation-aligned, `singles_63` separates **Preview Actions** and **Battle Actions**:

#### A. Team Preview Space (`PREVIEW_ACTION_DIM = 120`, Canonical Subset `60`)
- Full ordered 3-permutations `P(6, 3) = 120`: lexicographically ordered `(lead, back1, back2)` with `0 <= lead, back1, back2 < 6` distinct.
  - Preserves exact party ordering needed by `Illusion` (Zoroark disguises as last party member) and Showdown `team xyz`.
- Canonical unordered-back subset (`60` picks): restricts to `back1 < back2` when Illusion order is irrelevant; trivially exposed via `CANONICAL_60_MASK`.

#### B. Battle Action Space (`BATTLE_ACTION_DIM = 16`)
| Index | Action | Semantics |
|---|---|---|
| `0..3` | `MOVE_0 .. MOVE_3` | Active mon uses `move_slot = idx` |
| `4..7` | `MEGA_MOVE_0 .. MEGA_MOVE_3` | Active mon Mega Evolves + uses `move_slot = idx - 4` |
| `8..13` | `SWITCH_0 .. SWITCH_5` | Switch to stable `mon_id = idx - 8` (pointer-aligned to `pokemon_entities[me, 0..5]`) |
| `14` | `STRUGGLE` | Forced Struggle when no move is usable |
| `15` | `NOOP` | Legal **iff** `needs_action == false` |

---

## 6. Showdown Bidirectional Mapping (`ps_adapter`)

| `PkAIAction` | Showdown Choice Text | Translation Note |
|---|---|---|
| `{"type": "team_select", "order": [2, 0, 5]}` | `team 316` | 0-based `mon_id` → 1-based Showdown team slot |
| `{"type": "move", "slot": 0, "move_slot": 1, "mega": false}` | `move 2` | 1-based move slot (`+1`/`+2`/`-1`/`-2` appended in doubles) |
| `{"type": "move", "slot": 0, "move_slot": 1, "mega": true}` | `move 2 mega` | |
| `{"type": "switch", "slot": 0, "to_mon": 4}` | `switch <cur_ps_slot>` | Looked up dynamically from `mon_id → current PS party index` (handles Showdown's swap-on-switch transparently!) |
| `{"type": "struggle", "slot": 0}` | `move 1` (or `default`) | When Showdown request marks only Struggle available |

This guarantees that an agent trained purely on `pokax` via `PkAI` can connect directly to a local Pokémon Showdown private server with **zero observation or action skew**.

---

## 7. Implementation Architecture (Single Source of Truth in Rust)

Modeled after **Equim-chan/Mortal (`libriichi/src/mjai`)**, 100% of the `PkAI` protocol implementation lives in Rust (`rust/src/pkai/`) and is exposed to Python via the PyO3 submodule `pokax._core.pkai`:

- `rust/src/pkai/event.rs`: `PkAIEvent`, `PkAIAction`, `EventExt`/`Metadata`, `ActionCandidate` bitmask, serde deserialization-time bound checks (`side ∈ 0..=1`, `mon_id ∈ 0..=5`, `move_slot ∈ 0..=3`, `delta ∈ -6..=6`), and `validate_viewer_isolation`.
- `rust/src/pkai/codec.rs`: Canonical 120/60 preview & 16 battle action codecs and Showdown choice formatter.
- `rust/src/pkai/ps_adapter.rs`: Native Rust `ShowdownAdapter` translating Showdown protocol + `|request|` JSON directly into Rust `PkAIEvent`s and feeding `Tracker` with zero Python JSON round-trips.
- `rust/src/pkai/io.rs`: Native Rust `.pkai.jsonl`, `.pkai.jsonl.zst` (`zstd`), and `.pkai.jsonl.gz` (`flate2`) streaming I/O plus Rayon-parallel `ReplayLoader` (GIL released).
- `pokax/pkai/`: Thin Python façade re-exporting `pokax._core.pkai` with zero duplicated parsing or serialization logic.

