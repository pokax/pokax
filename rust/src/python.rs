//! PyO3 bindings (`pokax._core` + Mortal-style `pokax._core.pkai` submodule).
//!
//! All protocol parsing, bound-checked serde validation, Showdown protocol translation,
//! `.pkai.jsonl`/`.zst`/`.gz` I/O, and Rayon parallel replay loading live purely in Rust.

use std::path::Path;
use std::sync::Arc;

use pyo3::buffer::{ElementType, PyUntypedBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict, PyList};

use crate::batch::{BatchObsSlicesMut, VecEngine};
use crate::dex::{
    Dex, ABILITY_STATIC_DIM, ITEM_STATIC_DIM, MOVE_STATIC_DIM, NUM_TYPES, SPECIES_STATIC_DIM,
};
use crate::encode::{
    build_upper_layer_snapshot_json, encode_privileged, encode_tracker_masked, obs_mask,
    EncodedObs, EVENT_FEATS_FLAT, EVENT_IDS_FLAT, GLOBAL_DIM, MON_ENTITIES_FLAT, MON_FEAT_DIM,
    MON_IDS_FLAT, MON_ID_DIM, MOVE_ENTITIES_FLAT, MOVE_FEAT_DIM, MOVE_IDS_FLAT, MOVE_PHYSICS_FLAT,
    OBS_SCHEMA_VERSION,
};
use crate::engine::BattleEngine;
use crate::physics::MOVE_PHYSICS_DIM;
use crate::pkai::{
    codec::singles_63, decode_singles_preview_action, is_canonical_preview_60,
    load_replay_files_parallel, order_to_preview_index, pkai_to_showdown_choice,
    preview_index_to_order, read_events_file, validate_viewer_isolation, write_events_file,
    ActionCandidate, FormatShape, GimmickRule, MonId, Phase, PkAIAction, PkAIEvent,
    ShowdownAdapter, Side, Viewer, BATTLE_ACTION_DIM, PKAI_VERSION, PREVIEW_ACTION_DIM,
};
use crate::rng::Rng;
use crate::ruleset::{RulesetConfig, RulesetSpec};
use crate::tracker::{
    PpKnowledge, PpTrackingPolicy, Tracker, EVENT_FEAT_DIM, EVENT_HISTORY_LEN, EVENT_ID_DIM,
    EVENT_TYPE_VOCAB,
};

fn f32_to_bytearray<'py>(py: Python<'py>, data: &[f32]) -> PyResult<Bound<'py, PyByteArray>> {
    let nbytes = std::mem::size_of_val(data);
    PyByteArray::new_with(py, nbytes, |dst| {
        // SAFETY: `f32` has no padding bytes and `nbytes == dst.len()`; copying directly preserves
        // native-endian representation identically to `f32::to_ne_bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), dst.as_mut_ptr(), nbytes);
        }
        Ok(())
    })
}

fn i32_to_bytearray<'py>(py: Python<'py>, data: &[i32]) -> PyResult<Bound<'py, PyByteArray>> {
    let nbytes = std::mem::size_of_val(data);
    PyByteArray::new_with(py, nbytes, |dst| {
        // SAFETY: `i32` has no padding bytes and `nbytes == dst.len()`; copying directly preserves
        // native-endian representation identically to `i32::to_ne_bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), dst.as_mut_ptr(), nbytes);
        }
        Ok(())
    })
}

fn u8_to_bytearray<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyByteArray>> {
    PyByteArray::new_with(py, data.len(), |dst| {
        dst.copy_from_slice(data);
        Ok(())
    })
}

fn encoded_obs_to_pydict<'py>(py: Python<'py>, obs: &EncodedObs) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("global", f32_to_bytearray(py, &obs.global)?)?;

    let mut mon_ent = Vec::with_capacity(2 * 6 * MON_FEAT_DIM);
    let mut mon_ids = Vec::with_capacity(2 * 6 * MON_ID_DIM);
    let mut mov_ent = Vec::with_capacity(2 * 6 * 4 * MOVE_FEAT_DIM);
    let mut mov_ids = Vec::with_capacity(2 * 6 * 4);
    for s in 0..2 {
        for m in 0..6 {
            mon_ent.extend_from_slice(&obs.pokemon_entities[s][m]);
            mon_ids.extend_from_slice(&obs.pokemon_ids[s][m]);
            for mv in &obs.move_entities[s][m] {
                mov_ent.extend_from_slice(mv);
            }
            mov_ids.extend_from_slice(&obs.move_ids[s][m]);
        }
    }
    let mut phys = Vec::with_capacity(4 * MOVE_PHYSICS_DIM);
    for p in &obs.move_physics {
        phys.extend_from_slice(p);
    }
    let mut ev_ids = Vec::with_capacity(EVENT_HISTORY_LEN * EVENT_ID_DIM);
    for ids in &obs.event_ids {
        ev_ids.extend_from_slice(ids);
    }
    let mut ev_feats = Vec::with_capacity(EVENT_HISTORY_LEN * EVENT_FEAT_DIM);
    for ft in &obs.event_feats {
        ev_feats.extend_from_slice(ft);
    }
    let pmask: Vec<u8> = obs.preview_mask.iter().map(|&b| u8::from(b)).collect();
    let bmask: Vec<u8> = obs.battle_mask.iter().map(|&b| u8::from(b)).collect();

    d.set_item("pokemon_entities", f32_to_bytearray(py, &mon_ent)?)?;
    d.set_item("pokemon_ids", i32_to_bytearray(py, &mon_ids)?)?;
    d.set_item("move_entities", f32_to_bytearray(py, &mov_ent)?)?;
    d.set_item("move_ids", i32_to_bytearray(py, &mov_ids)?)?;
    d.set_item("move_physics", f32_to_bytearray(py, &phys)?)?;
    d.set_item("event_ids", i32_to_bytearray(py, &ev_ids)?)?;
    d.set_item("event_feats", f32_to_bytearray(py, &ev_feats)?)?;
    d.set_item("preview_mask", u8_to_bytearray(py, &pmask)?)?;
    d.set_item("battle_mask", u8_to_bytearray(py, &bmask)?)?;
    d.set_item("phase", obs.phase)?;
    d.set_item("needs_action", obs.needs_action)?;
    Ok(d)
}

// ---------------------------------------------------------------------------
// Core Simulator Classes
// ---------------------------------------------------------------------------

#[pyclass(name = "Dex", module = "pokax._core")]
#[derive(Clone)]
pub struct PyDex {
    pub inner: Arc<Dex>,
}

#[pymethods]
impl PyDex {
    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let dex = Dex::from_json(json_str).map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: Arc::new(dex),
        })
    }

    #[staticmethod]
    fn from_file(path: &str) -> PyResult<Self> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| PyValueError::new_err(format!("failed to read {path}: {e}")))?;
        Self::from_json(&content)
    }

    #[getter]
    fn format_id(&self) -> &str {
        &self.inner.format_id
    }

    #[getter]
    fn showdown_commit(&self) -> &str {
        &self.inner.showdown_commit
    }

    #[getter]
    fn num_species(&self) -> usize {
        self.inner.species.len()
    }

    #[getter]
    fn num_moves(&self) -> usize {
        self.inner.moves.len()
    }

    #[getter]
    fn num_items(&self) -> usize {
        self.inner.items.len()
    }

    #[getter]
    fn num_abilities(&self) -> usize {
        self.inner.abilities.len()
    }

    fn support_report_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner.support_report())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Export static attribute feature tables aligned 1:1 with `pokemon_ids` and `move_ids`
    /// (`0 = unknown/pad`, `1..=N = Dex entities`) for zero-shot generalizing JAX models.
    fn static_feature_tables_raw<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = self.inner.static_feature_tables();
        let d = PyDict::new(py);
        d.set_item("num_species", t.num_species)?;
        d.set_item("num_moves", t.num_moves)?;
        d.set_item("num_items", t.num_items)?;
        d.set_item("num_abilities", t.num_abilities)?;
        d.set_item("species_dim", SPECIES_STATIC_DIM)?;
        d.set_item("move_dim", MOVE_STATIC_DIM)?;
        d.set_item("item_dim", ITEM_STATIC_DIM)?;
        d.set_item("ability_dim", ABILITY_STATIC_DIM)?;
        d.set_item("num_types", NUM_TYPES)?;
        d.set_item(
            "species_features",
            f32_to_bytearray(py, &t.species_features)?,
        )?;
        d.set_item("move_features", f32_to_bytearray(py, &t.move_features)?)?;
        d.set_item("item_features", f32_to_bytearray(py, &t.item_features)?)?;
        d.set_item(
            "ability_features",
            f32_to_bytearray(py, &t.ability_features)?,
        )?;
        d.set_item("type_chart", f32_to_bytearray(py, &t.type_chart)?)?;
        Ok(d)
    }
}

#[pyclass(name = "ActionCandidate", module = "pokax._core.pkai", frozen)]
#[derive(Clone)]
pub struct PyActionCandidate {
    inner: ActionCandidate,
}

#[pymethods]
impl PyActionCandidate {
    #[getter]
    fn phase(&self) -> i32 {
        self.inner.phase as i32
    }

    #[getter]
    fn turn(&self) -> u16 {
        self.inner.turn
    }

    #[getter]
    fn active_slots(&self) -> u8 {
        self.inner.shape.active_slots
    }

    #[getter]
    fn bring_size(&self) -> u8 {
        self.inner.shape.bring_size
    }

    #[getter]
    fn needs_action(&self) -> bool {
        self.inner.needs_action
    }

    #[getter]
    fn can_act(&self) -> bool {
        self.inner.can_act()
    }

    #[getter]
    fn can_mega(&self) -> bool {
        self.inner.can_mega()
    }

    #[getter]
    fn can_tera(&self) -> bool {
        self.inner.can_tera()
    }

    #[getter]
    fn trapped(&self) -> bool {
        self.inner.any_trapped()
    }

    #[getter]
    fn legal_switch_mask(&self) -> u8 {
        self.inner.legal_switch_mask
    }

    #[getter]
    fn can_move(&self) -> bool {
        self.inner.can_move()
    }

    #[getter]
    fn can_switch(&self) -> bool {
        self.inner.can_switch()
    }

    #[getter]
    fn battle_mask_bits(&self) -> u16 {
        self.inner.singles_63_battle_mask_bits()
    }

    #[getter]
    fn preview_mask_bits(&self) -> u128 {
        self.inner.singles_63_preview_mask_bits()
    }

    fn slot_requests_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.slot_requests)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn is_legal_preview(&self, idx: usize) -> bool {
        self.inner.is_legal_singles_63_preview(idx)
    }

    fn is_legal_battle(&self, idx: usize) -> bool {
        self.inner.is_legal_singles_63_battle(idx)
    }

    fn validate_action_json(&self, action_json: &str) -> PyResult<()> {
        let act: PkAIAction =
            serde_json::from_str(action_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner
            .validate_action(&act)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn __repr__(&self) -> String {
        format!(
            "ActionCandidate(phase={:?}, turn={}, can_act={}, can_mega={}, battle_mask=0x{:04x})",
            self.inner.phase,
            self.inner.turn,
            self.inner.can_act(),
            self.inner.can_mega(),
            self.inner.singles_63_battle_mask_bits()
        )
    }
}

#[pyclass(name = "BattleEngine", module = "pokax._core")]
pub struct PyBattleEngine {
    inner: BattleEngine,
}

#[pymethods]
impl PyBattleEngine {
    #[new]
    #[pyo3(signature = (dex, config_json, p1_team, p2_team, seed=None, sodium_seed=None, record_log=false, *, official=false, match_ms=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        dex: &PyDex,
        config_json: &str,
        p1_team: &str,
        p2_team: &str,
        seed: Option<u64>,
        sodium_seed: Option<&str>,
        record_log: bool,
        official: bool,
        match_ms: Option<u64>,
    ) -> PyResult<Self> {
        let config: RulesetConfig = serde_json::from_str(config_json)
            .map_err(|e| PyValueError::new_err(format!("invalid RulesetConfig JSON: {e}")))?;
        let rng = if let Some(ss) = sodium_seed {
            Rng::from_showdown_seed(ss).map_err(PyValueError::new_err)?
        } else {
            Rng::from_u64(seed.unwrap_or(0))
        };
        let teams = [p1_team, p2_team];
        let inner = if official {
            BattleEngine::new_official(
                Arc::clone(&dex.inner),
                config,
                teams,
                rng,
                record_log,
                match_ms,
            )
        } else {
            if match_ms.is_some() {
                return Err(PyValueError::new_err("match_ms requires official=True"));
            }
            BattleEngine::new_from_teams(Arc::clone(&dex.inner), config, teams, rng, record_log)
        }
        .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn phase(&self) -> i32 {
        self.inner.state.phase as i32
    }

    #[getter]
    fn turn(&self) -> u16 {
        self.inner.state.field.turn
    }

    #[getter]
    fn terminated(&self) -> bool {
        self.inner.state.phase == Phase::Terminal
    }

    #[getter]
    fn winner(&self) -> Option<u8> {
        self.inner.state.winner
    }

    #[getter]
    fn showdown_seed(&self) -> Option<String> {
        self.inner.rng.showdown_seed()
    }

    /// Diagnostics for device replay only. Never part of a player observation.
    #[getter]
    fn _xoshiro_state(&self) -> Option<[u64; 4]> {
        self.inner.rng.xoshiro_state()
    }

    fn needs_action(&self, side: usize) -> bool {
        self.inner.needs_action(side)
    }

    #[getter]
    fn end_reason(&self) -> Option<&str> {
        self.inner.state.end_reason
    }

    fn clock_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.match_clock())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
    fn advance_time(&mut self, elapsed_ms: u64) -> PyResult<()> {
        self.inner
            .advance_time(elapsed_ms)
            .map_err(PyValueError::new_err)
    }
    fn set_connected(&mut self, side: usize, connected: bool) -> PyResult<()> {
        self.inner
            .set_connected(side, connected)
            .map_err(PyValueError::new_err)
    }
    fn submit_choice(&mut self, side: usize, action: usize) -> PyResult<()> {
        self.inner
            .submit_choice(side, action)
            .map_err(PyValueError::new_err)
    }
    fn cancel_choice(&mut self, side: usize) -> PyResult<()> {
        self.inner
            .cancel_choice(side)
            .map_err(PyValueError::new_err)
    }
    fn forfeit(&mut self, side: usize) -> PyResult<()> {
        self.inner.forfeit(side).map_err(PyValueError::new_err)
    }

    fn action_candidate(&self, side: usize) -> PyResult<PyActionCandidate> {
        if side >= 2 {
            return Err(PyValueError::new_err("side must be 0 or 1"));
        }
        Ok(PyActionCandidate {
            inner: self.inner.trackers[side].action_candidate(),
        })
    }

    fn party_order(&self, side: usize) -> Vec<u8> {
        self.inner.state.sides[side].party_order.clone()
    }

    fn step_indices(&mut self, a0: usize, a1: usize) -> PyResult<()> {
        self.inner
            .step_indices([a0, a1])
            .map_err(PyValueError::new_err)
    }

    fn step_pkai_json(&mut self, a0_json: &str, a1_json: &str) -> PyResult<()> {
        let a0: PkAIAction =
            serde_json::from_str(a0_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let a1: PkAIAction =
            serde_json::from_str(a1_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner
            .step_actions([a0, a1])
            .map_err(PyValueError::new_err)
    }

    fn action_to_showdown(&self, side: usize, action_json: &str) -> PyResult<String> {
        let act: PkAIAction =
            serde_json::from_str(action_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner
            .action_to_showdown(side, &act)
            .map_err(PyValueError::new_err)
    }

    fn drain_pkai_json(&mut self, viewer_idx: usize) -> PyResult<Vec<String>> {
        if viewer_idx >= 4 {
            return Err(PyValueError::new_err("viewer_idx must be 0..=3"));
        }
        let events = self.inner.drain_events(viewer_idx);
        events
            .iter()
            .map(|e| serde_json::to_string(e).map_err(|err| PyValueError::new_err(err.to_string())))
            .collect()
    }

    fn full_pkai_log_json(&self) -> PyResult<Vec<String>> {
        self.inner
            .full_log
            .iter()
            .map(|e| serde_json::to_string(e).map_err(|err| PyValueError::new_err(err.to_string())))
            .collect()
    }

    /// Save the recorded omniscient PkAI log directly to `.pkai.jsonl` / `.zst` / `.gz` in Rust
    /// (zero Python JSON round-trips!).
    fn save_pkai_log(&self, path: &str) -> PyResult<usize> {
        write_events_file(Path::new(path), &self.inner.full_log)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (side, mask = obs_mask::ALL))]
    fn observe_raw<'py>(
        &self,
        py: Python<'py>,
        side: usize,
        mask: u32,
    ) -> PyResult<Bound<'py, PyDict>> {
        if side >= 2 {
            return Err(PyValueError::new_err("side must be 0 or 1"));
        }
        let obs = encode_tracker_masked(&self.inner.trackers[side], &self.inner.dex, mask);
        encoded_obs_to_pydict(py, &obs)
    }

    #[pyo3(signature = (side, mask = obs_mask::ALL))]
    fn upper_layer_snapshot_json(&self, side: usize, mask: u32) -> PyResult<String> {
        if side >= 2 {
            return Err(PyValueError::new_err("side must be 0 or 1"));
        }
        Ok(build_upper_layer_snapshot_json(
            &self.inner.trackers[side],
            &self.inner.dex,
            mask,
        ))
    }

    fn observe_privileged_raw<'py>(
        &self,
        py: Python<'py>,
        side: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        if side >= 2 {
            return Err(PyValueError::new_err("side must be 0 or 1"));
        }
        let obs = encode_privileged(&self.inner, side);
        encoded_obs_to_pydict(py, &obs)
    }

    /// Export the static part of a checked device matchup in stable member order.
    /// Only for the restricted simulator. Never expose this to a player or tracker.
    fn _device_tables<'py>(&self, py: Python<'py>, stages: bool) -> PyResult<Bound<'py, PyDict>> {
        use crate::dex::{MoveCategory, TypeId};
        use crate::dispatch::AbilityRule;
        use crate::engine::apply_boost;
        use crate::engine::damage::{base_damage, CRIT_DENOM};

        let engine = &self.inner;
        if engine.state.phase != Phase::TeamPreview {
            return Err(PyValueError::new_err("device tables require team preview"));
        }
        let mut hp = Vec::new();
        let mut speed = Vec::new();
        let mut moves = Vec::new();
        let mut effectiveness = Vec::new();
        let mut damage = Vec::new();
        let limit = if stages { 6 } else { 0 };
        for (s, side) in engine.state.sides.iter().enumerate() {
            for mon in &side.pokemon {
                hp.push(mon.max_hp);
                speed.push(mon.stats[5]);
                // Four PP-bearing slots and an implicit fifth attack for Struggle.
                // Missing moves use a zero-PP placeholder and are never selectable.
                for index in 0..=4 {
                    let slot = mon.moves_slice().get(index);
                    let move_idx = slot.map_or(engine.dex.struggle_move_idx, |m| m.index());
                    let mv = &engine.dex.moves[move_idx];
                    let crit = CRIT_DENOM[usize::from(mv.crit_ratio.min(4))];
                    moves.push([
                        slot.map_or(0, |m| i32::from(m.max_pp)),
                        mv.priority as i32,
                        mv.accuracy as i32,
                        crit as i32,
                        mon.has_type(mv.move_type) as i32,
                        mv.self_switch as i32,
                        mv.contact as i32,
                        mv.category as i32,
                    ]);
                    let (atk, def) = if mv.category == MoveCategory::Physical {
                        (1, 2)
                    } else {
                        (3, 4)
                    };
                    for foe in &engine.state.sides[1 - s].pokemon {
                        let exponent = engine.dex.type_effectiveness(
                            mv.move_type,
                            foe.types,
                            foe.has_second_type,
                        );
                        let immune = mv.move_type == TypeId::Ground
                            && engine.eff_ability_rule(foe) == AbilityRule::Levitate;
                        effectiveness.push(if immune {
                            0
                        } else {
                            exponent.map_or(0, |e| 1 << (e + 2))
                        });
                        for stage in -limit..=limit {
                            let attack = apply_boost(mon.stats[atk] as u32, stage).max(1);
                            damage.push(base_damage(
                                mon.level,
                                mv.base_power as u32,
                                attack,
                                u32::from(foe.stats[def]).max(1),
                            ));
                        }
                    }
                }
            }
        }
        let out = PyDict::new(py);
        out.set_item("hp", hp)?;
        out.set_item("speed", speed)?;
        out.set_item("moves", moves)?;
        out.set_item("effectiveness", effectiveness)?;
        out.set_item("damage", damage)?;
        Ok(out)
    }

    /// Canonical ground-truth state projection (for Showdown differential parity tests).
    fn state_projection_json(&self) -> PyResult<String> {
        let sides: Vec<serde_json::Value> = self
            .inner
            .state
            .sides
            .iter()
            .enumerate()
            .map(|(s, side)| {
                let mons: Vec<serde_json::Value> = side
                    .pokemon
                    .iter()
                    .map(|p| {
                        serde_json::json!({
                            "mon_id": p.mon_id,
                            "species": self.inner.dex.species[p.species_idx].id,
                            "hp": p.hp,
                            "maxhp": p.max_hp,
                            "fainted": p.fainted,
                            "brought": p.brought,
                            "isActive": p.is_active,
                            "status": if p.fainted { "" } else { p.status.as_str() },
                            "statusTurns": p.status_turns,
                            "item": p.item_id(&self.inner.dex),
                            "ability": p.ability_id(&self.inner.dex),
                            "boosts": {
                                "atk": p.boosts[0], "def": p.boosts[1], "spa": p.boosts[2],
                                "spd": p.boosts[3], "spe": p.boosts[4], "accuracy": p.boosts[5], "evasion": p.boosts[6],
                            },
                            "moves": p.moves_slice().iter().map(|m| serde_json::json!({
                                "id": self.inner.dex.moves[m.index()].id,
                                "pp": m.pp,
                                "maxpp": m.max_pp,
                            })).collect::<Vec<_>>(),
                        })
                    })
                    .collect();
                serde_json::json!({
                    "id": if s == 0 { "p1" } else { "p2" },
                    "pokemonLeft": side.alive_brought_count(),
                    "partyOrder": side.party_order,
                    "pokemon": mons,
                })
            })
            .collect();
        let proj = serde_json::json!({
            "turn": self.inner.state.field.turn,
            "phase": self.inner.state.phase,
            "ended": self.inner.state.phase == Phase::Terminal,
            "winner": self.inner.state.winner,
            "seed": self.inner.rng.showdown_seed(),
            "weather": self.inner.state.field.weather.as_str(),
            "terrain": self.inner.state.field.terrain.as_str(),
            "sides": sides,
        });
        serde_json::to_string(&proj).map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pyclass(name = "Tracker", module = "pokax._core")]
pub struct PyTracker {
    dex: Arc<Dex>,
    inner: Tracker,
}

#[pymethods]
impl PyTracker {
    #[new]
    #[pyo3(signature = (dex, viewer_side, pp_policy = "ruleset_aware"))]
    fn new(dex: &PyDex, viewer_side: usize, pp_policy: &str) -> PyResult<Self> {
        if viewer_side >= 2 {
            return Err(PyValueError::new_err("viewer_side must be 0 or 1"));
        }
        let policy = match pp_policy {
            "ruleset_aware" => PpTrackingPolicy::RulesetAware,
            "protocol_only" => PpTrackingPolicy::ProtocolOnly,
            other => {
                return Err(PyValueError::new_err(format!(
                    "pp_policy must be 'ruleset_aware' or 'protocol_only', got '{other}'"
                )));
            }
        };
        Ok(Self {
            dex: Arc::clone(&dex.inner),
            inner: Tracker::with_policy(viewer_side, policy),
        })
    }

    #[getter]
    fn pp_policy(&self) -> &'static str {
        match self.inner.pp_policy {
            PpTrackingPolicy::RulesetAware => "ruleset_aware",
            PpTrackingPolicy::ProtocolOnly => "protocol_only",
        }
    }

    /// Inspect the canonical `Mon -> MoveSlot -> PpKnowledge` projection maintained by `Tracker`.
    fn move_pp_states<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for (rel_side, side) in self.inner.sides.iter().enumerate() {
            for mon in side.mons.iter().take(side.team_len.min(6)) {
                for (slot, mv) in mon.moves.iter().enumerate() {
                    let Some(midx) = mv.move_idx else {
                        continue;
                    };
                    let d = PyDict::new(py);
                    d.set_item("rel_side", rel_side)?;
                    d.set_item("mon_id", mon.mon_id)?;
                    d.set_item("slot", slot)?;
                    d.set_item("move_id", self.dex.moves[midx].id.as_str())?;
                    let (kind, cur, max) = match mv.pp_state {
                        PpKnowledge::Unknown => ("unknown", None, None),
                        PpKnowledge::Exact { cur, max } => ("exact", Some(cur), Some(max)),
                        PpKnowledge::UpperBound { max_remaining, max } => {
                            ("upper_bound", Some(max_remaining), Some(max))
                        }
                    };
                    d.set_item("kind", kind)?;
                    d.set_item("cur", cur)?;
                    d.set_item("max", max)?;
                    out.append(d)?;
                }
            }
        }
        Ok(out)
    }

    /// Mortal-style single-line update: parses JSON with strict bound checks in Rust
    /// and returns an `ActionCandidate` bitmask!
    fn update(&mut self, event_json: &str) -> PyResult<PyActionCandidate> {
        let ev: PkAIEvent =
            serde_json::from_str(event_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyActionCandidate {
            inner: self.inner.update(&ev, &self.dex),
        })
    }

    /// Load & replay an entire `.pkai.jsonl` / `.zst` / `.gz` file directly inside Rust!
    fn feed_pkai_file(&mut self, path: &str) -> PyResult<PyActionCandidate> {
        let events =
            read_events_file(Path::new(path)).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut cand = self.inner.action_candidate();
        for ev in &events {
            cand = self.inner.update(ev, &self.dex);
        }
        Ok(PyActionCandidate { inner: cand })
    }

    fn action_candidate(&self) -> PyActionCandidate {
        PyActionCandidate {
            inner: self.inner.action_candidate(),
        }
    }

    fn validate_reaction(&self, action_json: &str) -> PyResult<()> {
        let act: PkAIAction =
            serde_json::from_str(action_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner
            .validate_reaction(&act)
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (mask = obs_mask::ALL))]
    fn observe_raw<'py>(&self, py: Python<'py>, mask: u32) -> PyResult<Bound<'py, PyDict>> {
        let obs = encode_tracker_masked(&self.inner, &self.dex, mask);
        encoded_obs_to_pydict(py, &obs)
    }

    #[pyo3(signature = (mask = obs_mask::ALL))]
    fn upper_layer_snapshot_json(&self, mask: u32) -> String {
        build_upper_layer_snapshot_json(&self.inner, &self.dex, mask)
    }
}

#[derive(Clone, Copy)]
enum ExpectedDtype {
    F32,
    I32,
    I64,
    U8OrBool,
}

#[inline]
fn is_native_endian_prefix(byte: u8) -> bool {
    #[cfg(target_endian = "little")]
    {
        byte == b'@' || byte == b'=' || byte == b'<'
    }
    #[cfg(target_endian = "big")]
    {
        byte == b'@' || byte == b'=' || byte == b'>' || byte == b'!'
    }
}

fn validate_buffer_dtype(
    buf: &PyUntypedBuffer,
    name: &str,
    expected: ExpectedDtype,
) -> PyResult<()> {
    let fmt = buf.format();
    let bytes = fmt.to_bytes();
    if bytes.len() > 1 && !is_native_endian_prefix(bytes[0]) {
        return Err(PyValueError::new_err(format!(
            "buffer '{name}' has non-native endian format {:?}",
            fmt
        )));
    }
    let et = ElementType::from_format(fmt);
    let (ok, expected_size, expected_align, label) = match expected {
        ExpectedDtype::F32 => (
            et == ElementType::Float { bytes: 4 },
            4,
            std::mem::align_of::<f32>(),
            "float32",
        ),
        ExpectedDtype::I32 => (
            et == ElementType::SignedInteger { bytes: 4 },
            4,
            std::mem::align_of::<i32>(),
            "int32",
        ),
        ExpectedDtype::I64 => (
            et == ElementType::SignedInteger { bytes: 8 },
            8,
            std::mem::align_of::<i64>(),
            "int64",
        ),
        ExpectedDtype::U8OrBool => (
            matches!(
                et,
                ElementType::UnsignedInteger { bytes: 1 } | ElementType::Bool
            ),
            1,
            std::mem::align_of::<u8>(),
            "bool/uint8",
        ),
    };
    if !ok || buf.item_size() != expected_size {
        return Err(PyValueError::new_err(format!(
            "buffer '{name}' expected dtype {label} (itemsize={expected_size}), got format={fmt:?} itemsize={}",
            buf.item_size()
        )));
    }
    if buf.item_count() > 0
        && (buf.buf_ptr().is_null() || buf.buf_ptr().align_offset(expected_align) != 0)
    {
        return Err(PyValueError::new_err(format!(
            "buffer '{name}' pointer is null or misaligned for {label}"
        )));
    }
    Ok(())
}

struct PinnedOutBuf {
    buf: PyUntypedBuffer,
    ptr: *mut u8,
    len: usize,
    byte_len: usize,
}

fn extract_writable_out_buf(
    out: &Bound<'_, PyDict>,
    key: &str,
    expected: ExpectedDtype,
    expected_len: usize,
) -> PyResult<PinnedOutBuf> {
    let Some(val) = out.get_item(key)? else {
        return Err(PyValueError::new_err(format!(
            "observe_batch_into: missing required output buffer '{key}'"
        )));
    };
    let buf = PyUntypedBuffer::get(&val)?;
    if buf.readonly() {
        return Err(PyValueError::new_err(format!(
            "observe_batch_into: buffer '{key}' is read-only"
        )));
    }
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "observe_batch_into: buffer '{key}' must be C-contiguous"
        )));
    }
    validate_buffer_dtype(&buf, key, expected)?;
    let got_len = buf.item_count();
    if got_len != expected_len {
        return Err(PyValueError::new_err(format!(
            "observe_batch_into: buffer '{key}' has {got_len} elements, expected {expected_len}"
        )));
    }
    let ptr = buf.buf_ptr().cast::<u8>();
    let byte_len = buf.len_bytes();
    Ok(PinnedOutBuf {
        buf,
        ptr,
        len: got_len,
        byte_len,
    })
}

#[derive(Clone, Copy)]
struct RawTypedPtr<T> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: `RawTypedPtr<T>` is only constructed from pinned, writable, aligned, non-overlapping
// `PyUntypedBuffer`s whose lifetime spans the entire `py.detach` closure.
unsafe impl<T> Send for RawTypedPtr<T> {}

impl<T> RawTypedPtr<T> {
    fn from_pinned(p: &PinnedOutBuf) -> Self {
        let ptr = if p.len == 0 {
            std::ptr::NonNull::<T>::dangling().as_ptr()
        } else {
            p.ptr.cast::<T>()
        };
        Self { ptr, len: p.len }
    }

    unsafe fn into_mut_slice<'a>(self) -> &'a mut [T] {
        // SAFETY: Caller guarantees exclusive non-overlapping ownership, alignment, and live backing buffer.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

struct RawBatchObsPtrs {
    global: RawTypedPtr<f32>,
    pokemon_entities: RawTypedPtr<f32>,
    pokemon_ids: RawTypedPtr<i32>,
    move_entities: RawTypedPtr<f32>,
    move_ids: RawTypedPtr<i32>,
    move_physics: RawTypedPtr<f32>,
    event_ids: RawTypedPtr<i32>,
    event_feats: RawTypedPtr<f32>,
    preview_mask: RawTypedPtr<u8>,
    battle_mask: RawTypedPtr<u8>,
    phase: RawTypedPtr<i32>,
    needs_action: RawTypedPtr<u8>,
    rewards: RawTypedPtr<f32>,
    terminated: RawTypedPtr<u8>,
}

fn extract_batch_obs_pinned(
    out: &Bound<'_, PyDict>,
    b: usize,
    label: &str,
) -> PyResult<[PinnedOutBuf; 14]> {
    let p_global = extract_writable_out_buf(out, "global", ExpectedDtype::F32, b * 2 * GLOBAL_DIM)?;
    let p_mon_e = extract_writable_out_buf(
        out,
        "pokemon_entities",
        ExpectedDtype::F32,
        b * 2 * MON_ENTITIES_FLAT,
    )?;
    let p_mon_i =
        extract_writable_out_buf(out, "pokemon_ids", ExpectedDtype::I32, b * 2 * MON_IDS_FLAT)?;
    let p_mov_e = extract_writable_out_buf(
        out,
        "move_entities",
        ExpectedDtype::F32,
        b * 2 * MOVE_ENTITIES_FLAT,
    )?;
    let p_mov_i =
        extract_writable_out_buf(out, "move_ids", ExpectedDtype::I32, b * 2 * MOVE_IDS_FLAT)?;
    let p_phys = extract_writable_out_buf(
        out,
        "move_physics",
        ExpectedDtype::F32,
        b * 2 * MOVE_PHYSICS_FLAT,
    )?;
    let p_ev_ids =
        extract_writable_out_buf(out, "event_ids", ExpectedDtype::I32, b * 2 * EVENT_IDS_FLAT)?;
    let p_ev_feats = extract_writable_out_buf(
        out,
        "event_feats",
        ExpectedDtype::F32,
        b * 2 * EVENT_FEATS_FLAT,
    )?;
    let p_pmask = extract_writable_out_buf(
        out,
        "preview_mask",
        ExpectedDtype::U8OrBool,
        b * 2 * PREVIEW_ACTION_DIM,
    )?;
    let p_bmask = extract_writable_out_buf(
        out,
        "battle_mask",
        ExpectedDtype::U8OrBool,
        b * 2 * BATTLE_ACTION_DIM,
    )?;
    let p_phase = extract_writable_out_buf(out, "phase", ExpectedDtype::I32, b)?;
    let p_needs = extract_writable_out_buf(out, "needs_action", ExpectedDtype::U8OrBool, b * 2)?;
    let p_rew = extract_writable_out_buf(out, "rewards", ExpectedDtype::F32, b * 2)?;
    let p_term = extract_writable_out_buf(out, "terminated", ExpectedDtype::U8OrBool, b)?;
    let _ = label;
    Ok([
        p_global, p_mon_e, p_mon_i, p_mov_e, p_mov_i, p_phys, p_ev_ids, p_ev_feats, p_pmask,
        p_bmask, p_phase, p_needs, p_rew, p_term,
    ])
}

fn check_disjoint_pinned(pinned: &[PinnedOutBuf], label: &str) -> bool {
    for i in 0..pinned.len() {
        if pinned[i].byte_len == 0 {
            continue;
        }
        let s_i = pinned[i].ptr as usize;
        let e_i = s_i.saturating_add(pinned[i].byte_len);
        for pj in &pinned[(i + 1)..] {
            if pj.byte_len == 0 {
                continue;
            }
            let s_j = pj.ptr as usize;
            let e_j = s_j.saturating_add(pj.byte_len);
            if s_i.max(s_j) < e_i.min(e_j) {
                let _ = label;
                return false;
            }
        }
    }
    true
}

fn check_disjoint_pair(a: &[PinnedOutBuf; 14], b: &[PinnedOutBuf; 14]) -> bool {
    let mut ranges: [(usize, usize); 28] = [(0, 0); 28];
    for (i, p) in a.iter().chain(b.iter()).enumerate() {
        let s = if p.byte_len == 0 { 0 } else { p.ptr as usize };
        ranges[i] = (s, s.saturating_add(p.byte_len));
    }
    for i in 0..28 {
        if ranges[i].0 == ranges[i].1 {
            continue;
        }
        for rj in &ranges[(i + 1)..] {
            if rj.0 == rj.1 {
                continue;
            }
            if ranges[i].0.max(rj.0) < ranges[i].1.min(rj.1) {
                return false;
            }
        }
    }
    true
}

impl RawBatchObsPtrs {
    fn from_pinned(pinned: &[PinnedOutBuf; 14]) -> Self {
        Self {
            global: RawTypedPtr::from_pinned(&pinned[0]),
            pokemon_entities: RawTypedPtr::from_pinned(&pinned[1]),
            pokemon_ids: RawTypedPtr::from_pinned(&pinned[2]),
            move_entities: RawTypedPtr::from_pinned(&pinned[3]),
            move_ids: RawTypedPtr::from_pinned(&pinned[4]),
            move_physics: RawTypedPtr::from_pinned(&pinned[5]),
            event_ids: RawTypedPtr::from_pinned(&pinned[6]),
            event_feats: RawTypedPtr::from_pinned(&pinned[7]),
            preview_mask: RawTypedPtr::from_pinned(&pinned[8]),
            battle_mask: RawTypedPtr::from_pinned(&pinned[9]),
            phase: RawTypedPtr::from_pinned(&pinned[10]),
            needs_action: RawTypedPtr::from_pinned(&pinned[11]),
            rewards: RawTypedPtr::from_pinned(&pinned[12]),
            terminated: RawTypedPtr::from_pinned(&pinned[13]),
        }
    }

    unsafe fn into_slices<'a>(self) -> BatchObsSlicesMut<'a> {
        // SAFETY: Caller guarantees exclusive non-overlapping ownership, alignment, and live backing buffers.
        unsafe {
            BatchObsSlicesMut {
                global: self.global.into_mut_slice(),
                pokemon_entities: self.pokemon_entities.into_mut_slice(),
                pokemon_ids: self.pokemon_ids.into_mut_slice(),
                move_entities: self.move_entities.into_mut_slice(),
                move_ids: self.move_ids.into_mut_slice(),
                move_physics: self.move_physics.into_mut_slice(),
                event_ids: self.event_ids.into_mut_slice(),
                event_feats: self.event_feats.into_mut_slice(),
                preview_mask: self.preview_mask.into_mut_slice(),
                battle_mask: self.battle_mask.into_mut_slice(),
                phase: self.phase.into_mut_slice(),
                needs_action: self.needs_action.into_mut_slice(),
                rewards: self.rewards.into_mut_slice(),
                terminated: self.terminated.into_mut_slice(),
            }
        }
    }
}

fn fill_action_scratch(
    py: Python<'_>,
    actions: &Bound<'_, PyAny>,
    n: usize,
    scratch: &mut Vec<[usize; 2]>,
    label: &str,
) -> PyResult<()> {
    let buf = PyUntypedBuffer::get(actions)?;
    if !buf.is_c_contiguous() {
        buf.release(py);
        return Err(PyValueError::new_err(format!(
            "{label}: actions buffer must be C-contiguous"
        )));
    }
    if let Err(e) = validate_buffer_dtype(&buf, "actions", ExpectedDtype::I64) {
        buf.release(py);
        return Err(e);
    }
    if buf.item_count() != n * 2 {
        let got = buf.item_count();
        buf.release(py);
        return Err(PyValueError::new_err(format!(
            "{label}: expected {} int64 elements for ({}, 2) actions, got {}",
            n * 2,
            n,
            got
        )));
    }
    scratch.resize(n, [0, 0]);
    if n > 0 {
        // SAFETY: Validated non-null, 8-byte aligned, C-contiguous `i64` buffer of length `n * 2`.
        let slice = unsafe { std::slice::from_raw_parts(buf.buf_ptr().cast::<i64>(), n * 2) };
        for (slot, pair) in scratch.iter_mut().zip(slice.chunks_exact(2)) {
            let (a0, a1) = (pair[0], pair[1]);
            if a0 < 0 || a1 < 0 {
                buf.release(py);
                return Err(PyValueError::new_err(format!(
                    "negative action index ({a0}, {a1})"
                )));
            }
            *slot = [a0 as usize, a1 as usize];
        }
    }
    buf.release(py);
    Ok(())
}

#[pyclass(name = "VecEngine", module = "pokax._core")]
pub struct PyVecEngine {
    inner: VecEngine,
    last_rewards: Vec<[f32; 2]>,
    last_terminated: Vec<u8>,
    action_scratch: Vec<[usize; 2]>,
}

#[pymethods]
impl PyVecEngine {
    #[new]
    #[pyo3(signature = (dex, config_json, team_pool, num_envs, seed=0, auto_reset=true))]
    fn new(
        dex: &PyDex,
        config_json: &str,
        team_pool: Vec<String>,
        num_envs: usize,
        seed: u64,
        auto_reset: bool,
    ) -> PyResult<Self> {
        let config: RulesetConfig = serde_json::from_str(config_json)
            .map_err(|e| PyValueError::new_err(format!("invalid RulesetConfig JSON: {e}")))?;
        let inner = VecEngine::new(
            Arc::clone(&dex.inner),
            config,
            &team_pool,
            num_envs,
            seed,
            auto_reset,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner,
            last_rewards: vec![[0.0, 0.0]; num_envs],
            last_terminated: vec![0u8; num_envs],
            action_scratch: vec![[0, 0]; num_envs],
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.engines.len()
    }

    #[pyo3(signature = (games, seed=0, first_game_id=0))]
    fn simulate_random(
        &self,
        py: Python<'_>,
        games: u64,
        seed: u64,
        first_game_id: u64,
    ) -> PyResult<Py<PyDict>> {
        let stats = py
            .detach(|| {
                self.inner.simulate_random(
                    games,
                    seed,
                    first_game_id,
                    crate::engine::EmitMode::OutcomeOnly,
                )
            })
            .map_err(PyValueError::new_err)?;
        let out = PyDict::new(py);
        out.set_item("games", games)?;
        out.set_item("p1_wins", stats.p1_wins)?;
        out.set_item("p2_wins", stats.p2_wins)?;
        out.set_item("draws", stats.draws)?;
        out.set_item("turns", stats.turns)?;
        out.set_item("steps", stats.steps)?;
        Ok(out.unbind())
    }

    /// Zero-copy step: reads any C-contiguous native-endian `int64` buffer of `B * 2` elements
    /// (e.g. a NumPy `(B, 2)` int64 array) directly via the Python buffer protocol.
    fn step_array(&mut self, py: Python<'_>, actions: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.inner.engines.len();
        fill_action_scratch(py, actions, n, &mut self.action_scratch, "step_array")?;
        let inner = &mut self.inner;
        let actions_ref = &self.action_scratch;
        let last_rewards = &mut self.last_rewards;
        let last_terminated = &mut self.last_terminated;
        py.detach(|| inner.step_into(actions_ref, last_rewards, last_terminated))
            .map_err(PyValueError::new_err)
    }

    /// Zero-copy, zero-allocation batched observation writer: encodes all `B` battles in parallel
    /// via Rayon directly into a caller-supplied dict of writable C-contiguous NumPy arrays.
    #[pyo3(signature = (out, privileged=false))]
    fn observe_batch_into(
        &self,
        py: Python<'_>,
        out: &Bound<'_, PyDict>,
        privileged: bool,
    ) -> PyResult<()> {
        let b = self.inner.engines.len();
        let pinned = extract_batch_obs_pinned(out, b, "observe_batch_into")?;
        if !check_disjoint_pinned(&pinned, "observe_batch_into") {
            for p in pinned {
                p.buf.release(py);
            }
            return Err(PyValueError::new_err(
                "observe_batch_into: output buffers must not overlap in memory",
            ));
        }
        let ptrs = RawBatchObsPtrs::from_pinned(&pinned);
        let inner = &self.inner;
        let last_rewards = &self.last_rewards;
        let last_terminated = &self.last_terminated;
        let res = py.detach(move || {
            // SAFETY: All 14 buffers are pinned, pairwise disjoint, writable, C-contiguous, and aligned.
            let slices = unsafe { ptrs.into_slices() };
            inner.observe_batch_slices(
                privileged,
                Some(last_rewards),
                Some(last_terminated),
                slices,
            )
        });
        for p in pinned {
            p.buf.release(py);
        }
        res.map_err(PyValueError::new_err)
    }

    /// Zero-copy dual encoder: writes BOTH CTS and privileged observation dicts in one Rayon pass.
    fn observe_both_into(
        &self,
        py: Python<'_>,
        cts_out: &Bound<'_, PyDict>,
        priv_out: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let b = self.inner.engines.len();
        let cts_pin = extract_batch_obs_pinned(cts_out, b, "observe_both_into(cts)")?;
        let priv_pin = match extract_batch_obs_pinned(priv_out, b, "observe_both_into(priv)") {
            Ok(p) => p,
            Err(e) => {
                for p in cts_pin {
                    p.buf.release(py);
                }
                return Err(e);
            }
        };
        if !check_disjoint_pair(&cts_pin, &priv_pin) {
            for p in cts_pin {
                p.buf.release(py);
            }
            for p in priv_pin {
                p.buf.release(py);
            }
            return Err(PyValueError::new_err(
                "observe_both_into: output buffers must not overlap in memory",
            ));
        }
        let cts_ptrs = RawBatchObsPtrs::from_pinned(&cts_pin);
        let priv_ptrs = RawBatchObsPtrs::from_pinned(&priv_pin);
        let inner = &self.inner;
        let last_rewards = &self.last_rewards;
        let last_terminated = &self.last_terminated;
        let res = py.detach(move || {
            // SAFETY: All 28 buffers are pinned, pairwise disjoint, writable, C-contiguous, and aligned.
            let cts_slices = unsafe { cts_ptrs.into_slices() };
            let priv_slices = unsafe { priv_ptrs.into_slices() };
            inner.observe_both_slices(
                Some(last_rewards),
                Some(last_terminated),
                cts_slices,
                priv_slices,
            )
        });
        for p in cts_pin {
            p.buf.release(py);
        }
        for p in priv_pin {
            p.buf.release(py);
        }
        res.map_err(PyValueError::new_err)
    }

    /// Fused zero-copy step + auto-reset + dual CTS/privileged observation encoder in one Rayon pass.
    fn step_and_observe_both_into(
        &mut self,
        py: Python<'_>,
        actions: &Bound<'_, PyAny>,
        cts_out: &Bound<'_, PyDict>,
        priv_out: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let b = self.inner.engines.len();
        fill_action_scratch(
            py,
            actions,
            b,
            &mut self.action_scratch,
            "step_and_observe_both_into",
        )?;
        let cts_pin = extract_batch_obs_pinned(cts_out, b, "step_and_observe_both_into(cts)")?;
        let priv_pin =
            match extract_batch_obs_pinned(priv_out, b, "step_and_observe_both_into(priv)") {
                Ok(p) => p,
                Err(e) => {
                    for p in cts_pin {
                        p.buf.release(py);
                    }
                    return Err(e);
                }
            };
        if !check_disjoint_pair(&cts_pin, &priv_pin) {
            for p in cts_pin {
                p.buf.release(py);
            }
            for p in priv_pin {
                p.buf.release(py);
            }
            return Err(PyValueError::new_err(
                "step_and_observe_both_into: output buffers must not overlap in memory",
            ));
        }
        let cts_ptrs = RawBatchObsPtrs::from_pinned(&cts_pin);
        let priv_ptrs = RawBatchObsPtrs::from_pinned(&priv_pin);
        let inner = &mut self.inner;
        let actions_ref = &self.action_scratch;
        let last_rewards = &mut self.last_rewards;
        let last_terminated = &mut self.last_terminated;
        let res = py.detach(move || {
            // SAFETY: All 28 buffers are pinned, pairwise disjoint, writable, C-contiguous, and aligned.
            let cts_slices = unsafe { cts_ptrs.into_slices() };
            let priv_slices = unsafe { priv_ptrs.into_slices() };
            inner.step_and_observe_both_slices(
                actions_ref,
                last_rewards,
                last_terminated,
                cts_slices,
                priv_slices,
            )
        });
        for p in cts_pin {
            p.buf.release(py);
        }
        for p in priv_pin {
            p.buf.release(py);
        }
        res.map_err(PyValueError::new_err)
    }
}

// ---------------------------------------------------------------------------
// Mortal-Style `pokax._core.pkai` Native Rust Submodule
// ---------------------------------------------------------------------------

#[pyclass(name = "ShowdownAdapter", module = "pokax._core.pkai")]
pub struct PyShowdownAdapter {
    inner: ShowdownAdapter,
}

#[pymethods]
impl PyShowdownAdapter {
    #[new]
    #[pyo3(signature = (viewer_side, format_id="gen9championsbssregmd", open_team_sheets=false, bring_size=3, active_slots=1, ruleset_json=None))]
    fn new(
        viewer_side: u8,
        format_id: &str,
        open_team_sheets: bool,
        bring_size: u8,
        active_slots: u8,
        ruleset_json: Option<&str>,
    ) -> PyResult<Self> {
        let ruleset: RulesetSpec = match ruleset_json {
            Some(s) if !s.trim().is_empty() => serde_json::from_str(s)
                .map_err(|e| PyValueError::new_err(format!("invalid RulesetSpec JSON: {e}")))?,
            _ => RulesetSpec::default(),
        };
        let side = Side::new(viewer_side).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let shape = FormatShape {
            active_slots,
            team_size: 6,
            bring_size,
        };
        let inner = ShowdownAdapter::new(side, format_id, open_team_sheets, shape, ruleset)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn own_party_order(&self) -> Vec<u8> {
        self.inner
            .own_party_order
            .iter()
            .map(|m| m.as_u8())
            .collect()
    }

    #[getter]
    fn turn(&self) -> u16 {
        self.inner.turn
    }

    /// Parse Showdown protocol lines + optional request JSON -> list of canonical PkAI JSON lines.
    #[pyo3(signature = (log_lines, request_json=None))]
    fn parse_protocol_json(
        &mut self,
        log_lines: Vec<String>,
        request_json: Option<&str>,
    ) -> PyResult<Vec<String>> {
        let events = self
            .inner
            .parse_protocol(&log_lines, request_json)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        events
            .iter()
            .map(|e| serde_json::to_string(e).map_err(|err| PyValueError::new_err(err.to_string())))
            .collect()
    }

    /// Zero-JSON-roundtrip direct feed: Showdown protocol -> Rust PkAIEvent -> Rust Tracker!
    #[pyo3(signature = (tracker, log_lines, request_json=None))]
    fn feed_tracker(
        &mut self,
        tracker: &mut PyTracker,
        log_lines: Vec<String>,
        request_json: Option<&str>,
    ) -> PyResult<PyActionCandidate> {
        let cand = crate::pkai::feed_showdown_to_tracker(
            &mut self.inner,
            &mut tracker.inner,
            &tracker.dex,
            &log_lines,
            request_json,
        )
        .map_err(PyValueError::new_err)?;
        Ok(PyActionCandidate { inner: cand })
    }

    /// Translate quantized action ID directly into Showdown choice syntax using live `own_party_order`.
    fn index_to_showdown(&self, phase: i32, action_index: usize) -> PyResult<String> {
        let ph = match phase {
            0 => Phase::TeamPreview,
            1 => Phase::Turn,
            2 => Phase::ForceSwitch,
            _ => Phase::Terminal,
        };
        self.inner
            .index_to_showdown(ph, action_index)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn action_json_to_showdown(&self, action_json: &str) -> PyResult<String> {
        let act: PkAIAction =
            serde_json::from_str(action_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        pkai_to_showdown_choice(&act, &self.inner.own_party_order)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

/// Rayon-parallel `.pkai.jsonl` / `.zst` / `.gz` dataset loader (cf. Mortal's `GameplayLoader`).
#[pyclass(name = "ReplayLoader", module = "pokax._core.pkai")]
pub struct PyReplayLoader {
    dex: Arc<Dex>,
}

#[pymethods]
impl PyReplayLoader {
    #[new]
    fn new(dex: &PyDex) -> Self {
        Self {
            dex: Arc::clone(&dex.inner),
        }
    }

    /// Load & replay many `.pkai.jsonl(.zst|.gz)` files in parallel via Rayon (GIL released!).
    fn load_files<'py>(
        &self,
        py: Python<'py>,
        paths: Vec<String>,
        viewer_side: u8,
    ) -> PyResult<Bound<'py, PyList>> {
        if viewer_side > 1 {
            return Err(PyValueError::new_err("viewer_side must be 0 or 1"));
        }
        let samples = py
            .detach(|| load_replay_files_parallel(&paths, viewer_side, &self.dex))
            .map_err(PyValueError::new_err)?;
        let out = PyList::empty(py);
        for s in samples {
            let d = PyDict::new(py);
            d.set_item("viewer_side", s.viewer_side)?;
            d.set_item("winner", s.winner)?;
            d.set_item("total_events", s.total_events)?;
            d.set_item("chosen_actions", s.chosen_actions)?;
            let obs_list = PyList::empty(py);
            for ob in &s.decision_obs {
                obs_list.append(encoded_obs_to_pydict(py, ob)?)?;
            }
            d.set_item("decision_obs", obs_list)?;
            out.append(d)?;
        }
        Ok(out)
    }
}

#[pyfunction]
fn decode_preview_index(index: usize) -> PyResult<(u8, u8, u8)> {
    preview_index_to_order(index)
        .map(|[a, b, c]| (a, b, c))
        .ok_or_else(|| PyValueError::new_err(format!("preview index out of range: {index}")))
}

#[pyfunction]
fn encode_preview_order(order: Vec<u8>) -> PyResult<usize> {
    order_to_preview_index(&order)
        .ok_or_else(|| PyValueError::new_err(format!("invalid 6-choose-3 order: {order:?}")))
}

#[pyfunction]
fn is_canonical_60(index: usize) -> bool {
    is_canonical_preview_60(index)
}

#[pyfunction]
fn decode_preview_action_json(index: usize) -> PyResult<String> {
    let act = decode_singles_preview_action(index)
        .ok_or_else(|| PyValueError::new_err(format!("preview index out of range: {index}")))?;
    serde_json::to_string(&act).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn decode_battle_action_json(index: usize) -> PyResult<String> {
    let act = singles_63::decode_battle_action(index, GimmickRule::MegaOnly)
        .ok_or_else(|| PyValueError::new_err(format!("battle index out of range: {index}")))?;
    serde_json::to_string(&act).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn encode_battle_action_json(action_json: &str) -> PyResult<usize> {
    let act: PkAIAction =
        serde_json::from_str(action_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    singles_63::encode_battle_action(&act, GimmickRule::MegaOnly)
        .ok_or_else(|| PyValueError::new_err(format!("cannot encode battle action: {action_json}")))
}

#[pyfunction]
fn action_json_to_showdown(action_json: &str, party_order: Vec<u8>) -> PyResult<String> {
    let act: PkAIAction =
        serde_json::from_str(action_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let order: Vec<MonId> = party_order
        .into_iter()
        .map(|m| MonId::new(m).map_err(|e| PyValueError::new_err(e.to_string())))
        .collect::<PyResult<_>>()?;
    pkai_to_showdown_choice(&act, &order).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn validate_viewer_isolation_json(event_jsons: Vec<String>, viewer: &str) -> PyResult<Vec<String>> {
    let v = Viewer::from_str_name(viewer).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut events = Vec::with_capacity(event_jsons.len());
    for (i, s) in event_jsons.iter().enumerate() {
        let ev: PkAIEvent = serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("invalid PkAIEvent[{i}]: {e}")))?;
        events.push(ev);
    }
    Ok(validate_viewer_isolation(&events, v))
}

#[pyfunction]
fn write_pkai_file(path: &str, event_jsons: Vec<String>) -> PyResult<usize> {
    let mut events = Vec::with_capacity(event_jsons.len());
    for (i, s) in event_jsons.iter().enumerate() {
        let ev: PkAIEvent = serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("invalid PkAIEvent[{i}]: {e}")))?;
        events.push(ev);
    }
    write_events_file(Path::new(path), &events).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn read_pkai_file(path: &str) -> PyResult<Vec<String>> {
    let events =
        read_events_file(Path::new(path)).map_err(|e| PyValueError::new_err(e.to_string()))?;
    events
        .iter()
        .map(|e| serde_json::to_string(e).map_err(|err| PyValueError::new_err(err.to_string())))
        .collect()
}

fn register_pkai_submodule(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "pkai")?;
    sub.add("PKAI_VERSION", PKAI_VERSION)?;
    sub.add_class::<PyActionCandidate>()?;
    sub.add_class::<PyShowdownAdapter>()?;
    sub.add_class::<PyReplayLoader>()?;
    sub.add_function(wrap_pyfunction!(decode_preview_index, &sub)?)?;
    sub.add_function(wrap_pyfunction!(encode_preview_order, &sub)?)?;
    sub.add_function(wrap_pyfunction!(is_canonical_60, &sub)?)?;
    sub.add_function(wrap_pyfunction!(decode_preview_action_json, &sub)?)?;
    sub.add_function(wrap_pyfunction!(decode_battle_action_json, &sub)?)?;
    sub.add_function(wrap_pyfunction!(encode_battle_action_json, &sub)?)?;
    sub.add_function(wrap_pyfunction!(action_json_to_showdown, &sub)?)?;
    sub.add_function(wrap_pyfunction!(validate_viewer_isolation_json, &sub)?)?;
    sub.add_function(wrap_pyfunction!(write_pkai_file, &sub)?)?;
    sub.add_function(wrap_pyfunction!(read_pkai_file, &sub)?)?;
    parent.add_submodule(&sub)?;
    // Register in sys.modules so `from pokax._core.pkai import ...` works cleanly
    let sys = py.import("sys")?;
    let modules = sys.getattr("modules")?;
    modules.set_item("pokax._core.pkai", &sub)?;
    Ok(())
}

#[pymodule(name = "_core")]
fn core_module(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDex>()?;
    m.add_class::<PyBattleEngine>()?;
    m.add_class::<PyTracker>()?;
    m.add_class::<PyVecEngine>()?;
    m.add("OBS_SCHEMA_VERSION", OBS_SCHEMA_VERSION)?;
    m.add("PREVIEW_ACTION_DIM", PREVIEW_ACTION_DIM)?;
    m.add("BATTLE_ACTION_DIM", BATTLE_ACTION_DIM)?;
    m.add("GLOBAL_DIM", GLOBAL_DIM)?;
    m.add("MON_FEAT_DIM", MON_FEAT_DIM)?;
    m.add("MON_ID_DIM", MON_ID_DIM)?;
    m.add("MOVE_FEAT_DIM", MOVE_FEAT_DIM)?;
    m.add("MOVE_PHYSICS_DIM", MOVE_PHYSICS_DIM)?;
    m.add("EVENT_HISTORY_LEN", EVENT_HISTORY_LEN)?;
    m.add("EVENT_ID_DIM", EVENT_ID_DIM)?;
    m.add("EVENT_FEAT_DIM", EVENT_FEAT_DIM)?;
    m.add("EVENT_TYPE_VOCAB", EVENT_TYPE_VOCAB)?;
    m.add("SPECIES_STATIC_DIM", SPECIES_STATIC_DIM)?;
    m.add("MOVE_STATIC_DIM", MOVE_STATIC_DIM)?;
    m.add("ITEM_STATIC_DIM", ITEM_STATIC_DIM)?;
    m.add("ABILITY_STATIC_DIM", ABILITY_STATIC_DIM)?;
    m.add("OBS_MASK_GLOBAL_FIELD", obs_mask::GLOBAL_FIELD)?;
    m.add("OBS_MASK_OWN_EXACT_STATS", obs_mask::OWN_EXACT_STATS)?;
    m.add("OBS_MASK_ENTITY_IDENTITY", obs_mask::ENTITY_IDENTITY)?;
    m.add("OBS_MASK_TACTICAL_VOLATILES", obs_mask::TACTICAL_VOLATILES)?;
    m.add("OBS_MASK_MOVE_CATALOG", obs_mask::MOVE_CATALOG)?;
    m.add("OBS_MASK_OWN_PP", obs_mask::OWN_PP)?;
    m.add("OBS_MASK_OPP_PP", obs_mask::OPP_PP)?;
    m.add("OBS_MASK_SPEED_BOUNDS", obs_mask::SPEED_BOUNDS)?;
    m.add("OBS_MASK_DAMAGE_PHYSICS", obs_mask::DAMAGE_PHYSICS)?;
    m.add("OBS_MASK_EVENT_HISTORY", obs_mask::EVENT_HISTORY)?;
    m.add("OBS_MASK_ALL", obs_mask::ALL)?;
    m.add("OBS_MASK_PROTOCOL_ONLY", obs_mask::PROTOCOL_ONLY)?;
    m.add("OBS_MASK_NO_DAMAGE_PRED", obs_mask::NO_DAMAGE_PRED)?;
    m.add("OBS_MASK_NO_SPEED_PRED", obs_mask::NO_SPEED_PRED)?;
    m.add("OBS_MASK_NO_PHYSICS", obs_mask::NO_PHYSICS)?;
    register_pkai_submodule(py, m)?;
    Ok(())
}
