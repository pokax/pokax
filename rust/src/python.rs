//! PyO3 bindings (`pokax._core` + Mortal-style `pokax._core.pkai` submodule).
//!
//! All protocol parsing, bound-checked serde validation, Showdown protocol translation,
//! `.pkai.jsonl`/`.zst`/`.gz` I/O, and Rayon parallel replay loading live purely in Rust.

use std::path::Path;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict, PyList};

use crate::batch::{BatchObsBuffers, VecEngine};
use crate::dex::Dex;
use crate::encode::{
    encode_privileged, encode_tracker, EncodedObs, GLOBAL_DIM, MON_FEAT_DIM, MOVE_FEAT_DIM,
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
use crate::tracker::{Tracker, EVENT_FEAT_DIM, EVENT_HISTORY_LEN};

fn f32_to_bytearray<'py>(py: Python<'py>, data: &[f32]) -> PyResult<Bound<'py, PyByteArray>> {
    let nbytes = data.len() * 4;
    PyByteArray::new_with(py, nbytes, |dst| {
        for (chunk, &val) in dst.chunks_exact_mut(4).zip(data.iter()) {
            chunk.copy_from_slice(&val.to_ne_bytes());
        }
        Ok(())
    })
}

fn i32_to_bytearray<'py>(py: Python<'py>, data: &[i32]) -> PyResult<Bound<'py, PyByteArray>> {
    let nbytes = data.len() * 4;
    PyByteArray::new_with(py, nbytes, |dst| {
        for (chunk, &val) in dst.chunks_exact_mut(4).zip(data.iter()) {
            chunk.copy_from_slice(&val.to_ne_bytes());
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
    let mut mon_ids = Vec::with_capacity(2 * 6 * 3);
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
    let mut hist = Vec::with_capacity(EVENT_HISTORY_LEN * EVENT_FEAT_DIM);
    for ev in &obs.event_history {
        hist.extend_from_slice(ev);
    }
    let pmask: Vec<u8> = obs.preview_mask.iter().map(|&b| u8::from(b)).collect();
    let bmask: Vec<u8> = obs.battle_mask.iter().map(|&b| u8::from(b)).collect();

    d.set_item("pokemon_entities", f32_to_bytearray(py, &mon_ent)?)?;
    d.set_item("pokemon_ids", i32_to_bytearray(py, &mon_ids)?)?;
    d.set_item("move_entities", f32_to_bytearray(py, &mov_ent)?)?;
    d.set_item("move_ids", i32_to_bytearray(py, &mov_ids)?)?;
    d.set_item("move_physics", f32_to_bytearray(py, &phys)?)?;
    d.set_item("event_history", f32_to_bytearray(py, &hist)?)?;
    d.set_item("preview_mask", u8_to_bytearray(py, &pmask)?)?;
    d.set_item("battle_mask", u8_to_bytearray(py, &bmask)?)?;
    d.set_item("phase", obs.phase)?;
    d.set_item("needs_action", obs.needs_action)?;
    Ok(d)
}

fn batch_obs_to_pydict<'py>(
    py: Python<'py>,
    buf: &BatchObsBuffers,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("batch_size", buf.batch_size)?;
    d.set_item("global", f32_to_bytearray(py, &buf.global)?)?;
    d.set_item(
        "pokemon_entities",
        f32_to_bytearray(py, &buf.pokemon_entities)?,
    )?;
    d.set_item("pokemon_ids", i32_to_bytearray(py, &buf.pokemon_ids)?)?;
    d.set_item("move_entities", f32_to_bytearray(py, &buf.move_entities)?)?;
    d.set_item("move_ids", i32_to_bytearray(py, &buf.move_ids)?)?;
    d.set_item("move_physics", f32_to_bytearray(py, &buf.move_physics)?)?;
    d.set_item("event_history", f32_to_bytearray(py, &buf.event_history)?)?;
    d.set_item("preview_mask", u8_to_bytearray(py, &buf.preview_mask)?)?;
    d.set_item("battle_mask", u8_to_bytearray(py, &buf.battle_mask)?)?;
    d.set_item("phase", i32_to_bytearray(py, &buf.phase)?)?;
    d.set_item("needs_action", u8_to_bytearray(py, &buf.needs_action)?)?;
    d.set_item("rewards", f32_to_bytearray(py, &buf.rewards)?)?;
    d.set_item("terminated", u8_to_bytearray(py, &buf.terminated)?)?;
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
    #[pyo3(signature = (dex, config_json, p1_team, p2_team, seed=None, sodium_seed=None, record_log=false))]
    fn new(
        dex: &PyDex,
        config_json: &str,
        p1_team: &str,
        p2_team: &str,
        seed: Option<u64>,
        sodium_seed: Option<&str>,
        record_log: bool,
    ) -> PyResult<Self> {
        let config: RulesetConfig = serde_json::from_str(config_json)
            .map_err(|e| PyValueError::new_err(format!("invalid RulesetConfig JSON: {e}")))?;
        let rng = if let Some(ss) = sodium_seed {
            Rng::from_showdown_seed(ss).map_err(PyValueError::new_err)?
        } else {
            Rng::from_u64(seed.unwrap_or(0))
        };
        let inner = BattleEngine::new_from_teams(
            Arc::clone(&dex.inner),
            config,
            [p1_team, p2_team],
            rng,
            record_log,
        )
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

    fn needs_action(&self, side: usize) -> bool {
        self.inner.needs_action(side)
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

    fn observe_raw<'py>(&self, py: Python<'py>, side: usize) -> PyResult<Bound<'py, PyDict>> {
        if side >= 2 {
            return Err(PyValueError::new_err("side must be 0 or 1"));
        }
        let obs = encode_tracker(&self.inner.trackers[side], &self.inner.dex);
        encoded_obs_to_pydict(py, &obs)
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
                                "id": self.inner.dex.moves[m.move_idx].id,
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
    fn new(dex: &PyDex, viewer_side: usize) -> PyResult<Self> {
        if viewer_side >= 2 {
            return Err(PyValueError::new_err("viewer_side must be 0 or 1"));
        }
        Ok(Self {
            dex: Arc::clone(&dex.inner),
            inner: Tracker::new(viewer_side),
        })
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

    /// Backwards-compatible alias for `update`.
    fn feed_pkai_json(&mut self, event_json: &str) -> PyResult<PyActionCandidate> {
        self.update(event_json)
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

    fn observe_raw<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let obs = encode_tracker(&self.inner, &self.dex);
        encoded_obs_to_pydict(py, &obs)
    }
}

#[pyclass(name = "VecEngine", module = "pokax._core")]
pub struct PyVecEngine {
    inner: VecEngine,
    last_rewards: Vec<[f32; 2]>,
    obs_buf: BatchObsBuffers,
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
            obs_buf: BatchObsBuffers::new(num_envs),
            action_scratch: vec![[0, 0]; num_envs],
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.engines.len()
    }

    fn step_indices(&mut self, py: Python<'_>, actions: Vec<[usize; 2]>) -> PyResult<()> {
        let inner = &mut self.inner;
        let last_rewards = &mut self.last_rewards;
        py.detach(|| inner.step_into(&actions, last_rewards))
            .map_err(PyValueError::new_err)
    }

    /// Zero-Python-list step: accepts raw native-endian contiguous `int64` bytes of shape `(B, 2)`.
    fn step_bytes(&mut self, py: Python<'_>, data: &[u8]) -> PyResult<()> {
        let n = self.inner.engines.len();
        let expected = n * 2 * std::mem::size_of::<i64>();
        if data.len() != expected {
            return Err(PyValueError::new_err(format!(
                "expected {} bytes for ({}, 2) int64 actions, got {}",
                expected,
                n,
                data.len()
            )));
        }
        self.action_scratch.resize(n, [0, 0]);
        for (slot, pair) in self.action_scratch.iter_mut().zip(data.chunks_exact(16)) {
            let a0 = i64::from_ne_bytes(pair[0..8].try_into().unwrap());
            let a1 = i64::from_ne_bytes(pair[8..16].try_into().unwrap());
            if a0 < 0 || a1 < 0 {
                return Err(PyValueError::new_err(format!(
                    "negative action index ({a0}, {a1})"
                )));
            }
            *slot = [a0 as usize, a1 as usize];
        }
        let inner = &mut self.inner;
        let actions = &self.action_scratch;
        let last_rewards = &mut self.last_rewards;
        py.detach(|| inner.step_into(actions, last_rewards))
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (privileged=false))]
    fn observe_batch_raw<'py>(
        &mut self,
        py: Python<'py>,
        privileged: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = &self.inner;
        let last_rewards = &self.last_rewards;
        let obs_buf = &mut self.obs_buf;
        py.detach(|| inner.observe_batch_into(privileged, Some(last_rewards), obs_buf));
        batch_obs_to_pydict(py, &self.obs_buf)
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
    m.add("PREVIEW_ACTION_DIM", PREVIEW_ACTION_DIM)?;
    m.add("BATTLE_ACTION_DIM", BATTLE_ACTION_DIM)?;
    m.add("GLOBAL_DIM", GLOBAL_DIM)?;
    m.add("MON_FEAT_DIM", MON_FEAT_DIM)?;
    m.add("MOVE_FEAT_DIM", MOVE_FEAT_DIM)?;
    m.add("MOVE_PHYSICS_DIM", MOVE_PHYSICS_DIM)?;
    m.add("EVENT_HISTORY_LEN", EVENT_HISTORY_LEN)?;
    m.add("EVENT_FEAT_DIM", EVENT_FEAT_DIM)?;
    register_pkai_submodule(py, m)?;
    Ok(())
}
