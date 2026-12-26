//! Rayon-parallelized static-shape batched simulator (`VecEngine`) for JAX RL training.
//! Eliminates ragged variable-length action buffers and secondary copies.

use rayon::prelude::*;
use std::sync::Arc;

use crate::dex::{Dex, TeamSet};
use crate::encode::{encode_privileged, encode_tracker, GLOBAL_DIM, MON_FEAT_DIM, MOVE_FEAT_DIM};
use crate::engine::BattleEngine;
use crate::physics::MOVE_PHYSICS_DIM;
use crate::pkai::{Phase, BATTLE_ACTION_DIM, PREVIEW_ACTION_DIM};
use crate::rng::Rng;
use crate::ruleset::RulesetConfig;
use crate::tracker::{EVENT_FEAT_DIM, EVENT_HISTORY_LEN};

pub struct BatchObsBuffers {
    pub batch_size: usize,
    // All tensors have leading shape (B, 2, ...) for both players simultaneously
    pub global: Vec<f32>,           // (B, 2, GLOBAL_DIM)
    pub pokemon_entities: Vec<f32>, // (B, 2, 2, 6, MON_FEAT_DIM)
    pub pokemon_ids: Vec<i32>,      // (B, 2, 2, 6, 3)
    pub move_entities: Vec<f32>,    // (B, 2, 2, 6, 4, MOVE_FEAT_DIM)
    pub move_ids: Vec<i32>,         // (B, 2, 2, 6, 4)
    pub move_physics: Vec<f32>,     // (B, 2, 4, MOVE_PHYSICS_DIM)
    pub event_history: Vec<f32>,    // (B, 2, EVENT_HISTORY_LEN, EVENT_FEAT_DIM)
    pub preview_mask: Vec<u8>,      // (B, 2, PREVIEW_ACTION_DIM)
    pub battle_mask: Vec<u8>,       // (B, 2, BATTLE_ACTION_DIM)
    pub phase: Vec<i32>,            // (B,)
    pub needs_action: Vec<u8>,      // (B, 2)
    pub rewards: Vec<f32>,          // (B, 2)
    pub terminated: Vec<u8>,        // (B,)
}

pub struct VecEngine {
    pub dex: Arc<Dex>,
    pub config: RulesetConfig,
    pub team_pool: Vec<Vec<TeamSet>>,
    pub engines: Vec<BattleEngine>,
    pub auto_reset: bool,
    seed_counter: u64,
}

impl VecEngine {
    pub fn new(
        dex: Arc<Dex>,
        config: RulesetConfig,
        team_pool_texts: &[String],
        num_envs: usize,
        seed: u64,
        auto_reset: bool,
    ) -> Result<Self, String> {
        if team_pool_texts.is_empty() {
            return Err("team_pool must not be empty".to_string());
        }
        let mut team_pool = Vec::with_capacity(team_pool_texts.len());
        for t in team_pool_texts {
            team_pool.push(dex.parse_team(t, config.level_cap)?);
        }
        let mut vec_eng = Self {
            dex,
            config,
            team_pool,
            engines: Vec::with_capacity(num_envs),
            auto_reset,
            seed_counter: seed,
        };
        for i in 0..num_envs {
            let eng = vec_eng.spawn_battle(i as u64)?;
            vec_eng.engines.push(eng);
        }
        Ok(vec_eng)
    }

    fn spawn_battle(&mut self, salt: u64) -> Result<BattleEngine, String> {
        self.seed_counter = self.seed_counter.wrapping_add(1);
        let s = self.seed_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt;
        let mut r = Rng::from_u64(s);
        let n = self.team_pool.len() as u32;
        let i0 = r.random(n) as usize;
        let i1 = r.random(n) as usize;
        BattleEngine::new_from_sets(
            Arc::clone(&self.dex),
            self.config.clone(),
            [self.team_pool[i0].clone(), self.team_pool[i1].clone()],
            r,
            false,
        )
    }

    /// Parallel step of all `B` battles with joint actions `(B, 2)`.
    pub fn step(&mut self, actions: &[[usize; 2]]) -> Result<Vec<[f32; 2]>, String> {
        if actions.len() != self.engines.len() {
            return Err(format!(
                "actions len {} != num_envs {}",
                actions.len(),
                self.engines.len()
            ));
        }

        let results: Vec<Result<([f32; 2], bool), String>> = self
            .engines
            .par_iter_mut()
            .zip(actions.par_iter())
            .map(|(eng, &act)| {
                let was_term = eng.state.phase == Phase::Terminal;
                if was_term {
                    return Ok(([0.0, 0.0], true));
                }
                eng.step_indices(act)?;
                let now_term = eng.state.phase == Phase::Terminal;
                let reward = if now_term {
                    match eng.state.winner {
                        Some(0) => [1.0, -1.0],
                        Some(1) => [-1.0, 1.0],
                        _ => [0.0, 0.0],
                    }
                } else {
                    [0.0, 0.0]
                };
                Ok((reward, now_term))
            })
            .collect();

        let mut rewards = Vec::with_capacity(self.engines.len());
        let mut to_reset = Vec::new();
        for (i, res) in results.into_iter().enumerate() {
            let (rew, done) = res?;
            rewards.push(rew);
            if done && self.auto_reset {
                to_reset.push(i);
            }
        }
        for idx in to_reset {
            self.engines[idx] = self.spawn_battle(idx as u64)?;
        }
        Ok(rewards)
    }

    /// Encode all `B` battles (both viewers `[0, 1]`) in parallel into flat static-shape arrays.
    pub fn observe_batch(
        &self,
        privileged: bool,
        last_rewards: Option<&[[f32; 2]]>,
    ) -> BatchObsBuffers {
        let b = self.engines.len();
        let dex = &self.dex;
        let encoded: Vec<_> = self
            .engines
            .par_iter()
            .map(|eng| {
                let o0 = if privileged {
                    encode_privileged(eng, 0)
                } else {
                    encode_tracker(&eng.trackers[0], dex)
                };
                let o1 = if privileged {
                    encode_privileged(eng, 1)
                } else {
                    encode_tracker(&eng.trackers[1], dex)
                };
                (
                    o0,
                    o1,
                    eng.state.phase as i32,
                    eng.state.phase == Phase::Terminal,
                )
            })
            .collect();

        let mut out = BatchObsBuffers {
            batch_size: b,
            global: Vec::with_capacity(b * 2 * GLOBAL_DIM),
            pokemon_entities: Vec::with_capacity(b * 2 * 2 * 6 * MON_FEAT_DIM),
            pokemon_ids: Vec::with_capacity(b * 2 * 2 * 6 * 3),
            move_entities: Vec::with_capacity(b * 2 * 2 * 6 * 4 * MOVE_FEAT_DIM),
            move_ids: Vec::with_capacity(b * 2 * 2 * 6 * 4),
            move_physics: Vec::with_capacity(b * 2 * 4 * MOVE_PHYSICS_DIM),
            event_history: Vec::with_capacity(b * 2 * EVENT_HISTORY_LEN * EVENT_FEAT_DIM),
            preview_mask: Vec::with_capacity(b * 2 * PREVIEW_ACTION_DIM),
            battle_mask: Vec::with_capacity(b * 2 * BATTLE_ACTION_DIM),
            phase: Vec::with_capacity(b),
            needs_action: Vec::with_capacity(b * 2),
            rewards: Vec::with_capacity(b * 2),
            terminated: Vec::with_capacity(b),
        };

        for (i, (o0, o1, ph, term)) in encoded.into_iter().enumerate() {
            out.phase.push(ph);
            out.terminated.push(u8::from(term));
            let rew = last_rewards.map(|r| r[i]).unwrap_or([0.0, 0.0]);
            out.rewards.extend_from_slice(&rew);
            for obs in [&o0, &o1] {
                out.global.extend_from_slice(&obs.global);
                for s in 0..2 {
                    for m in 0..6 {
                        out.pokemon_entities
                            .extend_from_slice(&obs.pokemon_entities[s][m]);
                        out.pokemon_ids.extend_from_slice(&obs.pokemon_ids[s][m]);
                        for k in 0..4 {
                            out.move_entities
                                .extend_from_slice(&obs.move_entities[s][m][k]);
                        }
                        out.move_ids.extend_from_slice(&obs.move_ids[s][m]);
                    }
                }
                for k in 0..4 {
                    out.move_physics.extend_from_slice(&obs.move_physics[k]);
                }
                for h in 0..EVENT_HISTORY_LEN {
                    out.event_history.extend_from_slice(&obs.event_history[h]);
                }
                out.preview_mask
                    .extend(obs.preview_mask.iter().map(|&v| u8::from(v)));
                out.battle_mask
                    .extend(obs.battle_mask.iter().map(|&v| u8::from(v)));
                out.needs_action.push(u8::from(obs.needs_action));
            }
        }

        out
    }
}
