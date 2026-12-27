//! Rayon-parallelized static-shape batched simulator (`VecEngine`) for JAX RL training.
//!
//! - Uses `BattleEngine::new_headless_from_sets` (`EmitMode::Headless`) so rollouts keep bounded
//!   memory (zero accumulated `event_bufs`, zero spectator/omniscient event filtering).
//! - Parallelizes both stepping and auto-resets across Rayon threads with zero `TeamSet` cloning.
//! - Writes observations in parallel directly into caller-owned flat slices (`BatchObsSlicesMut`)
//!   with zero intermediate allocations or copies.

use rayon::prelude::*;
use std::sync::Arc;

use crate::dex::{Dex, TeamSet};
use crate::encode::{
    encode_privileged_into, encode_tracker_into, FlatObsMut, EVENT_FEATS_FLAT, EVENT_IDS_FLAT,
    GLOBAL_DIM, MON_ENTITIES_FLAT, MON_IDS_FLAT, MOVE_ENTITIES_FLAT, MOVE_IDS_FLAT,
    MOVE_PHYSICS_FLAT,
};
use crate::engine::BattleEngine;
use crate::pkai::{Phase, BATTLE_ACTION_DIM, PREVIEW_ACTION_DIM};
use crate::rng::{Rng, DOMAIN_BATTLE_RNG, DOMAIN_TEAM_SAMPLE};
use crate::ruleset::RulesetConfig;

/// Borrowed mutable flat slices for zero-copy batched observation encoding (e.g. directly into
/// NumPy arrays via Python's buffer protocol).
pub struct BatchObsSlicesMut<'a> {
    pub global: &'a mut [f32],
    pub pokemon_entities: &'a mut [f32],
    pub pokemon_ids: &'a mut [i32],
    pub move_entities: &'a mut [f32],
    pub move_ids: &'a mut [i32],
    pub move_physics: &'a mut [f32],
    pub event_ids: &'a mut [i32],
    pub event_feats: &'a mut [f32],
    pub preview_mask: &'a mut [u8],
    pub battle_mask: &'a mut [u8],
    pub phase: &'a mut [i32],
    pub needs_action: &'a mut [u8],
    pub rewards: &'a mut [f32],
    pub terminated: &'a mut [u8],
}

pub struct VecEngine {
    pub dex: Arc<Dex>,
    pub config: RulesetConfig,
    pub team_pool: Vec<Vec<TeamSet>>,
    pub engines: Vec<BattleEngine>,
    pub auto_reset: bool,
    root_seed: u64,
    /// Strictly monotonic per-environment episode counter `(root_seed, env_id, episode_id)`
    /// fed into ChaCha20 key derivation — provably cycle-free over $2^{64}$ episodes/env.
    env_episodes: Vec<u64>,
}

fn spawn_headless_battle(
    dex: &Arc<Dex>,
    config: &RulesetConfig,
    team_pool: &[Vec<TeamSet>],
    root_seed: u64,
    env_id: usize,
    episode_counter: &mut u64,
) -> Result<BattleEngine, String> {
    let ep = *episode_counter;
    *episode_counter = ep.wrapping_add(1);
    let mut team_rng = Rng::from_key(root_seed, env_id as u64, ep, DOMAIN_TEAM_SAMPLE);
    let battle_rng = Rng::from_key(root_seed, env_id as u64, ep, DOMAIN_BATTLE_RNG);
    let n = team_pool.len() as u32;
    let i0 = team_rng.random(n) as usize;
    let i1 = team_rng.random(n) as usize;
    BattleEngine::new_headless_from_sets(
        Arc::clone(dex),
        config.clone(),
        [team_pool[i0].as_slice(), team_pool[i1].as_slice()],
        battle_rng,
    )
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

        let mut env_episodes: Vec<u64> = vec![0u64; num_envs];
        let engines: Result<Vec<BattleEngine>, String> = env_episodes
            .par_iter_mut()
            .enumerate()
            .map(|(env_id, ep)| spawn_headless_battle(&dex, &config, &team_pool, seed, env_id, ep))
            .collect();

        Ok(Self {
            dex,
            config,
            team_pool,
            engines: engines?,
            auto_reset,
            root_seed: seed,
            env_episodes,
        })
    }

    /// Zero-allocation parallel step writing rewards and termination flags directly into caller slices.
    pub fn step_into(
        &mut self,
        actions: &[[usize; 2]],
        rewards_out: &mut [[f32; 2]],
        terminated_out: &mut [u8],
    ) -> Result<(), String> {
        let n = self.engines.len();
        if actions.len() != n {
            return Err(format!("actions len {} != num_envs {}", actions.len(), n));
        }
        if rewards_out.len() != n {
            return Err(format!(
                "rewards_out len {} != num_envs {}",
                rewards_out.len(),
                n
            ));
        }
        if terminated_out.len() != n {
            return Err(format!(
                "terminated_out len {} != num_envs {}",
                terminated_out.len(),
                n
            ));
        }

        let dex = &self.dex;
        let config = &self.config;
        let team_pool = &self.team_pool;
        let auto_reset = self.auto_reset;
        let root_seed = self.root_seed;

        self.engines
            .par_iter_mut()
            .enumerate()
            .zip(self.env_episodes.par_iter_mut())
            .zip(actions.par_iter())
            .zip(rewards_out.par_iter_mut())
            .zip(terminated_out.par_iter_mut())
            .try_for_each(
                |(((((env_id, eng), ep_cnt), &act), rew_slot), term_slot)| -> Result<(), String> {
                    if eng.state.phase == Phase::Terminal {
                        *rew_slot = [0.0, 0.0];
                        *term_slot = 1;
                        return Ok(());
                    }
                    eng.step_indices(act)?;
                    let now_term = eng.state.phase == Phase::Terminal;
                    *term_slot = u8::from(now_term);
                    *rew_slot = if now_term {
                        match eng.state.winner {
                            Some(0) => [1.0, -1.0],
                            Some(1) => [-1.0, 1.0],
                            _ => [0.0, 0.0],
                        }
                    } else {
                        [0.0, 0.0]
                    };
                    if now_term && auto_reset {
                        *eng = spawn_headless_battle(
                            dex, config, team_pool, root_seed, env_id, ep_cnt,
                        )?;
                    }
                    Ok(())
                },
            )
    }

    /// Encode all `B` battles (both viewers `[0, 1]`) in parallel directly into borrowed flat slices.
    pub fn observe_batch_slices(
        &self,
        privileged: bool,
        last_rewards: Option<&[[f32; 2]]>,
        last_terminated: Option<&[u8]>,
        out: BatchObsSlicesMut<'_>,
    ) -> Result<(), String> {
        let b = self.engines.len();
        let glb_stride = 2 * GLOBAL_DIM;
        let mon_e_stride = 2 * MON_ENTITIES_FLAT;
        let mon_i_stride = 2 * MON_IDS_FLAT;
        let mov_e_stride = 2 * MOVE_ENTITIES_FLAT;
        let mov_i_stride = 2 * MOVE_IDS_FLAT;
        let phys_stride = 2 * MOVE_PHYSICS_FLAT;
        let ev_ids_stride = 2 * EVENT_IDS_FLAT;
        let ev_feats_stride = 2 * EVENT_FEATS_FLAT;
        let pmask_stride = 2 * PREVIEW_ACTION_DIM;
        let bmask_stride = 2 * BATTLE_ACTION_DIM;

        let check_len = |name: &str, got: usize, expected: usize| -> Result<(), String> {
            if got != expected {
                return Err(format!(
                    "observe_batch_slices: buffer '{name}' len {got} != expected {expected}"
                ));
            }
            Ok(())
        };
        check_len("global", out.global.len(), b * glb_stride)?;
        check_len(
            "pokemon_entities",
            out.pokemon_entities.len(),
            b * mon_e_stride,
        )?;
        check_len("pokemon_ids", out.pokemon_ids.len(), b * mon_i_stride)?;
        check_len("move_entities", out.move_entities.len(), b * mov_e_stride)?;
        check_len("move_ids", out.move_ids.len(), b * mov_i_stride)?;
        check_len("move_physics", out.move_physics.len(), b * phys_stride)?;
        check_len("event_ids", out.event_ids.len(), b * ev_ids_stride)?;
        check_len("event_feats", out.event_feats.len(), b * ev_feats_stride)?;
        check_len("preview_mask", out.preview_mask.len(), b * pmask_stride)?;
        check_len("battle_mask", out.battle_mask.len(), b * bmask_stride)?;
        check_len("phase", out.phase.len(), b)?;
        check_len("needs_action", out.needs_action.len(), b * 2)?;
        check_len("rewards", out.rewards.len(), b * 2)?;
        check_len("terminated", out.terminated.len(), b)?;
        if let Some(rr) = last_rewards {
            check_len("last_rewards", rr.len(), b)?;
        }
        if let Some(lt) = last_terminated {
            check_len("last_terminated", lt.len(), b)?;
        }

        let dex = &self.dex;
        self.engines
            .par_iter()
            .enumerate()
            .zip(out.global.par_chunks_exact_mut(glb_stride))
            .zip(out.pokemon_entities.par_chunks_exact_mut(mon_e_stride))
            .zip(out.pokemon_ids.par_chunks_exact_mut(mon_i_stride))
            .zip(out.move_entities.par_chunks_exact_mut(mov_e_stride))
            .zip(out.move_ids.par_chunks_exact_mut(mov_i_stride))
            .zip(out.move_physics.par_chunks_exact_mut(phys_stride))
            .zip(out.event_ids.par_chunks_exact_mut(ev_ids_stride))
            .zip(out.event_feats.par_chunks_exact_mut(ev_feats_stride))
            .zip(out.preview_mask.par_chunks_exact_mut(pmask_stride))
            .zip(out.battle_mask.par_chunks_exact_mut(bmask_stride))
            .zip(out.phase.par_iter_mut())
            .zip(out.needs_action.par_chunks_exact_mut(2))
            .zip(out.rewards.par_chunks_exact_mut(2))
            .zip(out.terminated.par_iter_mut())
            .for_each(
                |(
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    (
                                                        (((((i, eng), glb), mon_e), mon_i), mov_e),
                                                        mov_i,
                                                    ),
                                                    phys,
                                                ),
                                                ev_ids,
                                            ),
                                            ev_feats,
                                        ),
                                        pmask,
                                    ),
                                    bmask,
                                ),
                                ph,
                            ),
                            needs,
                        ),
                        rew,
                    ),
                    term,
                )| {
                    *ph = eng.state.phase as i32;
                    let prev_term = last_terminated.map(|lt| lt[i] != 0).unwrap_or(false);
                    *term = u8::from(prev_term || eng.state.phase == Phase::Terminal);
                    let r = last_rewards.map(|rr| rr[i]).unwrap_or([0.0, 0.0]);
                    rew[0] = r[0];
                    rew[1] = r[1];

                    let (g0, g1) = glb.split_at_mut(GLOBAL_DIM);
                    let (me0, me1) = mon_e.split_at_mut(MON_ENTITIES_FLAT);
                    let (mi0, mi1) = mon_i.split_at_mut(MON_IDS_FLAT);
                    let (ve0, ve1) = mov_e.split_at_mut(MOVE_ENTITIES_FLAT);
                    let (vi0, vi1) = mov_i.split_at_mut(MOVE_IDS_FLAT);
                    let (p0, p1) = phys.split_at_mut(MOVE_PHYSICS_FLAT);
                    let (ei0, ei1) = ev_ids.split_at_mut(EVENT_IDS_FLAT);
                    let (ef0, ef1) = ev_feats.split_at_mut(EVENT_FEATS_FLAT);
                    let (pm0, pm1) = pmask.split_at_mut(PREVIEW_ACTION_DIM);
                    let (bm0, bm1) = bmask.split_at_mut(BATTLE_ACTION_DIM);

                    let flat0 = FlatObsMut {
                        global: g0,
                        pokemon_entities: me0,
                        pokemon_ids: mi0,
                        move_entities: ve0,
                        move_ids: vi0,
                        move_physics: p0,
                        event_ids: ei0,
                        event_feats: ef0,
                        preview_mask: pm0,
                        battle_mask: bm0,
                    };
                    let flat1 = FlatObsMut {
                        global: g1,
                        pokemon_entities: me1,
                        pokemon_ids: mi1,
                        move_entities: ve1,
                        move_ids: vi1,
                        move_physics: p1,
                        event_ids: ei1,
                        event_feats: ef1,
                        preview_mask: pm1,
                        battle_mask: bm1,
                    };

                    if privileged {
                        needs[0] = u8::from(encode_privileged_into(eng, 0, flat0));
                        needs[1] = u8::from(encode_privileged_into(eng, 1, flat1));
                    } else {
                        needs[0] = u8::from(encode_tracker_into(&eng.trackers[0], dex, flat0));
                        needs[1] = u8::from(encode_tracker_into(&eng.trackers[1], dex, flat1));
                    }
                },
            );
        Ok(())
    }
}
