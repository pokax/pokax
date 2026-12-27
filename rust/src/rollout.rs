//! Independent complete battles. Each Rayon task owns its engine and counters,
//! so long games never force other workers to wait at a turn boundary.

use rayon::prelude::*;
use std::sync::Arc;

use crate::batch::VecEngine;
use crate::engine::{BattleCore, EmitMode};
use crate::pkai::Phase;
use crate::rng::{Rng, DOMAIN_BATTLE_RNG, DOMAIN_TEAM_SAMPLE};

#[derive(Debug, Default, PartialEq, Eq)]
pub struct RolloutStats {
    pub p1_wins: u64,
    pub p2_wins: u64,
    pub draws: u64,
    pub steps: u64,
    pub turns: u64,
}

impl RolloutStats {
    fn merge(mut self, other: Self) -> Self {
        self.p1_wins += other.p1_wins;
        self.p2_wins += other.p2_wins;
        self.draws += other.draws;
        self.steps += other.steps;
        self.turns += other.turns;
        self
    }
}

impl VecEngine {
    /// Run uniformly random legal policies without disturbing the live vector environments.
    /// The seed and absolute game ID determine both teams, actions and battle RNG.
    /// Independent ranges can be combined regardless of the Rayon worker count.
    pub fn simulate_random(
        &self,
        games: u64,
        seed: u64,
        first_game_id: u64,
        mode: EmitMode,
    ) -> Result<RolloutStats, String> {
        if self.config.shape != crate::pkai::FormatShape::SINGLES_63 {
            return Err("random rollouts require the singles 6-choose-3 codec".into());
        }
        if mode == EmitMode::Full {
            return Err("aggregate rollouts do not retain event logs".into());
        }
        if games == 0 {
            return Ok(RolloutStats::default());
        }
        first_game_id
            .checked_add(games - 1)
            .ok_or("game ID overflow")?;
        match mode {
            EmitMode::OutcomeOnly => self.run_chunks::<0>(games, seed, first_game_id),
            EmitMode::Headless => self.run_chunks::<2>(games, seed, first_game_id),
            EmitMode::Full => unreachable!(),
        }
    }

    fn run_chunks<const TRACKERS: usize>(
        &self,
        games: u64,
        seed: u64,
        first_game_id: u64,
    ) -> Result<RolloutStats, String> {
        let pool = &self.compiled_team_pool;
        let dex = &self.dex;
        let chunks = games
            .div_ceil(64)
            .min(16 * rayon::current_num_threads() as u64);
        let size = games.div_ceil(chunks);
        (0..games.div_ceil(size))
            .into_par_iter()
            .map(|chunk| {
                let start = chunk * size;
                let end = start.saturating_add(size).min(games);
                let mut engine = BattleCore::<TRACKERS>::new_headless_from_templates(
                    Arc::clone(dex),
                    self.config.clone(),
                    [&pool[0], &pool[0]],
                    Rng::from_u64(0),
                )?;
                let mut stats = RolloutStats::default();
                for offset in start..end {
                    let id = first_game_id + offset;
                    let mut policy = Rng::from_key(seed, id, 0, DOMAIN_TEAM_SAMPLE);
                    let teams = std::array::from_fn(|_| {
                        pool[policy.random(pool.len() as u32) as usize].as_slice()
                    });
                    engine.reset_headless_in_place(
                        dex,
                        teams,
                        Rng::from_key(seed, id, 0, DOMAIN_BATTLE_RNG),
                    )?;
                    while engine.state.phase != Phase::Terminal {
                        stats.turns += u64::from(engine.state.phase == Phase::Turn);
                        engine.step_random(dex, &mut policy)?;
                        stats.steps += 1;
                    }
                    match engine.state.winner {
                        Some(0) => stats.p1_wins += 1,
                        Some(1) => stats.p2_wins += 1,
                        _ => stats.draws += 1,
                    }
                }
                Ok(stats)
            })
            .try_reduce(RolloutStats::default, |a, b| Ok(a.merge(b)))
    }
}
