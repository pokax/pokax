//! Static ruleset and format-shape policy layer.
//!
//! Centralizes EVERY ruleset-dependent formula and branch (`StatSystem`, `StatusRuleset`,
//! `PpRuleset`, `GimmickRule`, `FormatShape`) so `state.rs` holds pure battle-entity state
//! and `engine/` delegates all format/generation rules through `RulesetConfig`.

use serde::{Deserialize, Serialize};

use crate::dex::{Dex, MoveData, NatureData, TeamSet};
use crate::pkai::Gender;
use crate::rng::Rng;
use crate::state::{canonical_nature_id, MoveSlot, PokemonInit, PokemonState};

pub use pkai::ruleset::{
    FormatShape, GimmickRule, HpRounding, PpRuleset, PrngAlgorithm, RulesetSpec, StatSystem,
    StatusRuleset,
};

/// Complete compile/instantiation-time ruleset configuration for `pokax`.
/// No hidden global rule flags exist anywhere in the simulator.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RulesetConfig {
    pub format_id: String,
    pub shape: FormatShape,
    pub stat_system: StatSystem,
    pub status_ruleset: StatusRuleset,
    pub gimmick: GimmickRule,
    pub pp_ruleset: PpRuleset,
    pub open_team_sheets: bool,
    pub level_cap: u8,
    pub species_clause: bool,
    pub item_clause: bool,
    pub max_turns: u16,
}

/// Precompiled battle-ready Pokémon template (zero HashMap lookups or stat computation at reset time).
#[derive(Clone, Copy, Debug)]
pub struct CompiledMonTemplate {
    pub species_idx: usize,
    pub types: [crate::dex::TypeId; 2],
    pub has_second_type: bool,
    pub level: u8,
    /// `None` when gender must be sampled via `rng.random(2)` at battle start (exact Showdown parity).
    pub fixed_gender: Option<Gender>,
    pub sp: [u8; 6],
    pub ivs: [u8; 6],
    pub nature_id: &'static str,
    pub nature: NatureData,
    pub stats: [u16; 6],
    pub ability_idx: Option<usize>,
    pub item_idx: Option<usize>,
    pub moves: [MoveSlot; 4],
    pub num_moves: u8,
}

impl CompiledMonTemplate {
    #[inline]
    pub fn instantiate(&self, mon_id: u8, rng: &mut Rng) -> PokemonState {
        let gender = match self.fixed_gender {
            Some(g) => g,
            None => {
                // Exact Showdown sim/pokemon.ts: `this.battle.sample(['M', 'F'])`
                if rng.random(2) == 0 {
                    Gender::Male
                } else {
                    Gender::Female
                }
            }
        };
        PokemonState::from_init(PokemonInit {
            mon_id,
            species_idx: self.species_idx,
            types: self.types,
            has_second_type: self.has_second_type,
            level: self.level,
            gender,
            sp: self.sp,
            ivs: self.ivs,
            nature_id: self.nature_id,
            nature: self.nature,
            stats: self.stats,
            ability_idx: self.ability_idx,
            item_idx: self.item_idx,
            moves: self.moves,
            num_moves: self.num_moves,
        })
    }
}

impl RulesetConfig {
    /// Official Pokémon Champions Ranked Singles (6-choose-3, Lv.50, Reg M-D, CTS).
    pub fn champions_singles_reg_md(open_team_sheets: bool) -> Self {
        Self {
            format_id: if open_team_sheets {
                "gen9championsbssregmdots".to_string()
            } else {
                "gen9championsbssregmd".to_string()
            },
            shape: FormatShape::SINGLES_63,
            stat_system: StatSystem::ChampionsSp,
            status_ruleset: StatusRuleset::Champions,
            gimmick: GimmickRule::MegaOnly,
            pp_ruleset: PpRuleset::ChampionsCap20,
            open_team_sheets,
            level_cap: 50,
            species_clause: true,
            item_clause: true,
            max_turns: 200,
        }
    }

    /// Forward-compatible preset for future 6-choose-4 Doubles (VGC Reg M-D).
    pub fn champions_doubles_reg_md(open_team_sheets: bool) -> Self {
        Self {
            format_id: "gen9championsvgc2026regmd".to_string(),
            shape: FormatShape::DOUBLES_64,
            stat_system: StatSystem::ChampionsSp,
            status_ruleset: StatusRuleset::Champions,
            gimmick: GimmickRule::MegaOnly,
            pp_ruleset: PpRuleset::ChampionsCap20,
            open_team_sheets,
            level_cap: 50,
            species_clause: true,
            item_clause: true,
            max_turns: 200,
        }
    }

    /// Public HP rounding policy for this ruleset.
    #[inline]
    pub fn hp_rounding(&self) -> HpRounding {
        HpRounding::for_status_ruleset(self.status_ruleset)
    }

    /// Extract self-describing `RulesetSpec` for embedding in `PkAIEvent::StartBattle`.
    pub fn to_spec(&self) -> RulesetSpec {
        let hp_rounding = self.hp_rounding();
        let prng = match self.status_ruleset {
            StatusRuleset::Champions => PrngAlgorithm::ChampionsSodium,
            _ => PrngAlgorithm::ShowdownLcrng,
        };
        RulesetSpec {
            generation: 9,
            stat_system: self.stat_system,
            status_ruleset: self.status_ruleset,
            hp_rounding,
            gimmick: self.gimmick,
            pp_ruleset: self.pp_ruleset,
            prng,
            level_cap: self.level_cap,
            has_team_preview: true,
            species_clause: self.species_clause,
            item_clause: self.item_clause,
            sleep_clause: false,
            best_of: 1,
            game_index: 1,
            series_score: [0, 0],
            match_id: None,
        }
    }

    /// Screen damage modifier numerator/denominator (4096-scale: 0.5 in Singles, 2732/4096 in Doubles).
    #[inline]
    pub fn screen_modifier_4096(&self) -> u32 {
        if self.shape.is_singles() {
            2048
        } else {
            2732
        }
    }

    /// Compute battle stats under this ruleset's `StatSystem`.
    #[inline]
    pub fn compute_stats(
        &self,
        base: [u16; 6],
        evs_or_sp: [u8; 6],
        ivs: [u8; 6],
        nature: NatureData,
        level: u8,
    ) -> [u16; 6] {
        compute_stats(base, evs_or_sp, ivs, nature, level, self.stat_system)
    }

    /// Compute effective maximum PP under this ruleset's `PpRuleset`.
    #[inline]
    pub fn compute_max_pp(&self, m: &MoveData) -> u8 {
        compute_max_pp(m, self.pp_ruleset)
    }

    /// Precompile a `TeamSet` once so `VecEngine` resets never touch HashMaps or recompute stats.
    pub fn compile_team_set(
        &self,
        set: &TeamSet,
        dex: &Dex,
    ) -> Result<CompiledMonTemplate, String> {
        let species_idx = dex.species_idx(&set.species).ok_or_else(|| {
            format!(
                "unknown species '{}' in format {}",
                set.species, dex.format_id
            )
        })?;
        let sp_data = &dex.species[species_idx];
        let nature = dex.natures.get(&set.nature).copied().unwrap_or(NatureData {
            plus: None,
            minus: None,
        });
        let level = self.level_cap.min(set.level.max(1));
        let stats = self.compute_stats(sp_data.base_stats, set.evs, set.ivs, nature, level);

        let mut moves = [MoveSlot::default(); 4];
        let mut num_moves = 0u8;
        for m_id in set.moves.iter().take(4) {
            let m_idx = dex
                .move_idx(m_id)
                .ok_or_else(|| format!("unknown move '{m_id}' in format {}", dex.format_id))?;
            let max_pp = self.compute_max_pp(&dex.moves[m_idx]);
            moves[num_moves as usize] = MoveSlot {
                move_idx: u16::try_from(m_idx)
                    .map_err(|_| format!("move index out of range for {m_id}"))?,
                pp: max_pp,
                max_pp,
                disabled: false,
            };
            num_moves += 1;
        }
        if num_moves == 0 {
            return Err(format!("species '{}' has no moves", set.species));
        }

        let fixed_gender = if !set.gender.is_empty() {
            Some(Gender::parse(&set.gender).unwrap_or(Gender::Genderless))
        } else if !sp_data.gender.is_empty() {
            Some(Gender::parse(&sp_data.gender).unwrap_or(Gender::Genderless))
        } else {
            None
        };

        Ok(CompiledMonTemplate {
            species_idx,
            types: sp_data.types,
            has_second_type: sp_data.has_second_type,
            level,
            fixed_gender,
            sp: set.evs,
            ivs: set.ivs,
            nature_id: canonical_nature_id(&set.nature),
            nature,
            stats,
            ability_idx: dex.ability_idx(&set.ability),
            item_idx: dex.item_idx(&set.item),
            moves,
            num_moves,
        })
    }

    /// Build a battle-ready `PokemonState` from a `TeamSet`, applying level cap, stat system,
    /// PP ruleset, and Showdown-exact gender sampling.
    pub fn build_pokemon(
        &self,
        mon_id: u8,
        set: &TeamSet,
        dex: &Dex,
        rng: &mut Rng,
    ) -> Result<PokemonState, String> {
        Ok(self.compile_team_set(set, dex)?.instantiate(mon_id, rng))
    }

    /// Check Mega Evolution legality for a Pokémon under this ruleset's gimmick policy.
    #[inline]
    pub fn can_mega_evolve(
        &self,
        dex: &Dex,
        mon: &PokemonState,
        side_mega_used: bool,
    ) -> Option<usize> {
        if side_mega_used || mon.is_mega || mon.fainted || !self.gimmick.allows_mega() {
            return None;
        }
        let item_idx = mon.active_item_idx()?;
        dex.mega_target(mon.species_idx, item_idx)
    }

    /// Sample initial sleep duration turns (exact Showdown RNG draw).
    #[inline]
    pub fn roll_sleep_turns(&self, rng: &mut Rng) -> u8 {
        match self.status_ruleset {
            StatusRuleset::Champions => rng.sample(&[2u8, 3, 3]),
            StatusRuleset::Gen9Mainline
            | StatusRuleset::Gen7Mainline
            | StatusRuleset::Gen5Mainline => rng.random_range(2, 5) as u8,
        }
    }

    /// Initial freeze counter when Freeze is inflicted (3 in Champions guaranteed thaw, 0 in mainline).
    #[inline]
    pub fn initial_freeze_turns(&self) -> u8 {
        match self.status_ruleset {
            StatusRuleset::Champions => 3,
            StatusRuleset::Gen9Mainline
            | StatusRuleset::Gen7Mainline
            | StatusRuleset::Gen5Mainline => 0,
        }
    }

    /// Perform per-turn freeze thaw check. Returns `(thawed, next_status_turns)`.
    /// Preserves exact Showdown Champions short-circuit (`rem == 0 || randomChance(1, 4)`).
    #[inline]
    pub fn roll_freeze_thaw(&self, rng: &mut Rng, cur_turns: u8) -> (bool, u8) {
        match self.status_ruleset {
            StatusRuleset::Champions => {
                let rem = cur_turns.saturating_sub(1);
                let thawed = rem == 0 || rng.chance(1, 4);
                (thawed, if thawed { 0 } else { rem })
            }
            StatusRuleset::Gen9Mainline
            | StatusRuleset::Gen7Mainline
            | StatusRuleset::Gen5Mainline => (rng.chance(1, 5), 0),
        }
    }

    /// Full-paralysis denominator (`1 / denom`: 8 in Champions, 4 in mainline).
    #[inline]
    pub fn paralysis_chance_denom(&self) -> u32 {
        match self.status_ruleset {
            StatusRuleset::Champions => 8,
            StatusRuleset::Gen9Mainline
            | StatusRuleset::Gen7Mainline
            | StatusRuleset::Gen5Mainline => 4,
        }
    }

    /// Salt Cure residual HP denominator (`max_hp / denom`: Champions halves damage to 8/16).
    #[inline]
    pub fn salt_cure_denom(&self, is_water_or_steel: bool) -> u16 {
        match self.status_ruleset {
            StatusRuleset::Champions => {
                if is_water_or_steel {
                    8
                } else {
                    16
                }
            }
            StatusRuleset::Gen9Mainline
            | StatusRuleset::Gen7Mainline
            | StatusRuleset::Gen5Mainline => {
                if is_water_or_steel {
                    4
                } else {
                    8
                }
            }
        }
    }
}

/// Exact stat calculation matching Pokémon Showdown `data/mods/champions/scripts.ts`
/// and `sim/battle.ts`.
pub fn compute_stats(
    base: [u16; 6],
    evs_or_sp: [u8; 6],
    ivs: [u8; 6],
    nature: NatureData,
    level: u8,
    system: StatSystem,
) -> [u16; 6] {
    let mut out = [0u16; 6];
    let lv = level as u32;
    for (i, slot) in out.iter_mut().enumerate() {
        let b = base[i] as u32;
        let ev = evs_or_sp[i] as u32;
        let iv = ivs[i] as u32;
        if i == 0 {
            if b == 1 {
                *slot = 1; // Shedinja
            } else {
                *slot = match system {
                    StatSystem::ChampionsSp => (b + ev + 75) as u16,
                    StatSystem::MainlineEvIv | StatSystem::LegacyDv => {
                        (((2 * b + iv + (ev / 4) + 100) * lv) / 100 + 10) as u16
                    }
                };
            }
        } else {
            let mut st = match system {
                StatSystem::ChampionsSp => b + ev + 20,
                StatSystem::MainlineEvIv | StatSystem::LegacyDv => {
                    ((2 * b + iv + (ev / 4)) * lv) / 100 + 5
                }
            };
            if nature.plus == Some(i) {
                st = ((st * 110) & 0xFFFF) / 100;
            } else if nature.minus == Some(i) {
                st = ((st * 90) & 0xFFFF) / 100;
            }
            *slot = st as u16;
        }
    }
    out
}

/// Exact PP calculation matching `data/mods/champions/scripts.ts`.
pub fn compute_max_pp(m: &MoveData, ruleset: PpRuleset) -> u8 {
    if m.no_pp_boosts {
        return m.pp;
    }
    match ruleset {
        PpRuleset::ChampionsCap20 => {
            let base = m.pp.min(20);
            (base / 5 + 1) * 4
        }
        PpRuleset::Standard => ((m.pp as u16 * 8) / 5) as u8,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn champions_sp_stat_formula_matches_showdown() {
        // Charizard base: 78 / 84 / 78 / 109 / 85 / 100, Timid (+spe, -atk), SP: [0,0,0,32,2,32]
        let timid = NatureData {
            plus: Some(5),
            minus: Some(1),
        };
        let stats = compute_stats(
            [78, 84, 78, 109, 85, 100],
            [0, 0, 0, 32, 2, 32],
            [31; 6],
            timid,
            50,
            StatSystem::ChampionsSp,
        );
        // HP = 78 + 0 + 75 = 153
        // Atk = floor((84 + 0 + 20) * 90 / 100) = floor(9360 / 100) = 93
        // Def = 78 + 0 + 20 = 98
        // SpA = 109 + 32 + 20 = 161
        // SpD = 85 + 2 + 20 = 107
        // Spe = floor((100 + 32 + 20) * 110 / 100) = floor(16720 / 100) = 167
        assert_eq!(stats, [153, 93, 98, 161, 107, 167]);
    }

    #[test]
    fn champions_ruleset_policies() {
        let cfg = RulesetConfig::champions_singles_reg_md(false);
        assert_eq!(cfg.paralysis_chance_denom(), 8);
        assert_eq!(cfg.initial_freeze_turns(), 3);
        assert_eq!(cfg.salt_cure_denom(true), 8);
        assert_eq!(cfg.salt_cure_denom(false), 16);
        assert_eq!(cfg.screen_modifier_4096(), 2048);
        let mut rng = Rng::from_u64(1);
        let (thawed, next) = cfg.roll_freeze_thaw(&mut rng, 1);
        assert!(thawed);
        assert_eq!(next, 0);
    }
}
