//! Static ruleset and format-shape configuration.
//! Re-exports pure protocol ruleset descriptors from the standalone `pkai` crate
//! (`crates/pkai`) and adds `pokax`'s simulator-side `RulesetConfig`.

use serde::{Deserialize, Serialize};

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

    /// Extract self-describing `RulesetSpec` for embedding in `PkAIEvent::StartBattle`.
    pub fn to_spec(&self) -> RulesetSpec {
        let hp_rounding = HpRounding::for_status_ruleset(self.status_ruleset);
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
}
