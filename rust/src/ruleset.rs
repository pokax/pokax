//! Static ruleset and format-shape configuration.
//! Mirrors `pokax/common/config.py` (Mahjax-style frozen config layer).

use serde::{Deserialize, Serialize};

/// Structural shape of a battle format (Singles 6-choose-3, Doubles 6-choose-4, etc.).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatShape {
    pub active_slots: u8,
    pub team_size: u8,
    pub bring_size: u8,
}

impl FormatShape {
    pub const SINGLES_63: Self = Self {
        active_slots: 1,
        team_size: 6,
        bring_size: 3,
    };

    pub const DOUBLES_64: Self = Self {
        active_slots: 2,
        team_size: 6,
        bring_size: 4,
    };

    pub const SINGLES_66: Self = Self {
        active_slots: 1,
        team_size: 6,
        bring_size: 6,
    };

    #[inline]
    pub fn is_singles(&self) -> bool {
        self.active_slots == 1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatSystem {
    /// Pokémon Champions: 66 total Stat Points, max 32/stat, no IVs.
    ChampionsSp,
    /// Mainline Gen 9: 510 total EVs, max 252/stat, 0..=31 IVs.
    MainlineEvIv,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatusRuleset {
    /// Pokémon Champions: par 1/8, slp [2,3,3], frz 1/4 & turn-3 guaranteed thaw, salt cure halved.
    Champions,
    /// Mainline Gen 9: par 1/4, slp [2,3,4], frz 1/5 unlimited turns.
    Gen9Mainline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GimmickRule {
    /// Pokémon Champions: 1 Mega Evolution per battle, persists after fainting, no Tera.
    MegaOnly,
    /// Mainline SV: 1 Terastallization per battle.
    TeraOnly,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PpRuleset {
    /// Pokémon Champions: base PP capped at 20, max PP = (min(pp, 20)/5 + 1) * 4 unless noPPBoosts.
    ChampionsCap20,
    /// Standard Gen 9: pp * 8 / 5 unless noPPBoosts.
    Standard,
}

/// Complete compile/instantiation-time ruleset configuration.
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
