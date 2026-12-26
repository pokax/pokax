//! Core battle state structures (native support for both 1-slot Singles and future 2-slot Doubles).

use crate::dex::{Dex, MoveData, NatureData, TeamSet, TypeId};
use crate::pkai::{Phase, PreviewMon};
use crate::rng::Rng;
use crate::ruleset::{PpRuleset, RulesetConfig, StatSystem};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Status {
    #[default]
    None = 0,
    Brn = 1,
    Par = 2,
    Psn = 3,
    Tox = 4,
    Slp = 5,
    Frz = 6,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Brn => "brn",
            Self::Par => "par",
            Self::Psn => "psn",
            Self::Tox => "tox",
            Self::Slp => "slp",
            Self::Frz => "frz",
        }
    }

    pub fn from_id(s: &str) -> Self {
        match s {
            "brn" => Self::Brn,
            "par" => Self::Par,
            "psn" => Self::Psn,
            "tox" => Self::Tox,
            "slp" => Self::Slp,
            "frz" => Self::Frz,
            _ => Self::None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Weather {
    #[default]
    None = 0,
    Sun = 1,
    Rain = 2,
    Sand = 3,
    Snow = 4,
}

impl Weather {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Sun => "sun",
            Self::Rain => "rain",
            Self::Sand => "sand",
            Self::Snow => "snow",
        }
    }

    pub fn from_id(s: &str) -> Self {
        match s {
            "sun" | "sunnyday" | "desolateland" => Self::Sun,
            "rain" | "raindance" | "primordialsea" => Self::Rain,
            "sand" | "sandstorm" => Self::Sand,
            "snow" | "snowscape" | "hail" => Self::Snow,
            _ => Self::None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Terrain {
    #[default]
    None = 0,
    Electric = 1,
    Grassy = 2,
    Misty = 3,
    Psychic = 4,
}

impl Terrain {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Electric => "electric",
            Self::Grassy => "grassy",
            Self::Misty => "misty",
            Self::Psychic => "psychic",
        }
    }

    pub fn from_id(s: &str) -> Self {
        match s {
            "electric" | "electricterrain" => Self::Electric,
            "grassy" | "grassyterrain" => Self::Grassy,
            "misty" | "mistyterrain" => Self::Misty,
            "psychic" | "psychicterrain" => Self::Psychic,
            _ => Self::None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum ProtectKind {
    #[default]
    None = 0,
    Protect = 1,
    SpikyShield = 2,
    KingsShield = 3,
    BanefulBunker = 4,
}

#[derive(Clone, Debug)]
pub struct MoveSlot {
    pub move_idx: usize,
    pub pp: u8,
    pub max_pp: u8,
    pub disabled: bool,
}

#[derive(Clone, Debug)]
pub struct PokemonState {
    pub mon_id: u8, // Fixed 0..5 index throughout the entire battle
    pub species_idx: usize,
    pub base_species_idx: usize,
    pub types: [TypeId; 2],
    pub has_second_type: bool,
    pub level: u8,
    pub gender: String,
    pub sp: [u8; 6],
    pub ivs: [u8; 6],
    pub nature_id: String,
    pub nature: NatureData,
    pub stats: [u16; 6], // hp, atk, def, spa, spd, spe
    pub hp: u16,
    pub max_hp: u16,
    pub status: Status,
    pub status_turns: u8,
    pub toxic_counter: u8,
    pub ability_idx: Option<usize>,
    pub base_ability_idx: Option<usize>,
    pub item_idx: Option<usize>,
    pub item_consumed: bool,
    pub moves: Vec<MoveSlot>,
    pub boosts: [i8; 7], // atk, def, spa, spd, spe, acc, eva
    pub fainted: bool,
    pub brought: bool,
    pub is_active: bool,
    pub is_mega: bool,
    // Volatile / turn-scoped state
    pub protect_counter: u8,
    pub stall_turns: u8,
    pub protected: bool,
    pub protect_kind: ProtectKind,
    pub enduring: bool,
    pub focus_energy: bool,
    pub cursed: bool,
    pub trapped_by_move: bool,
    pub throat_chop_turns: u8,
    pub heal_block_turns: u8,
    pub encore_turns: u8,
    pub encore_move_idx: Option<usize>,
    pub disable_turns: u8,
    pub disable_move_idx: Option<usize>,
    pub perish_turns: u8,
    pub destiny_bond: bool,
    pub glaive_rush: bool,
    pub chilly_reception_vol: bool,
    pub must_recharge: bool,
    pub locked_move_turns: u8,
    pub locked_move_slot: Option<u8>,
    pub partially_trapped_turns: u8,
    pub partially_trapped_band: bool,
    pub active_move_actions: u8,
    /// Champions (`data/mods/champions/scripts.js:302`) resets `timesAttacked` on switch-out!
    pub times_attacked: u8,
    pub damaged_by_foe_this_turn: bool,
    pub hurt_this_turn: bool,
    pub stats_raised_this_turn: bool,
    pub stats_lowered_this_turn: bool,
    pub move_last_turn_failed: bool,
    pub gem_volatile: bool,
    pub flinched: bool,
    pub confusion_turns: u8,
    pub choice_locked_slot: Option<u8>,
    pub substitute_hp: u16,
    /// Flash Fire boost: per Reg M-D v1.3, persists across Mega Evolution (Mega Heatran).
    pub flash_fire_boost: bool,
    pub first_turn_active: bool,
    pub active_turns: u8,
    pub moved_this_turn: bool,
    pub last_move_idx: Option<usize>,
    pub taunt_turns: u8,
    pub leech_seed: bool,
    pub salt_cure: bool,
    pub yawn_turns: u8,
    pub roost_grounded: bool,
    pub disguise_busted: bool,
    pub ice_face_busted: bool,
    pub bond_triggered: bool,
    pub syrup_triggered: bool,
    pub unburden: bool,
    pub protean_used: bool,
    pub slow_start_turns: u8,
    pub charged: bool,
    pub opportunist_boosts: [i8; 7],
    pub opportunist_ready: bool,
    pub move_last_turn_result: bool,
    pub metronome_last_move: Option<String>,
    pub metronome_count: u8,
    pub mirror_herb_boosts: [i8; 7],
    pub mirror_herb_ready: bool,
}

impl PokemonState {
    pub fn from_set(
        mon_id: u8,
        set: &TeamSet,
        dex: &Dex,
        config: &RulesetConfig,
        rng: &mut Rng,
    ) -> Result<Self, String> {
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
        let level = config.level_cap.min(set.level.max(1));
        let stats = compute_stats(
            sp_data.base_stats,
            set.evs,
            set.ivs,
            nature,
            level,
            config.stat_system,
        );

        let mut moves = Vec::with_capacity(4);
        for m_id in set.moves.iter().take(4) {
            let m_idx = dex
                .move_idx(m_id)
                .ok_or_else(|| format!("unknown move '{m_id}' in format {}", dex.format_id))?;
            let max_pp = compute_max_pp(&dex.moves[m_idx], config.pp_ruleset);
            moves.push(MoveSlot {
                move_idx: m_idx,
                pp: max_pp,
                max_pp,
                disabled: false,
            });
        }
        if moves.is_empty() {
            return Err(format!("species '{}' has no moves", set.species));
        }

        let ability_idx = dex.ability_idx(&set.ability);
        let item_idx = dex.item_idx(&set.item);

        Ok(Self {
            mon_id,
            species_idx,
            base_species_idx: species_idx,
            types: sp_data.types,
            has_second_type: sp_data.has_second_type,
            level,
            gender: if !set.gender.is_empty() {
                set.gender.clone()
            } else if !sp_data.gender.is_empty() {
                sp_data.gender.clone()
            } else {
                // Exact Showdown sim/pokemon.ts: `this.battle.sample(['M', 'F'])`
                if rng.random(2) == 0 {
                    "M".to_string()
                } else {
                    "F".to_string()
                }
            },
            sp: set.evs,
            ivs: set.ivs,
            nature_id: set.nature.clone(),
            nature,
            stats,
            hp: stats[0],
            max_hp: stats[0],
            status: Status::None,
            status_turns: 0,
            toxic_counter: 0,
            ability_idx,
            base_ability_idx: ability_idx,
            item_idx,
            item_consumed: false,
            moves,
            boosts: [0; 7],
            fainted: false,
            brought: false,
            is_active: false,
            is_mega: false,
            protect_counter: 0,
            stall_turns: 0,
            protected: false,
            protect_kind: ProtectKind::None,
            enduring: false,
            focus_energy: false,
            cursed: false,
            trapped_by_move: false,
            throat_chop_turns: 0,
            heal_block_turns: 0,
            encore_turns: 0,
            encore_move_idx: None,
            disable_turns: 0,
            disable_move_idx: None,
            perish_turns: 0,
            destiny_bond: false,
            glaive_rush: false,
            chilly_reception_vol: false,
            must_recharge: false,
            locked_move_turns: 0,
            locked_move_slot: None,
            partially_trapped_turns: 0,
            partially_trapped_band: false,
            active_move_actions: 0,
            times_attacked: 0,
            damaged_by_foe_this_turn: false,
            hurt_this_turn: false,
            stats_raised_this_turn: false,
            stats_lowered_this_turn: false,
            move_last_turn_failed: false,
            gem_volatile: false,
            flinched: false,
            confusion_turns: 0,
            choice_locked_slot: None,
            substitute_hp: 0,
            flash_fire_boost: false,
            first_turn_active: false,
            active_turns: 0,
            moved_this_turn: false,
            last_move_idx: None,
            taunt_turns: 0,
            leech_seed: false,
            salt_cure: false,
            yawn_turns: 0,
            roost_grounded: false,
            disguise_busted: false,
            ice_face_busted: false,
            bond_triggered: false,
            syrup_triggered: false,
            unburden: false,
            protean_used: false,
            slow_start_turns: 0,
            charged: false,
            opportunist_boosts: [0; 7],
            opportunist_ready: false,
            move_last_turn_result: false,
            metronome_last_move: None,
            metronome_count: 0,
            mirror_herb_boosts: [0; 7],
            mirror_herb_ready: false,
        })
    }

    pub fn has_type(&self, t: TypeId) -> bool {
        self.types[0] == t || (self.has_second_type && self.types[1] == t)
    }

    pub fn ability_id<'a>(&self, dex: &'a Dex) -> &'a str {
        self.ability_idx
            .map(|i| dex.abilities[i].id.as_str())
            .unwrap_or("")
    }

    pub fn item_id<'a>(&self, dex: &'a Dex) -> &'a str {
        if self.item_consumed {
            return "";
        }
        self.item_idx
            .map(|i| dex.items[i].id.as_str())
            .unwrap_or("")
    }

    pub fn can_mega_evolve(
        &self,
        dex: &Dex,
        side_mega_used: bool,
        config: &RulesetConfig,
    ) -> Option<usize> {
        if side_mega_used || self.is_mega || self.fainted {
            return None;
        }
        if config.gimmick != crate::ruleset::GimmickRule::MegaOnly {
            return None;
        }
        let item_id = self.item_id(dex);
        if item_id.is_empty() {
            return None;
        }
        let sp_id = &dex.species[self.species_idx].id;
        dex.mega_table
            .get(&(sp_id.clone(), item_id.to_string()))
            .copied()
    }

    pub fn clear_volatiles_on_switch_out(&mut self) {
        self.ability_idx = self.base_ability_idx;
        self.boosts = [0; 7];
        self.protect_counter = 0;
        self.stall_turns = 0;
        self.protected = false;
        self.protect_kind = ProtectKind::None;
        self.enduring = false;
        self.focus_energy = false;
        self.cursed = false;
        self.trapped_by_move = false;
        self.throat_chop_turns = 0;
        self.heal_block_turns = 0;
        self.encore_turns = 0;
        self.encore_move_idx = None;
        self.disable_turns = 0;
        self.disable_move_idx = None;
        self.perish_turns = 0;
        self.destiny_bond = false;
        self.glaive_rush = false;
        self.chilly_reception_vol = false;
        self.must_recharge = false;
        self.locked_move_turns = 0;
        self.locked_move_slot = None;
        self.partially_trapped_turns = 0;
        self.partially_trapped_band = false;
        self.active_move_actions = 0;
        self.times_attacked = 0;
        self.damaged_by_foe_this_turn = false;
        self.hurt_this_turn = false;
        self.stats_raised_this_turn = false;
        self.stats_lowered_this_turn = false;
        self.move_last_turn_failed = false;
        self.gem_volatile = false;
        self.flinched = false;
        self.confusion_turns = 0;
        self.choice_locked_slot = None;
        self.substitute_hp = 0;
        self.flash_fire_boost = false;
        self.first_turn_active = false;
        self.active_turns = 0;
        self.moved_this_turn = false;
        self.last_move_idx = None;
        self.taunt_turns = 0;
        self.leech_seed = false;
        self.salt_cure = false;
        self.yawn_turns = 0;
        self.roost_grounded = false;
        self.toxic_counter = 0;
        self.unburden = false;
        self.protean_used = false;
        self.slow_start_turns = 0;
        self.charged = false;
        self.opportunist_boosts = [0; 7];
        self.opportunist_ready = false;
        self.move_last_turn_result = false;
        self.metronome_last_move = None;
        self.metronome_count = 0;
        self.mirror_herb_boosts = [0; 7];
        self.mirror_herb_ready = false;
        self.is_active = false;
    }

    pub fn to_preview_mon(&self, dex: &Dex, full_info: bool) -> PreviewMon {
        let sp = &dex.species[self.base_species_idx];
        if full_info {
            PreviewMon {
                mon_id: self.mon_id,
                species: sp.id.clone(),
                level: self.level,
                gender: self.gender.clone(),
                ability: self.base_ability_idx.map(|i| dex.abilities[i].id.clone()),
                item: self.item_idx.map(|i| dex.items[i].id.clone()),
                nature: Some(self.nature_id.clone()),
                sp: Some(self.sp),
                evs: None,
                ivs: None,
                tera_type: None,
                stats: Some(self.stats),
                moves: Some(
                    self.moves
                        .iter()
                        .map(|ms| dex.moves[ms.move_idx].id.clone())
                        .collect(),
                ),
            }
        } else {
            PreviewMon {
                mon_id: self.mon_id,
                species: sp.id.clone(),
                level: self.level,
                gender: self.gender.clone(),
                ability: None,
                item: None,
                nature: None,
                sp: None,
                evs: None,
                ivs: None,
                tera_type: None,
                stats: None,
                moves: None,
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
    for i in 0..6 {
        let b = base[i] as u32;
        let ev = evs_or_sp[i] as u32;
        let iv = ivs[i] as u32;
        if i == 0 {
            if b == 1 {
                out[0] = 1; // Shedinja
            } else {
                out[0] = match system {
                    StatSystem::ChampionsSp => (b + ev + 75) as u16,
                    StatSystem::MainlineEvIv => {
                        (((2 * b + iv + (ev / 4) + 100) * lv) / 100 + 10) as u16
                    }
                };
            }
        } else {
            let mut st = match system {
                StatSystem::ChampionsSp => b + ev + 20,
                StatSystem::MainlineEvIv => ((2 * b + iv + (ev / 4)) * lv) / 100 + 5,
            };
            if nature.plus == Some(i) {
                st = ((st * 110) & 0xFFFF) / 100;
            } else if nature.minus == Some(i) {
                st = ((st * 90) & 0xFFFF) / 100;
            }
            out[i] = st as u16;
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

#[derive(Clone, Debug)]
pub struct SideState {
    pub pokemon: Vec<PokemonState>,
    /// Live Showdown party order of brought `mon_id`s (index 0 = active in Singles).
    pub party_order: Vec<u8>,
    /// Active slot -> `mon_id` (`len == active_slots`).
    pub active: Vec<Option<u8>>,
    pub mega_used: bool,
    pub stealth_rock: bool,
    pub spikes: u8,
    pub toxic_spikes: u8,
    pub sticky_web: bool,
    pub reflect: u8,
    pub light_screen: u8,
    pub aurora_veil: u8,
    pub tailwind: u8,
    pub safeguard: u8,
    pub wish_turns: u8,
    pub wish_hp: u16,
    pub healing_wish: bool,
    pub pending_shed_tail_sub: u16,
    pub total_fainted: u8,
    pub pending_force_switch: bool,
}

impl SideState {
    pub fn new(pokemon: Vec<PokemonState>, active_slots: usize) -> Self {
        Self {
            pokemon,
            party_order: Vec::new(),
            active: vec![None; active_slots],
            mega_used: false,
            stealth_rock: false,
            spikes: 0,
            toxic_spikes: 0,
            sticky_web: false,
            reflect: 0,
            light_screen: 0,
            aurora_veil: 0,
            tailwind: 0,
            safeguard: 0,
            wish_turns: 0,
            wish_hp: 0,
            healing_wish: false,
            pending_shed_tail_sub: 0,
            total_fainted: 0,
            pending_force_switch: false,
        }
    }

    pub fn active_mon(&self, slot: usize) -> Option<&PokemonState> {
        let id = (*self.active.get(slot)?)? as usize;
        self.pokemon.get(id)
    }

    pub fn active_mon_mut(&mut self, slot: usize) -> Option<&mut PokemonState> {
        let id = (*self.active.get(slot)?)? as usize;
        self.pokemon.get_mut(id)
    }

    pub fn alive_brought_count(&self) -> usize {
        self.pokemon
            .iter()
            .filter(|p| p.brought && !p.fainted)
            .count()
    }

    pub fn bench_alive_mon_ids(&self) -> Vec<u8> {
        self.pokemon
            .iter()
            .filter(|p| p.brought && !p.fainted && !p.is_active)
            .map(|p| p.mon_id)
            .collect()
    }
}

#[derive(Clone, Debug, Default)]
pub struct FieldState {
    pub weather: Weather,
    pub weather_turns: u8,
    pub terrain: Terrain,
    pub terrain_turns: u8,
    pub trick_room: u8,
    pub gravity: u8,
    pub turn: u16,
}

#[derive(Clone, Debug)]
pub struct BattleState {
    pub phase: Phase,
    pub sides: [SideState; 2],
    pub field: FieldState,
    pub winner: Option<u8>,
    pub end_reason: Option<String>,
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
}
