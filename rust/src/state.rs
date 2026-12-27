//! Pure battle state structures (decoupled from rulesets; ready for 1-slot Singles and 2-slot Doubles).
//!
//! `PokemonState` contains ZERO heap allocations (`Copy`-friendly inline move array, `Gender` enum,
//! static canonical nature ID, move index tracking) so hot battle loops never hit the allocator.

use crate::dex::{Dex, NatureData, TypeId};
use crate::pkai::{Gender, MonId, Phase, PreviewMon};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum SemiInvuln {
    #[default]
    None = 0,
    Sky = 1,         // Fly / Bounce
    Underground = 2, // Dig
    Underwater = 3,  // Dive
    Phantom = 4,     // Phantom Force
}

/// Canonical static nature ID lookup (zero heap allocation).
pub fn canonical_nature_id(name: &str) -> &'static str {
    match name {
        "hardy" | "Hardy" => "hardy",
        "lonely" | "Lonely" => "lonely",
        "brave" | "Brave" => "brave",
        "adamant" | "Adamant" => "adamant",
        "naughty" | "Naughty" => "naughty",
        "bold" | "Bold" => "bold",
        "docile" | "Docile" => "docile",
        "relaxed" | "Relaxed" => "relaxed",
        "impish" | "Impish" => "impish",
        "lax" | "Lax" => "lax",
        "timid" | "Timid" => "timid",
        "hasty" | "Hasty" => "hasty",
        "serious" | "Serious" => "serious",
        "jolly" | "Jolly" => "jolly",
        "naive" | "Naive" => "naive",
        "modest" | "Modest" => "modest",
        "mild" | "Mild" => "mild",
        "quiet" | "Quiet" => "quiet",
        "bashful" | "Bashful" => "bashful",
        "rash" | "Rash" => "rash",
        "calm" | "Calm" => "calm",
        "gentle" | "Gentle" => "gentle",
        "sassy" | "Sassy" => "sassy",
        "careful" | "Careful" => "careful",
        "quirky" | "Quirky" => "quirky",
        _ => "serious",
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MoveSlot {
    pub move_idx: u16,
    pub pp: u8,
    pub max_pp: u8,
    pub disabled: bool,
}

impl MoveSlot {
    #[inline]
    pub fn index(&self) -> usize {
        usize::from(self.move_idx)
    }
}

/// Pure, zero-allocation battle Pokémon entity state (decoupled from ruleset formulas).
#[derive(Clone, Copy, Debug)]
pub struct PokemonState {
    pub mon_id: u8, // Fixed 0..5 index throughout the entire battle
    pub species_idx: usize,
    pub base_species_idx: usize,
    pub types: [TypeId; 2],
    pub has_second_type: bool,
    pub added_type: Option<TypeId>,
    pub level: u8,
    pub gender: Gender,
    pub sp: [u8; 6],
    pub ivs: [u8; 6],
    pub nature_id: &'static str,
    pub nature: NatureData,
    pub stats: [u16; 6],      // hp, atk, def, spa, spd, spe
    pub orig_stats: [u16; 6], // pre-split/swap/trick stats restored on switch-out
    /// Exact Showdown `pokemon.baseStoredStats` reported in `|request|`: updated on permanent/battle
    /// `setSpecies` (`Mega`, `Aegislash`, `Palafin-Hero`, `Eiscue`), NEVER on `Transform`, `Power Trick`,
    /// `Power Split`, `Guard Split`, or `Speed Swap`.
    pub base_stats: [u16; 6],
    pub hp: u16,
    pub max_hp: u16,
    pub status: Status,
    pub status_turns: u8,
    pub toxic_counter: u8,
    pub ability_idx: Option<usize>,
    pub base_ability_idx: Option<usize>,
    pub item_idx: Option<usize>,
    pub item_consumed: bool,
    pub last_item_idx: Option<usize>,
    pub used_item_this_turn: bool,
    pub ate_berry: bool,
    pub cud_chew_berry: Option<usize>,
    pub cud_chew_counter: u8,
    pub ripen_berry_weaken: bool,
    pub moves: [MoveSlot; 4],
    pub num_moves: u8,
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
    /// True only when switched in mid-battle (NOT Team Preview leads); cleared at end of turn (`Payback`).
    pub newly_switched: bool,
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
    pub metronome_last_move: Option<usize>,
    pub metronome_count: u8,
    pub mirror_herb_boosts: [i8; 7],
    pub mirror_herb_ready: bool,
    pub attracted: bool,
    pub gastro_acid: bool,
    pub transformed: bool,
    pub illusion_mon_id: Option<u8>,
    pub hero_transformed: bool,
    pub hero_message_displayed: bool,
    pub emergency_exit_pending: bool,
    // Stage 3 move-specific Copy volatiles
    pub move_used_mask: u8,
    pub last_move_used_type: Option<TypeId>,
    pub aqua_ring: bool,
    pub ingrain: bool,
    pub magnet_rise_turns: u8,
    pub smack_down: bool,
    pub no_retreat: bool,
    pub octolock: bool,
    pub syrup_bomb_turns: u8,
    pub torment: bool,
    pub imprison: bool,
    pub minimize: bool,
    pub lock_on_turns: u8,
    pub lock_on_target: Option<u8>,
    pub stockpile_layers: u8,
    pub stockpile_def: i8,
    pub stockpile_spd: i8,
    pub power_trick: bool,
    pub electrify: bool,
    pub ally_switch_counter: u16,
    pub ally_switch_turns: u8,
    pub uproar_turns: u8,
    pub round_boosted: bool,
    pub two_turn_move_idx: Option<usize>,
    pub two_turn_turns: u8,
    pub semi_invuln: SemiInvuln,
    pub focus_punch_state: u8,
    pub beak_blast_charging: bool,
    pub counter_kind: u8,
    pub counter_damage: u16,
    pub last_damaged_this_turn: u16,
}

/// Pure ruleset-independent initializer bundle for constructing a `PokemonState`.
pub struct PokemonInit {
    pub mon_id: u8,
    pub species_idx: usize,
    pub types: [TypeId; 2],
    pub has_second_type: bool,
    pub level: u8,
    pub gender: Gender,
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

impl PokemonState {
    pub fn from_init(init: PokemonInit) -> Self {
        Self {
            mon_id: init.mon_id,
            species_idx: init.species_idx,
            base_species_idx: init.species_idx,
            types: init.types,
            has_second_type: init.has_second_type,
            added_type: None,
            level: init.level,
            gender: init.gender,
            sp: init.sp,
            ivs: init.ivs,
            nature_id: init.nature_id,
            nature: init.nature,
            stats: init.stats,
            orig_stats: init.stats,
            base_stats: init.stats,
            hp: init.stats[0],
            max_hp: init.stats[0],
            status: Status::None,
            status_turns: 0,
            toxic_counter: 0,
            ability_idx: init.ability_idx,
            base_ability_idx: init.ability_idx,
            item_idx: init.item_idx,
            item_consumed: false,
            last_item_idx: None,
            used_item_this_turn: false,
            ate_berry: false,
            cud_chew_berry: None,
            cud_chew_counter: 0,
            ripen_berry_weaken: false,
            moves: init.moves,
            num_moves: init.num_moves,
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
            newly_switched: false,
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
            attracted: false,
            gastro_acid: false,
            transformed: false,
            illusion_mon_id: None,
            hero_transformed: false,
            hero_message_displayed: false,
            emergency_exit_pending: false,
            move_used_mask: 0,
            last_move_used_type: None,
            aqua_ring: false,
            ingrain: false,
            magnet_rise_turns: 0,
            smack_down: false,
            no_retreat: false,
            octolock: false,
            syrup_bomb_turns: 0,
            torment: false,
            imprison: false,
            minimize: false,
            lock_on_turns: 0,
            lock_on_target: None,
            stockpile_layers: 0,
            stockpile_def: 0,
            stockpile_spd: 0,
            power_trick: false,
            electrify: false,
            ally_switch_counter: 0,
            ally_switch_turns: 0,
            uproar_turns: 0,
            round_boosted: false,
            two_turn_move_idx: None,
            two_turn_turns: 0,
            semi_invuln: SemiInvuln::None,
            focus_punch_state: 0,
            beak_blast_charging: false,
            counter_kind: 0,
            counter_damage: 0,
            last_damaged_this_turn: 0,
        }
    }

    #[inline]
    pub fn moves_slice(&self) -> &[MoveSlot] {
        &self.moves[..self.num_moves as usize]
    }

    #[inline]
    pub fn moves_slice_mut(&mut self) -> &mut [MoveSlot] {
        &mut self.moves[..self.num_moves as usize]
    }

    #[inline]
    pub fn has_type(&self, t: TypeId) -> bool {
        self.types[0] == t
            || (self.has_second_type && self.types[1] == t)
            || self.added_type == Some(t)
    }

    #[inline]
    pub fn ability_id<'a>(&self, dex: &'a Dex) -> &'a str {
        self.ability_idx
            .map(|i| dex.abilities[i].id.as_str())
            .unwrap_or("")
    }

    #[inline]
    pub fn item_id<'a>(&self, dex: &'a Dex) -> &'a str {
        if self.item_consumed {
            return "";
        }
        self.item_idx
            .map(|i| dex.items[i].id.as_str())
            .unwrap_or("")
    }

    #[inline]
    pub fn active_item_idx(&self) -> Option<usize> {
        if self.item_consumed {
            None
        } else {
            self.item_idx
        }
    }

    fn clear_volatiles_on_switch_out(&mut self) {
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
        self.newly_switched = false;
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
        self.attracted = false;
        self.gastro_acid = false;
        self.cud_chew_berry = None;
        self.cud_chew_counter = 0;
        self.ripen_berry_weaken = false;
        self.illusion_mon_id = None;
        self.emergency_exit_pending = false;
        self.added_type = None;
        self.move_used_mask = 0;
        self.last_move_used_type = None;
        self.aqua_ring = false;
        self.ingrain = false;
        self.magnet_rise_turns = 0;
        self.smack_down = false;
        self.no_retreat = false;
        self.octolock = false;
        self.syrup_bomb_turns = 0;
        self.torment = false;
        self.imprison = false;
        self.minimize = false;
        self.lock_on_turns = 0;
        self.lock_on_target = None;
        self.stockpile_layers = 0;
        self.stockpile_def = 0;
        self.stockpile_spd = 0;
        self.power_trick = false;
        self.stats[1..6].copy_from_slice(&self.orig_stats[1..6]);
        self.electrify = false;
        self.ally_switch_counter = 0;
        self.ally_switch_turns = 0;
        self.uproar_turns = 0;
        self.round_boosted = false;
        self.two_turn_move_idx = None;
        self.two_turn_turns = 0;
        self.semi_invuln = SemiInvuln::None;
        self.focus_punch_state = 0;
        self.beak_blast_charging = false;
        self.counter_kind = 0;
        self.counter_damage = 0;
        self.last_damaged_this_turn = 0;
        self.is_active = false;
    }

    pub fn to_preview_mon(&self, dex: &Dex, full_info: bool) -> PreviewMon {
        let sp = &dex.species[self.base_species_idx];
        // Exact Showdown `sim/pokemon.ts:279`: `Greninja-Bond` and `Rockruff-Dusk`
        // display their base species (`greninja` / `rockruff`) in `|poke|` and `|request|` details.
        let public_sp = match sp.id.as_str() {
            "greninjabond" => "greninja".to_string(),
            "rockruffdusk" => "rockruff".to_string(),
            _ => sp.id.clone(),
        };
        let mid = MonId::new(self.mon_id).unwrap_or_default();
        let mut pm = PreviewMon::public(mid, public_sp, self.level, self.gender);
        if full_info {
            pm.ability = self.base_ability_idx.map(|i| dex.abilities[i].id.clone());
            pm.item = self.item_idx.map(|i| dex.items[i].id.clone());
            pm.nature = Some(self.nature_id.to_string());
            pm.sp = Some(self.sp);
            pm.stats = Some(self.stats);
            pm.moves = Some(
                self.moves_slice()
                    .iter()
                    .map(|ms| dex.moves[ms.index()].id.clone())
                    .collect(),
            );
            pm.move_max_pp = Some(self.moves_slice().iter().map(|ms| ms.max_pp).collect());
        }
        pm
    }
}

/// Singles has one active per side. Transform ends before the replacement
/// enters, so no benched Pokémon needs its own backup of four moves.
#[derive(Clone, Debug)]
pub(crate) struct TransformSnapshot {
    mon_id: u8,
    species_idx: usize,
    types: [TypeId; 2],
    has_second_type: bool,
    stats: [u16; 6],
    moves: [MoveSlot; 4],
    num_moves: u8,
}

#[derive(Clone, Debug)]
pub struct SideState {
    pub(crate) transform_snapshot: Option<TransformSnapshot>,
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
    pub quick_guard: bool,
    pub wide_guard: bool,
    pub revival_blessing_pending: bool,
    pub pending_baton_pass: bool,
    pub future_sight_turns: u8,
    pub future_sight_source_side: u8,
    pub future_sight_source_mon: u8,
}

impl SideState {
    pub(crate) fn start_transform(&mut self, mon_id: u8) {
        let mon = &mut self.pokemon[mon_id as usize];
        debug_assert!(!mon.transformed && self.transform_snapshot.is_none());
        self.transform_snapshot = Some(TransformSnapshot {
            mon_id,
            species_idx: mon.species_idx,
            types: mon.types,
            has_second_type: mon.has_second_type,
            stats: mon.stats,
            moves: mon.moves,
            num_moves: mon.num_moves,
        });
        mon.transformed = true;
    }

    pub(crate) fn revert_transform(&mut self, mon_id: u8) {
        let mon = &mut self.pokemon[mon_id as usize];
        if !mon.transformed {
            return;
        }
        let old = self
            .transform_snapshot
            .take()
            .expect("missing Transform snapshot");
        assert_eq!(old.mon_id, mon_id);
        mon.transformed = false;
        mon.species_idx = old.species_idx;
        mon.types = old.types;
        mon.has_second_type = old.has_second_type;
        mon.stats = old.stats;
        mon.moves = old.moves;
        mon.num_moves = old.num_moves;
    }

    pub fn clear_volatiles_on_switch_out(&mut self, mon_id: u8) {
        self.pokemon[mon_id as usize].clear_volatiles_on_switch_out();
        self.revert_transform(mon_id);
    }

    pub fn new(pokemon: Vec<PokemonState>, active_slots: usize) -> Self {
        Self {
            transform_snapshot: None,
            pokemon,
            party_order: Vec::with_capacity(6),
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
            quick_guard: false,
            wide_guard: false,
            revival_blessing_pending: false,
            pending_baton_pass: false,
            future_sight_turns: 0,
            future_sight_source_side: 0,
            future_sight_source_mon: 0,
        }
    }

    #[inline]
    pub fn active_mon(&self, slot: usize) -> Option<&PokemonState> {
        let id = (*self.active.get(slot)?)? as usize;
        self.pokemon.get(id)
    }

    #[inline]
    pub fn active_mon_mut(&mut self, slot: usize) -> Option<&mut PokemonState> {
        let id = (*self.active.get(slot)?)? as usize;
        self.pokemon.get_mut(id)
    }

    #[inline]
    pub fn alive_brought_count(&self) -> usize {
        self.pokemon
            .iter()
            .filter(|p| p.brought && !p.fainted)
            .count()
    }

    #[inline]
    pub fn has_bench_alive(&self) -> bool {
        self.pokemon
            .iter()
            .any(|p| p.brought && !p.fainted && !p.is_active)
    }

    #[inline]
    pub fn is_bench_alive(&self, mon_id: u8) -> bool {
        self.pokemon
            .get(mon_id as usize)
            .is_some_and(|p| p.brought && !p.fainted && !p.is_active)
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
    pub magic_room: u8,
    pub wonder_room: u8,
    pub wonder_room_seen_move: bool,
    pub fairy_lock: u8,
    pub last_battle_move_idx: Option<usize>,
    pub turn: u16,
}

#[derive(Clone, Debug)]
pub struct BattleState {
    pub phase: Phase,
    pub sides: [SideState; 2],
    pub field: FieldState,
    pub winner: Option<u8>,
    pub end_reason: Option<&'static str>,
    /// Tracks the last side whose Pokémon fainted (Gen 9 / Champions double-KO rule:
    /// when both sides reach 0 alive, the side that fainted LAST wins!).
    pub last_fainted_side: Option<u8>,
}
