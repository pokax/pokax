//! PkAI v2.0 Multi-Mode & Multi-Ruleset Protocol Schema.
//! Modeled after `Equim-chan/Mortal`'s `libriichi/src/mjai/event.rs` with serde
//! deserialization-time bound validation, multi-slot Doubles support, multi-gimmick
//! support (Mega + Tera), Illusion CTS safety, and private `Choice` records for offline RL.

use std::fmt;
use serde::{de, Deserialize, Deserializer, Serialize, Serializer};

use crate::ruleset::{RulesetSpec, StatusRuleset};

pub const PKAI_VERSION: &str = "2.0";

/// Total ordered 3-permutations P(6, 3) = 120 for 6-choose-3 Team Preview.
pub const PREVIEW_ACTION_DIM: usize = 120;
/// Quantized Battle action space for 6-choose-3 Singles:
/// 0..3 = move 0..3, 4..7 = move 0..3 + gimmick (Mega/Tera), 8..13 = switch to mon_id 0..5,
/// 14 = struggle, 15 = noop.
pub const BATTLE_ACTION_DIM: usize = 16;

pub const ACT_MOVE_BASE: usize = 0;
pub const ACT_MEGA_MOVE_BASE: usize = 4;
pub const ACT_SWITCH_BASE: usize = 8;
pub const ACT_STRUGGLE: usize = 14;
pub const ACT_NOOP: usize = 15;

// ---------------------------------------------------------------------------
// Deserialization-time range validation helpers (cf. Mortal's BoundedU8<MIN, MAX>)
// ---------------------------------------------------------------------------

fn de_bounded_u8<'de, D, const MIN: u8, const MAX: u8>(deserializer: D) -> Result<u8, D::Error>
where
    D: Deserializer<'de>,
{
    let v = u8::deserialize(deserializer)?;
    if (MIN..=MAX).contains(&v) {
        Ok(v)
    } else {
        Err(de::Error::custom(format!(
            "out-of-range u8 value {v}, expected {MIN}..={MAX}"
        )))
    }
}

fn de_bounded_i8<'de, D, const MIN: i8, const MAX: i8>(deserializer: D) -> Result<i8, D::Error>
where
    D: Deserializer<'de>,
{
    let v = i8::deserialize(deserializer)?;
    if (MIN..=MAX).contains(&v) {
        Ok(v)
    } else {
        Err(de::Error::custom(format!(
            "out-of-range i8 value {v}, expected {MIN}..={MAX}"
        )))
    }
}

fn de_side<'de, D: Deserializer<'de>>(d: D) -> Result<u8, D::Error> {
    de_bounded_u8::<D, 0, 1>(d)
}

fn de_slot<'de, D: Deserializer<'de>>(d: D) -> Result<u8, D::Error> {
    de_bounded_u8::<D, 0, 1>(d)
}

fn de_active_slots<'de, D: Deserializer<'de>>(d: D) -> Result<u8, D::Error> {
    de_bounded_u8::<D, 1, 2>(d)
}

fn de_mon_id<'de, D: Deserializer<'de>>(d: D) -> Result<u8, D::Error> {
    de_bounded_u8::<D, 0, 5>(d)
}

fn de_opt_mon_id<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u8>, D::Error> {
    match Option::<u8>::deserialize(d)? {
        None => Ok(None),
        Some(v) if v <= 5 => Ok(Some(v)),
        Some(v) => Err(de::Error::custom(format!("out-of-range mon_id {v}, expected 0..=5"))),
    }
}

fn de_move_slot<'de, D: Deserializer<'de>>(d: D) -> Result<u8, D::Error> {
    de_bounded_u8::<D, 0, 3>(d)
}

fn de_boost_delta<'de, D: Deserializer<'de>>(d: D) -> Result<i8, D::Error> {
    de_bounded_i8::<D, -6, 6>(d)
}

fn de_boost_array<'de, D: Deserializer<'de>>(d: D) -> Result<[i8; 7], D::Error> {
    let arr = <[i8; 7]>::deserialize(d)?;
    for &b in &arr {
        if !(-6..=6).contains(&b) {
            return Err(de::Error::custom(format!("out-of-range boost {b}, expected -6..=6")));
        }
    }
    Ok(arr)
}

fn de_opt_side<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u8>, D::Error> {
    match Option::<u8>::deserialize(d)? {
        None => Ok(None),
        Some(v) if v <= 1 => Ok(Some(v)),
        Some(v) => Err(de::Error::custom(format!("out-of-range winner side {v}, expected 0..=1"))),
    }
}

fn de_mon_id_vec<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    let vec = Vec::<u8>::deserialize(d)?;
    for &m in &vec {
        if m > 5 {
            return Err(de::Error::custom(format!("out-of-range mon_id {m}, expected 0..=5")));
        }
    }
    Ok(vec)
}

const fn default_one() -> u8 {
    1
}

const fn is_zero_u8(v: &u8) -> bool {
    *v == 0
}

// ---------------------------------------------------------------------------
// Core Protocol Enums & Multi-Mode Structs
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Viewer {
    P1,
    P2,
    Spectator,
    Omniscient,
}

impl Viewer {
    #[inline]
    pub const fn side_index(self) -> Option<usize> {
        match self {
            Self::P1 => Some(0),
            Self::P2 => Some(1),
            Self::Spectator | Self::Omniscient => None,
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "p1" => Ok(Self::P1),
            "p2" => Ok(Self::P2),
            "spectator" => Ok(Self::Spectator),
            "omniscient" => Ok(Self::Omniscient),
            _ => Err(format!("invalid viewer '{s}', expected p1|p2|spectator|omniscient")),
        }
    }
}

impl fmt::Display for Viewer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::P1 => write!(f, "p1"),
            Self::P2 => write!(f, "p2"),
            Self::Spectator => write!(f, "spectator"),
            Self::Omniscient => write!(f, "omniscient"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    #[default]
    TeamPreview = 0,
    Turn = 1,
    ForceSwitch = 2,
    Terminal = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TargetSlot {
    #[default]
    #[serde(rename = "none")]
    None,
    #[serde(rename = "opp_0")]
    Opp0,
    #[serde(rename = "opp_1")]
    Opp1,
    #[serde(rename = "ally_0")]
    Ally0,
    #[serde(rename = "ally_1")]
    Ally1,
}

impl TargetSlot {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "none" | "" => Ok(Self::None),
            "opp_0" => Ok(Self::Opp0),
            "opp_1" => Ok(Self::Opp1),
            "ally_0" => Ok(Self::Ally0),
            "ally_1" => Ok(Self::Ally1),
            _ => Err(format!("invalid target '{s}'")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GimmickChoice {
    #[default]
    None,
    Mega,
    Tera,
    Dynamax,
    Zmove,
}

impl GimmickChoice {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "none" | "" => Ok(Self::None),
            "mega" => Ok(Self::Mega),
            "tera" | "terastallize" => Ok(Self::Tera),
            "dynamax" => Ok(Self::Dynamax),
            "zmove" => Ok(Self::Zmove),
            _ => Err(format!("invalid gimmick '{s}'")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemState {
    #[default]
    Held,
    Consumed,
    Removed,
    Tricked,
    Restored,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetRef {
    #[serde(deserialize_with = "de_side")]
    pub side: u8,
    #[serde(default, deserialize_with = "de_slot")]
    pub slot: u8,
}

/// Per-active-slot legality & constraint metadata inside `PkAIEvent::Request` (works for 1 or 2 slots).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotRequest {
    #[serde(default, deserialize_with = "de_slot")]
    pub slot: u8,
    #[serde(default, deserialize_with = "de_opt_mon_id")]
    pub mon_id: Option<u8>,
    #[serde(default)]
    pub force_switch: bool,
    #[serde(default)]
    pub can_mega: bool,
    #[serde(default)]
    pub can_tera: bool,
    #[serde(default)]
    pub trapped: bool,
    /// 4-bit mask over move slots `0..3`.
    #[serde(default)]
    pub legal_move_mask: u8,
    #[serde(default)]
    pub can_struggle: bool,
    /// True when `Revival Blessing` requires choosing a fainted bench ally to revive.
    #[serde(default)]
    pub can_revive: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PkAIAction {
    TeamSelect {
        #[serde(deserialize_with = "de_mon_id_vec")]
        order: Vec<u8>,
    },
    Move {
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_move_slot")]
        move_slot: u8,
        #[serde(default)]
        gimmick: GimmickChoice,
        #[serde(default)]
        target: TargetSlot,
    },
    Switch {
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        to_mon: u8,
    },
    /// Choose a fainted party ally to revive (`Revival Blessing`).
    Revive {
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        to_mon: u8,
    },
    Struggle {
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
    },
    Noop,
    /// Simultaneous multi-slot action pair for Doubles (64 VGC / DOU).
    Joint {
        slot_actions: Vec<PkAIAction>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreviewMon {
    #[serde(deserialize_with = "de_mon_id")]
    pub mon_id: u8,
    pub species: String,
    pub level: u8,
    pub gender: String,
    #[serde(default)]
    pub ability: Option<String>,
    #[serde(default)]
    pub item: Option<String>,
    #[serde(default)]
    pub nature: Option<String>,
    /// Champions Stat Points (0..=32 per stat, total <= 66).
    #[serde(default)]
    pub sp: Option<[u8; 6]>,
    /// Mainline EVs (0..=252 per stat, total <= 510).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evs: Option<[u8; 6]>,
    /// Mainline IVs (0..=31 per stat).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ivs: Option<[u8; 6]>,
    /// Mainline SV Tera Type (hidden under CTS, revealed under OTS).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tera_type: Option<String>,
    #[serde(default)]
    pub stats: Option<[u16; 6]>,
    #[serde(default)]
    pub moves: Option<Vec<String>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PkAIEvent {
    StartBattle {
        pkai_version: String,
        format_id: String,
        game_type: String,
        #[serde(deserialize_with = "de_active_slots")]
        active_slots: u8,
        team_size: u8,
        bring_size: u8,
        open_team_sheets: bool,
        #[serde(default)]
        ruleset: RulesetSpec,
        viewer: Viewer,
        #[serde(default)]
        seed: Option<String>,
    },
    TeamPreview {
        #[serde(deserialize_with = "de_side")]
        own_side: u8,
        own_team: Vec<PreviewMon>,
        opp_team: Vec<PreviewMon>,
    },
    Request {
        turn: u16,
        phase: Phase,
        #[serde(deserialize_with = "de_side")]
        actor: u8,
        needs_action: bool,
        #[serde(default = "default_one", deserialize_with = "de_active_slots")]
        active_slots: u8,
        /// Per-slot legality & gimmick flags (length 1 in Singles, 2 in Doubles).
        #[serde(default)]
        slot_requests: Vec<SlotRequest>,
        /// 6-bit mask over stable bench `mon_id 0..5` that are legal switch targets.
        #[serde(default)]
        legal_switch_mask: u8,
        /// 6-bit mask over fainted `mon_id 0..5` that are legal `Revive` targets (`Revival Blessing`).
        #[serde(default, skip_serializing_if = "is_zero_u8")]
        legal_revive_mask: u8,
        #[serde(default, deserialize_with = "de_mon_id_vec")]
        active_mon_ids: Vec<u8>,
        #[serde(default, deserialize_with = "de_mon_id_vec")]
        brought_mon_ids: Vec<u8>,
        #[serde(default)]
        legal_actions: Vec<PkAIAction>,
        /// Private post-Mega / post-FormeChange exact stat updates for `actor`'s own party
        /// (`(mon_id, [hp, atk, def, spa, spd, spe])`). Empty on normal turns.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        own_stats: Vec<(u8, [u16; 6])>,
    },
    /// Ground-truth action committed by `actor`. Emitted ONLY to `viewer == actor` and `omniscient`!
    /// Enables 100% lossless Behavioral Cloning & deterministic replay even when a move is cancelled
    /// by faint, flinch, sleep, freeze, or paralysis.
    Choice {
        #[serde(deserialize_with = "de_side")]
        actor: u8,
        action: PkAIAction,
    },
    Turn {
        turn: u16,
    },
    Switch {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        species: String,
        hp_num: u16,
        hp_den: u16,
        #[serde(default)]
        status: String,
        #[serde(default)]
        reason: String,
    },
    /// Illusion break (Zoroark / Zoroark-Hisui): re-binds active `slot` to `true_mon_id`.
    Replace {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        true_mon_id: u8,
        species: String,
        hp_num: u16,
        hp_den: u16,
        #[serde(default)]
        status: String,
    },
    /// Doubles positional swap (`Ally Switch`).
    SwapPositions {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(deserialize_with = "de_slot")]
        slot_a: u8,
        #[serde(deserialize_with = "de_slot")]
        slot_b: u8,
    },
    Mega {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        new_species: String,
        item: String,
    },
    /// Mainline SV Terastallization.
    Terastallize {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        tera_type: String,
    },
    /// Non-Mega forme changes (Battle Bond, Disguise, Palafin-Hero, Transform, Aegislash).
    FormeChange {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        new_species: String,
        #[serde(default)]
        permanent: bool,
    },
    /// Dynamic typing changes (Protean, Libero, Color Change, Soak, Burn Up).
    TypeChange {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        types: Vec<String>,
    },
    /// Dynamic ability changes (Skill Swap, Trace, Mummy, Entrainment).
    AbilityChange {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        ability: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        old_ability: Option<String>,
    },
    /// Dynamic moveset replacement (`Transform`, `Imposter`, `Mimic`, `Sketch`).
    /// Each entry is `(move_id, current_pp)`.
    MoveSetChange {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        moves: Vec<(String, u8)>,
    },
    /// Move declaration supporting single-target, ally-target, and Doubles spread moves.
    /// Per-target misses/immunities/blocks are emitted via atomic `Miss`/`Immune`/`Activate` events.
    Move {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        #[serde(rename = "move")]
        move_id: String,
        #[serde(default)]
        targets: Vec<TargetRef>,
        #[serde(default)]
        spread: bool,
        #[serde(default)]
        failed: bool,
    },
    /// Atomic per-target miss (essential for multi-target spread moves in Doubles).
    Miss {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        #[serde(deserialize_with = "de_side")]
        target_side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        target_slot: u8,
        #[serde(rename = "move")]
        move_id: String,
    },
    /// Atomic per-target immunity (type or ability).
    Immune {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        #[serde(default)]
        reason: String,
    },
    /// Atomic effect activation (`protect`, `substitute`, `focussash`, `sturdy`, `commander`, etc.).
    Activate {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        effect: String,
    },
    Damage {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        hp_num: u16,
        hp_den: u16,
        #[serde(default)]
        source: String,
        #[serde(default)]
        crit: bool,
        #[serde(default)]
        effectiveness: i8,
    },
    Heal {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        hp_num: u16,
        hp_den: u16,
        #[serde(default)]
        source: String,
    },
    Status {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        status: String,
        #[serde(default)]
        source: String,
    },
    CureStatus {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        status: String,
        #[serde(default)]
        source: String,
    },
    Cant {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        reason: String,
    },
    Boost {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        stat: String,
        #[serde(deserialize_with = "de_boost_delta")]
        delta: i8,
    },
    /// Absolute stat stage overwrite (`Haze`, `Clear Smog`, `Belly Drum`, `Heart Swap`, `Topsy-Turvy`).
    SetBoosts {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        #[serde(deserialize_with = "de_boost_array")]
        boosts: [i8; 7],
        #[serde(default)]
        source: String,
    },
    Weather {
        weather: String,
        #[serde(default)]
        source: String,
    },
    Terrain {
        terrain: String,
        #[serde(default)]
        source: String,
    },
    FieldEffect {
        effect: String,
        active: bool,
    },
    SideCondition {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        condition: String,
        layers: u8,
    },
    /// Per-slot delayed condition (`Wish`, `Future Sight`, `Healing Wish`, `Lunar Dance`).
    SlotCondition {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        condition: String,
        active: bool,
    },
    Volatile {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        volatile: String,
        active: bool,
    },
    RevealAbility {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        ability: String,
    },
    RevealItem {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        item: String,
        #[serde(default)]
        state: ItemState,
    },
    /// Direct PP delta (`Spite`, `Eerie Spell`, `Pressure`, `Leppa Berry`).
    PpChange {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        #[serde(rename = "move")]
        move_id: String,
        delta: i8,
    },
    /// Revival Blessing.
    Revive {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        hp_num: u16,
        hp_den: u16,
    },
    Faint {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
    },
    EndBattle {
        #[serde(default, deserialize_with = "de_opt_side")]
        winner: Option<u8>,
        turns: u16,
        #[serde(default)]
        reason: String,
    },
}

/// Optional inference / evaluation telemetry attached to an event (modeled after Mortal's `EventExt`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Metadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub q_values: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chosen_action: Option<PkAIAction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask_bits: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_greedy: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_time_ns: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EventExt {
    #[serde(flatten)]
    pub event: PkAIEvent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<Metadata>,
}

impl EventExt {
    pub const fn no_meta(event: PkAIEvent) -> Self {
        Self { event, meta: None }
    }
}

impl From<PkAIEvent> for EventExt {
    fn from(event: PkAIEvent) -> Self {
        Self::no_meta(event)
    }
}

/// Event wrapper supporting live bot `can_act` gating (cf. Mortal's `EventWithCanAct`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EventWithCanAct {
    #[serde(flatten)]
    pub event: PkAIEvent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub can_act: Option<bool>,
}

/// Multi-mode legality summary returned by `Tracker::update` (cf. Mortal's `ActionCandidate`).
/// Supports both fast 63 Singles bitmasks AND multi-slot Doubles (`slot_requests` + `legal_switch_mask`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionCandidate {
    pub phase: Phase,
    pub turn: u16,
    pub active_slots: u8,
    pub bring_size: u8,
    pub needs_action: bool,
    pub can_mega: bool,
    pub can_tera: bool,
    pub trapped: bool,
    /// Per-slot legality (length 1 in Singles, 2 in Doubles).
    pub slot_requests: Vec<SlotRequest>,
    /// 6-bit mask over stable bench `mon_id 0..5` that can be switched in.
    pub legal_switch_mask: u8,
    /// 6-bit mask over fainted `mon_id 0..5` that can be revived (`Revival Blessing`).
    #[serde(default)]
    pub legal_revive_mask: u8,
    /// Fast bitmask over 120 `singles_63` preview actions.
    #[serde(serialize_with = "ser_u128_hex", deserialize_with = "de_u128_hex")]
    pub preview_mask_bits: u128,
    /// Fast bitmask over 16 `singles_63` battle actions.
    pub battle_mask_bits: u16,
}

fn ser_u128_hex<S: Serializer>(v: &u128, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_str(&format!("{v:030x}"))
}

fn de_u128_hex<'de, D: Deserializer<'de>>(d: D) -> Result<u128, D::Error> {
    let s = String::deserialize(d)?;
    u128::from_str_radix(&s, 16).map_err(de::Error::custom)
}

impl ActionCandidate {
    #[inline]
    pub const fn can_act(&self) -> bool {
        self.needs_action && !matches!(self.phase, Phase::Terminal)
    }

    #[inline]
    pub fn can_move(&self) -> bool {
        if self.active_slots <= 1 {
            (self.battle_mask_bits & 0x00FF) != 0
        } else {
            self.slot_requests
                .iter()
                .any(|sr| sr.legal_move_mask != 0 || sr.can_struggle)
        }
    }

    #[inline]
    pub const fn can_switch(&self) -> bool {
        self.legal_switch_mask != 0 || (self.battle_mask_bits & 0x3F00) != 0
    }

    #[inline]
    pub const fn is_legal_preview(&self, idx: usize) -> bool {
        idx < PREVIEW_ACTION_DIM && ((self.preview_mask_bits >> idx) & 1) != 0
    }

    #[inline]
    pub const fn is_legal_battle(&self, idx: usize) -> bool {
        idx < BATTLE_ACTION_DIM && ((self.battle_mask_bits >> idx) & 1) != 0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_state(
        phase: Phase,
        turn: u16,
        active_slots: u8,
        bring_size: u8,
        needs_action: bool,
        slot_requests: Vec<SlotRequest>,
        legal_switch_mask: u8,
        preview_mask: &[bool; PREVIEW_ACTION_DIM],
        battle_mask: &[bool; BATTLE_ACTION_DIM],
    ) -> Self {
        let mut pbits: u128 = 0;
        for (i, &ok) in preview_mask.iter().enumerate() {
            if ok {
                pbits |= 1u128 << i;
            }
        }
        let mut bbits: u16 = 0;
        for (i, &ok) in battle_mask.iter().enumerate() {
            if ok {
                bbits |= 1u16 << i;
            }
        }
        let can_mega = slot_requests.iter().any(|s| s.can_mega);
        let can_tera = slot_requests.iter().any(|s| s.can_tera);
        let trapped = slot_requests.first().is_some_and(|s| s.trapped);
        Self {
            phase,
            turn,
            active_slots,
            bring_size,
            needs_action,
            can_mega,
            can_tera,
            trapped,
            slot_requests,
            legal_switch_mask,
            legal_revive_mask: 0,
            preview_mask_bits: pbits,
            battle_mask_bits: bbits,
        }
    }

    pub fn with_revive_mask(mut self, legal_revive_mask: u8) -> Self {
        self.legal_revive_mask = legal_revive_mask;
        self
    }

    /// Strict multi-mode reaction validator (validates both Singles AND Doubles `Joint` actions,
    /// including joint constraints like forbidding double-Mega or duplicate bench switch targets!).
    pub fn validate_action(&self, action: &PkAIAction) -> Result<(), String> {
        if !self.needs_action {
            return match action {
                PkAIAction::Noop => Ok(()),
                other => Err(format!("side does not need action, expected Noop, got {other:?}")),
            };
        }
        match self.phase {
            Phase::Terminal => Err("battle has already terminated".to_string()),
            Phase::TeamPreview => match action {
                PkAIAction::TeamSelect { order } => {
                    let expected = self.bring_size.max(1) as usize;
                    if order.len() != expected {
                        return Err(format!(
                            "team_select length {} != bring_size {expected}",
                            order.len()
                        ));
                    }
                    let mut seen = [false; 6];
                    for &m in order {
                        if m >= 6 || seen[m as usize] {
                            return Err(format!("invalid or duplicate mon_id {m} in {order:?}"));
                        }
                        seen[m as usize] = true;
                    }
                    if self.active_slots == 1 && expected == 3 {
                        let idx = crate::pkai::order_to_preview_index(order)
                            .ok_or_else(|| format!("invalid team_select order {order:?}"))?;
                        if !self.is_legal_preview(idx) {
                            return Err(format!("team_select order {order:?} (idx={idx}) is illegal"));
                        }
                    }
                    Ok(())
                }
                other => Err(format!("expected team_select in TeamPreview, got {other:?}")),
            },
            Phase::Turn | Phase::ForceSwitch => {
                if self.active_slots <= 1 {
                    if let PkAIAction::Revive { slot: 0, to_mon } = action {
                        let can_rev = self.slot_requests.first().is_some_and(|s| s.can_revive);
                        if can_rev && *to_mon < 6 && (self.legal_revive_mask & (1u8 << *to_mon)) != 0
                        {
                            return Ok(());
                        }
                        return Err(format!(
                            "revive mon_id {to_mon} is illegal (can_revive={can_rev}, revive_mask=0x{:02x})",
                            self.legal_revive_mask
                        ));
                    }
                    let idx = crate::pkai::encode_singles_battle_action(action)
                        .ok_or_else(|| format!("invalid singles action {action:?}"))?;
                    if self.is_legal_battle(idx) {
                        Ok(())
                    } else {
                        Err(format!(
                            "action {action:?} (idx={idx}) is illegal in phase {:?} (mask=0x{:04x})",
                            self.phase, self.battle_mask_bits
                        ))
                    }
                } else {
                    self.validate_doubles_joint(action)
                }
            }
        }
    }

    fn validate_doubles_joint(&self, action: &PkAIAction) -> Result<(), String> {
        let slot_actions = match action {
            PkAIAction::Joint { slot_actions } => slot_actions,
            other => {
                return Err(format!(
                    "doubles format (active_slots={}) requires Joint action, got {other:?}",
                    self.active_slots
                ))
            }
        };
        if slot_actions.len() != self.active_slots as usize {
            return Err(format!(
                "Joint action len {} != active_slots {}",
                slot_actions.len(),
                self.active_slots
            ));
        }
        let mut used_mega = false;
        let mut used_tera = false;
        let mut used_switch_targets: u8 = 0;

        for (slot_i, act) in slot_actions.iter().enumerate() {
            let sr = self
                .slot_requests
                .get(slot_i)
                .ok_or_else(|| format!("missing slot_request for slot {slot_i}"))?;
            match act {
                PkAIAction::Noop => {
                    if self.phase == Phase::ForceSwitch && sr.force_switch {
                        return Err(format!("slot {slot_i} requires a forced switch, got Noop"));
                    }
                    if self.phase == Phase::Turn && sr.mon_id.is_some() {
                        return Err(format!("active slot {slot_i} cannot Noop during Turn"));
                    }
                }
                PkAIAction::Move {
                    move_slot, gimmick, ..
                } => {
                    if self.phase != Phase::Turn || sr.mon_id.is_none() {
                        return Err(format!("slot {slot_i} cannot use Move in phase {:?}", self.phase));
                    }
                    if (sr.legal_move_mask & (1u8 << move_slot)) == 0 {
                        return Err(format!("slot {slot_i} move_slot {move_slot} is illegal"));
                    }
                    match gimmick {
                        GimmickChoice::Mega => {
                            if !sr.can_mega {
                                return Err(format!("slot {slot_i} cannot Mega Evolve"));
                            }
                            if used_mega {
                                return Err("cannot Mega Evolve two slots in the same turn".to_string());
                            }
                            used_mega = true;
                        }
                        GimmickChoice::Tera => {
                            if !sr.can_tera {
                                return Err(format!("slot {slot_i} cannot Terastallize"));
                            }
                            if used_tera {
                                return Err("cannot Terastallize two slots in the same turn".to_string());
                            }
                            used_tera = true;
                        }
                        _ => {}
                    }
                }
                PkAIAction::Struggle { .. } => {
                    if self.phase != Phase::Turn || !sr.can_struggle {
                        return Err(format!("slot {slot_i} cannot Struggle"));
                    }
                }
                PkAIAction::Switch { to_mon, .. } => {
                    if self.phase == Phase::Turn && sr.trapped {
                        return Err(format!("slot {slot_i} is trapped and cannot switch"));
                    }
                    let bit = 1u8 << *to_mon;
                    if (self.legal_switch_mask & bit) == 0 {
                        return Err(format!("mon_id {to_mon} is not a legal switch target"));
                    }
                    if (used_switch_targets & bit) != 0 {
                        return Err(format!(
                            "cannot switch two active slots to the same bench mon_id {to_mon}"
                        ));
                    }
                    used_switch_targets |= bit;
                }
                PkAIAction::Revive { to_mon, .. } => {
                    if !sr.can_revive {
                        return Err(format!("slot {slot_i} cannot revive"));
                    }
                    let bit = 1u8 << *to_mon;
                    if (self.legal_revive_mask & bit) == 0 {
                        return Err(format!("mon_id {to_mon} is not a legal revive target"));
                    }
                }
                other => {
                    return Err(format!("invalid nested slot action for slot {slot_i}: {other:?}"))
                }
            }
        }
        Ok(())
    }
}

/// Convert exact HP to public Showdown percentage (`0..=100 / 100`).
/// Matches `sim/pokemon.js:63-76`:
/// - Pokémon Champions (`StatusRuleset::Champions`): `Math.floor(100 * hp / maxhp) || 1`
/// - Mainline Gen 7-9 (`StatusRuleset::Gen9Mainline`): `Math.ceil(100 * hp / maxhp)` clamped to `99`
#[inline]
pub fn public_hp_fraction_for_ruleset(
    hp: u16,
    max_hp: u16,
    status_ruleset: StatusRuleset,
) -> (u16, u16) {
    if hp == 0 || max_hp == 0 {
        return (0, 100);
    }
    if hp >= max_hp {
        return (100, 100);
    }
    let pct = match status_ruleset {
        StatusRuleset::Champions => ((hp as u32 * 100) / max_hp as u32).max(1).min(99) as u16,
        StatusRuleset::Gen9Mainline => {
            ((hp as u32 * 100 + max_hp as u32 - 1) / max_hp as u32).clamp(1, 99) as u16
        }
    };
    (pct, 100)
}

/// Convert exact HP to Pokémon Champions public Showdown percentage (`Math.floor(100 * hp / maxhp) || 1`).
#[inline]
pub fn public_hp_fraction(hp: u16, max_hp: u16) -> (u16, u16) {
    public_hp_fraction_for_ruleset(hp, max_hp, StatusRuleset::Champions)
}

/// Filter an event for a specific viewer so hidden HP is never leaked to opponents/spectators.
pub fn filter_event_for_viewer(ev: &PkAIEvent, viewer: Viewer) -> PkAIEvent {
    filter_event_for_viewer_with_ruleset(ev, viewer, StatusRuleset::Champions)
}

/// Ruleset-aware viewer event filter (`Champions` floor vs `Gen9Mainline` ceil HP rounding).
pub fn filter_event_for_viewer_with_ruleset(
    ev: &PkAIEvent,
    viewer: Viewer,
    status_ruleset: StatusRuleset,
) -> PkAIEvent {
    let viewer_side = viewer.side_index();
    let is_omniscient = viewer == Viewer::Omniscient;
    let mask_hp = |side: u8, hp_num: u16, hp_den: u16| -> (u16, u16) {
        if is_omniscient || viewer_side == Some(side as usize) {
            (hp_num, hp_den)
        } else {
            public_hp_fraction_for_ruleset(hp_num, hp_den, status_ruleset)
        }
    };
    match ev {
        PkAIEvent::Switch {
            side,
            slot,
            mon_id,
            species,
            hp_num,
            hp_den,
            status,
            reason,
        } => {
            let (hn, hd) = mask_hp(*side, *hp_num, *hp_den);
            PkAIEvent::Switch {
                side: *side,
                slot: *slot,
                mon_id: *mon_id,
                species: species.clone(),
                hp_num: hn,
                hp_den: hd,
                status: status.clone(),
                reason: reason.clone(),
            }
        }
        PkAIEvent::Replace {
            side,
            slot,
            true_mon_id,
            species,
            hp_num,
            hp_den,
            status,
        } => {
            let (hn, hd) = mask_hp(*side, *hp_num, *hp_den);
            PkAIEvent::Replace {
                side: *side,
                slot: *slot,
                true_mon_id: *true_mon_id,
                species: species.clone(),
                hp_num: hn,
                hp_den: hd,
                status: status.clone(),
            }
        }
        PkAIEvent::Damage {
            side,
            slot,
            mon_id,
            hp_num,
            hp_den,
            source,
            crit,
            effectiveness,
        } => {
            let (hn, hd) = mask_hp(*side, *hp_num, *hp_den);
            PkAIEvent::Damage {
                side: *side,
                slot: *slot,
                mon_id: *mon_id,
                hp_num: hn,
                hp_den: hd,
                source: source.clone(),
                crit: *crit,
                effectiveness: *effectiveness,
            }
        }
        PkAIEvent::Heal {
            side,
            slot,
            mon_id,
            hp_num,
            hp_den,
            source,
        } => {
            let (hn, hd) = mask_hp(*side, *hp_num, *hp_den);
            PkAIEvent::Heal {
                side: *side,
                slot: *slot,
                mon_id: *mon_id,
                hp_num: hn,
                hp_den: hd,
                source: source.clone(),
            }
        }
        PkAIEvent::Revive {
            side,
            mon_id,
            hp_num,
            hp_den,
        } => {
            let (hn, hd) = mask_hp(*side, *hp_num, *hp_den);
            PkAIEvent::Revive {
                side: *side,
                mon_id: *mon_id,
                hp_num: hn,
                hp_den: hd,
            }
        }
        other => other.clone(),
    }
}

/// Rust-native CTS viewer-isolation auditor (zero hidden-info leakage verification).
pub fn validate_viewer_isolation(events: &[PkAIEvent], viewer: Viewer) -> Vec<String> {
    let mut violations = Vec::new();
    if viewer == Viewer::Omniscient {
        return violations;
    }
    let own_side = viewer.side_index().map(|s| s as u8);
    let mut ots = false;

    for (i, ev) in events.iter().enumerate() {
        match ev {
            PkAIEvent::StartBattle {
                open_team_sheets,
                seed,
                ..
            } => {
                ots = *open_team_sheets;
                if seed.is_some() {
                    violations.push(format!("event[{i}] start_battle leaked RNG seed to viewer={viewer}"));
                }
            }
            PkAIEvent::TeamPreview { opp_team, .. } if !ots => {
                for mon in opp_team {
                    if mon.ability.is_some() {
                        violations.push(format!("event[{i}] team_preview leaked opp ability under CTS"));
                    }
                    if mon.item.is_some() {
                        violations.push(format!("event[{i}] team_preview leaked opp item under CTS"));
                    }
                    if mon.nature.is_some() {
                        violations.push(format!("event[{i}] team_preview leaked opp nature under CTS"));
                    }
                    if mon.sp.is_some() {
                        violations.push(format!("event[{i}] team_preview leaked opp sp under CTS"));
                    }
                    if mon.evs.is_some() {
                        violations.push(format!("event[{i}] team_preview leaked opp evs under CTS"));
                    }
                    if mon.ivs.is_some() {
                        violations.push(format!("event[{i}] team_preview leaked opp ivs under CTS"));
                    }
                    if mon.tera_type.is_some() {
                        violations.push(format!("event[{i}] team_preview leaked opp tera_type under CTS"));
                    }
                    if mon.stats.is_some() {
                        violations.push(format!("event[{i}] team_preview leaked opp stats under CTS"));
                    }
                    if mon.moves.is_some() {
                        violations.push(format!("event[{i}] team_preview leaked opp moves under CTS"));
                    }
                }
            }
            PkAIEvent::Choice { actor, .. } => {
                if own_side != Some(*actor) {
                    violations.push(format!(
                        "event[{i}] choice leaked private decision of actor={actor} to viewer={viewer}"
                    ));
                }
            }
            PkAIEvent::Switch { side, hp_den, .. }
            | PkAIEvent::Replace { side, hp_den, .. }
            | PkAIEvent::Damage { side, hp_den, .. }
            | PkAIEvent::Heal { side, hp_den, .. }
            | PkAIEvent::Revive { side, hp_den, .. } => {
                if own_side != Some(*side) && *hp_den != 100 && *hp_den != 0 {
                    violations.push(format!(
                        "event[{i}] leaked exact opp max_hp={hp_den} (expected 100)"
                    ));
                }
            }
            _ => {}
        }
    }
    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_consistency_v2_singles_doubles_and_sv_events() {
        let lines = [
            r#"{"type":"turn","turn":1}"#,
            r#"{"type":"switch","side":0,"slot":1,"mon_id":2,"species":"latios","hp_num":157,"hp_den":157,"status":"","reason":"lead"}"#,
            r#"{"type":"replace","side":1,"slot":0,"true_mon_id":4,"species":"zoroarkhisui","hp_num":100,"hp_den":100,"status":""}"#,
            r#"{"type":"swap_positions","side":0,"slot_a":0,"slot_b":1}"#,
            r#"{"type":"mega","side":0,"slot":0,"mon_id":0,"new_species":"charizardmegay","item":"charizarditey"}"#,
            r#"{"type":"terastallize","side":1,"slot":1,"mon_id":3,"tera_type":"Fairy"}"#,
            r#"{"type":"forme_change","side":0,"slot":0,"mon_id":1,"new_species":"palafinhero","permanent":true}"#,
            r#"{"type":"type_change","side":0,"slot":0,"mon_id":1,"types":["Fire"]}"#,
            r#"{"type":"ability_change","side":1,"slot":0,"mon_id":2,"ability":"intimidate","old_ability":"levitate"}"#,
            r#"{"type":"move_set_change","side":0,"slot":0,"mon_id":1,"moves":[["earthquake",5],["protect",5]]}"#,
            r#"{"type":"move","side":0,"slot":0,"mon_id":0,"move":"heatwave","targets":[{"side":1,"slot":0},{"side":1,"slot":1}],"spread":true,"failed":false}"#,
            r#"{"type":"miss","side":0,"slot":0,"mon_id":0,"target_side":1,"target_slot":1,"move":"heatwave"}"#,
            r#"{"type":"immune","side":1,"slot":0,"mon_id":2,"reason":"flashfire"}"#,
            r#"{"type":"activate","side":1,"slot":1,"mon_id":3,"effect":"protect"}"#,
            r#"{"type":"set_boosts","side":1,"slot":0,"mon_id":2,"boosts":[0,0,0,0,0,0,0],"source":"haze"}"#,
            r#"{"type":"slot_condition","side":0,"slot":0,"condition":"wish","active":true}"#,
            r#"{"type":"reveal_item","side":1,"slot":0,"mon_id":2,"item":"focussash","state":"consumed"}"#,
            r#"{"type":"pp_change","side":1,"slot":0,"mon_id":2,"move":"protect","delta":-4}"#,
            r#"{"type":"revive","side":0,"mon_id":5,"hp_num":78,"hp_den":156}"#,
            r#"{"type":"choice","actor":0,"action":{"type":"joint","slot_actions":[{"type":"move","slot":0,"move_slot":0,"gimmick":"mega","target":"opp_0"},{"type":"switch","slot":1,"to_mon":4}]}}"#,
            r#"{"type":"end_battle","winner":0,"turns":9,"reason":"ko"}"#,
        ];
        for line in lines {
            let expected: serde_json::Value = serde_json::from_str(line).unwrap();
            let ev: PkAIEvent = serde_json::from_str(line).unwrap();
            let actual = serde_json::to_value(&ev).unwrap();
            assert_eq!(expected, actual, "roundtrip mismatch for {line}");
        }
    }

    #[test]
    fn bound_check_rejects_invalid_indices() {
        assert!(serde_json::from_value::<PkAIEvent>(json!({"type":"faint","side":2,"slot":0,"mon_id":0})).is_err());
        assert!(serde_json::from_value::<PkAIEvent>(json!({"type":"faint","side":0,"slot":2,"mon_id":0})).is_err());
        assert!(serde_json::from_value::<PkAIEvent>(json!({"type":"faint","side":0,"slot":0,"mon_id":6})).is_err());
        assert!(serde_json::from_value::<PkAIAction>(json!({"type":"move","slot":0,"move_slot":4})).is_err());
        assert!(serde_json::from_value::<PkAIEvent>(json!({"type":"boost","side":0,"slot":0,"mon_id":0,"stat":"atk","delta":7})).is_err());
        assert!(serde_json::from_value::<PkAIEvent>(json!({"type":"set_boosts","side":0,"slot":0,"mon_id":0,"boosts":[7,0,0,0,0,0,0],"source":"bad"})).is_err());
        assert!(serde_json::from_value::<PkAIEvent>(json!({"type":"end_battle","winner":2,"turns":5,"reason":"ko"})).is_err());
    }

    #[test]
    fn doubles_joint_candidate_enforces_no_double_mega_or_duplicate_switch() {
        let cand = ActionCandidate {
            phase: Phase::Turn,
            turn: 1,
            active_slots: 2,
            bring_size: 4,
            needs_action: true,
            can_mega: true,
            can_tera: false,
            trapped: false,
            slot_requests: vec![
                SlotRequest {
                    slot: 0,
                    mon_id: Some(0),
                    can_mega: true,
                    legal_move_mask: 0b1111,
                    ..Default::default()
                },
                SlotRequest {
                    slot: 1,
                    mon_id: Some(1),
                    can_mega: true,
                    legal_move_mask: 0b1111,
                    ..Default::default()
                },
            ],
            legal_switch_mask: (1 << 2) | (1 << 3),
            legal_revive_mask: 0,
            preview_mask_bits: 0,
            battle_mask_bits: 0,
        };

        // Valid: slot 0 Mega + move, slot 1 switches to mon 2
        let ok = PkAIAction::Joint {
            slot_actions: vec![
                PkAIAction::Move {
                    slot: 0,
                    move_slot: 0,
                    gimmick: GimmickChoice::Mega,
                    target: TargetSlot::Opp0,
                },
                PkAIAction::Switch { slot: 1, to_mon: 2 },
            ],
        };
        assert!(cand.validate_action(&ok).is_ok());

        // Invalid: both slots Mega in the same turn
        let double_mega = PkAIAction::Joint {
            slot_actions: vec![
                PkAIAction::Move {
                    slot: 0,
                    move_slot: 0,
                    gimmick: GimmickChoice::Mega,
                    target: TargetSlot::Opp0,
                },
                PkAIAction::Move {
                    slot: 1,
                    move_slot: 1,
                    gimmick: GimmickChoice::Mega,
                    target: TargetSlot::Opp1,
                },
            ],
        };
        assert!(cand.validate_action(&double_mega).is_err());

        // Invalid: both slots switch to the same bench mon_id=2
        let dup_sw = PkAIAction::Joint {
            slot_actions: vec![
                PkAIAction::Switch { slot: 0, to_mon: 2 },
                PkAIAction::Switch { slot: 1, to_mon: 2 },
            ],
        };
        assert!(cand.validate_action(&dup_sw).is_err());
    }

    #[test]
    fn viewer_isolation_blocks_opponent_choice_leak() {
        let evs = vec![PkAIEvent::Choice {
            actor: 1,
            action: PkAIAction::Noop,
        }];
        assert!(!validate_viewer_isolation(&evs, Viewer::P1).is_empty());
        assert!(validate_viewer_isolation(&evs, Viewer::P2).is_empty());
        assert!(validate_viewer_isolation(&evs, Viewer::Omniscient).is_empty());
    }

    #[test]
    fn champions_public_hp_matches_showdown_floor_formula() {
        assert_eq!(public_hp_fraction(0, 200), (0, 100));
        assert_eq!(public_hp_fraction(1, 200), (1, 100));
        assert_eq!(public_hp_fraction(99, 200), (49, 100));
        assert_eq!(public_hp_fraction(100, 200), (50, 100));
        assert_eq!(public_hp_fraction(199, 200), (99, 100));
        assert_eq!(public_hp_fraction(200, 200), (100, 100));
        // Mainline Gen 9 uses ceil clamped to 99
        assert_eq!(
            public_hp_fraction_for_ruleset(99, 200, StatusRuleset::Gen9Mainline),
            (50, 100)
        );
        assert_eq!(
            public_hp_fraction_for_ruleset(199, 200, StatusRuleset::Gen9Mainline),
            (99, 100)
        );
    }

    #[test]
    fn revive_action_validation_and_roundtrip() {
        let cand = ActionCandidate {
            phase: Phase::ForceSwitch,
            turn: 4,
            active_slots: 1,
            bring_size: 3,
            needs_action: true,
            slot_requests: vec![SlotRequest {
                slot: 0,
                mon_id: Some(0),
                force_switch: true,
                can_revive: true,
                ..Default::default()
            }],
            legal_revive_mask: 1 << 2,
            ..Default::default()
        };
        let ok = PkAIAction::Revive { slot: 0, to_mon: 2 };
        let bad = PkAIAction::Revive { slot: 0, to_mon: 1 };
        assert!(cand.validate_action(&ok).is_ok());
        assert!(cand.validate_action(&bad).is_err());
        let json_str = serde_json::to_string(&ok).unwrap();
        let parsed: PkAIAction = serde_json::from_str(&json_str).unwrap();
        assert_eq!(ok, parsed);
    }
}
