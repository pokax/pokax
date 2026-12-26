//! PkAI v1.0 strongly-typed event & action schema with serde deserialization-time bound checks,
//! directly modeled after `Equim-chan/Mortal`'s `libriichi/src/mjai/event.rs`.

use std::fmt;
use serde::{de, Deserialize, Deserializer, Serialize, Serializer};

pub const PKAI_VERSION: &str = "1.0";

/// Total ordered 3-permutations P(6, 3) = 120 for 6-choose-3 Team Preview.
pub const PREVIEW_ACTION_DIM: usize = 120;
/// Quantized Battle action space for 6-choose-3 Singles:
/// 0..3 = move 0..3, 4..7 = move 0..3 + mega, 8..13 = switch to mon_id 0..5, 14 = struggle, 15 = noop.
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

fn de_mon_id<'de, D: Deserializer<'de>>(d: D) -> Result<u8, D::Error> {
    de_bounded_u8::<D, 0, 5>(d)
}

fn de_move_slot<'de, D: Deserializer<'de>>(d: D) -> Result<u8, D::Error> {
    de_bounded_u8::<D, 0, 3>(d)
}

fn de_boost_delta<'de, D: Deserializer<'de>>(d: D) -> Result<i8, D::Error> {
    de_bounded_i8::<D, -6, 6>(d)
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

// ---------------------------------------------------------------------------
// Core Protocol Enums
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
#[serde(rename_all = "snake_case")]
pub enum TargetSlot {
    #[default]
    None,
    Opp0,
    Opp1,
    Ally0,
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
        mega: bool,
        #[serde(default)]
        target: TargetSlot,
    },
    Switch {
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
    #[serde(default)]
    pub sp: Option<[u8; 6]>,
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
        active_slots: u8,
        team_size: u8,
        bring_size: u8,
        open_team_sheets: bool,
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
        #[serde(default)]
        can_mega: bool,
        #[serde(default)]
        trapped: bool,
        #[serde(default, deserialize_with = "de_mon_id_vec")]
        active_mon_ids: Vec<u8>,
        #[serde(default, deserialize_with = "de_mon_id_vec")]
        brought_mon_ids: Vec<u8>,
        #[serde(default)]
        legal_actions: Vec<PkAIAction>,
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
    Move {
        #[serde(deserialize_with = "de_side")]
        side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        slot: u8,
        #[serde(deserialize_with = "de_mon_id")]
        mon_id: u8,
        #[serde(rename = "move")]
        move_id: String,
        #[serde(deserialize_with = "de_side")]
        target_side: u8,
        #[serde(default, deserialize_with = "de_slot")]
        target_slot: u8,
        #[serde(default)]
        miss: bool,
        #[serde(default)]
        failed: bool,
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
        consumed: bool,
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

/// Bitmask summary of legal actions returned by `Tracker::update` (cf. Mortal's `ActionCandidate`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionCandidate {
    pub phase: Phase,
    pub turn: u16,
    pub needs_action: bool,
    pub can_mega: bool,
    pub trapped: bool,
    /// Bitmask over 120 preview actions (`bit i` set iff preview action `i` is legal).
    #[serde(serialize_with = "ser_u128_hex", deserialize_with = "de_u128_hex")]
    pub preview_mask_bits: u128,
    /// Bitmask over 16 singles battle actions (`bit i` set iff battle action `i` is legal).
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
    pub const fn can_move(&self) -> bool {
        (self.battle_mask_bits & 0x00FF) != 0
    }

    #[inline]
    pub const fn can_switch(&self) -> bool {
        (self.battle_mask_bits & 0x3F00) != 0
    }

    #[inline]
    pub const fn is_legal_preview(&self, idx: usize) -> bool {
        idx < PREVIEW_ACTION_DIM && ((self.preview_mask_bits >> idx) & 1) != 0
    }

    #[inline]
    pub const fn is_legal_battle(&self, idx: usize) -> bool {
        idx < BATTLE_ACTION_DIM && ((self.battle_mask_bits >> idx) & 1) != 0
    }

    pub fn from_masks(
        phase: Phase,
        turn: u16,
        needs_action: bool,
        can_mega: bool,
        trapped: bool,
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
        Self {
            phase,
            turn,
            needs_action,
            can_mega,
            trapped,
            preview_mask_bits: pbits,
            battle_mask_bits: bbits,
        }
    }

    /// Strict Rust reaction validator (cf. Mortal's `PlayerState::validate_reaction`).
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
                    let idx = crate::pkai::order_to_preview_index(order)
                        .ok_or_else(|| format!("invalid team_select order {order:?}"))?;
                    if self.is_legal_preview(idx) {
                        Ok(())
                    } else {
                        Err(format!("team_select order {order:?} (idx={idx}) is illegal"))
                    }
                }
                other => Err(format!("expected team_select in TeamPreview, got {other:?}")),
            },
            Phase::Turn | Phase::ForceSwitch => {
                let idx = crate::pkai::encode_singles_battle_action(action)
                    .ok_or_else(|| format!("invalid battle action {action:?}"))?;
                if self.is_legal_battle(idx) {
                    Ok(())
                } else {
                    Err(format!(
                        "action {action:?} (idx={idx}) is illegal in phase {:?} (mask=0x{:04x})",
                        self.phase, self.battle_mask_bits
                    ))
                }
            }
        }
    }
}

/// Convert exact HP to public Showdown percentage (0..=100 out of 100).
#[inline]
pub fn public_hp_fraction(hp: u16, max_hp: u16) -> (u16, u16) {
    if hp == 0 || max_hp == 0 {
        return (0, 100);
    }
    if hp >= max_hp {
        return (100, 100);
    }
    let pct = ((hp as u32 * 100 + (max_hp as u32 / 2)) / max_hp as u32).clamp(1, 99) as u16;
    (pct, 100)
}

/// Filter an event for a specific viewer so hidden HP is never leaked to opponents/spectators.
pub fn filter_event_for_viewer(ev: &PkAIEvent, viewer: Viewer) -> PkAIEvent {
    let viewer_side = viewer.side_index();
    let is_omniscient = viewer == Viewer::Omniscient;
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
            let (hn, hd) = if is_omniscient || viewer_side == Some(*side as usize) {
                (*hp_num, *hp_den)
            } else {
                public_hp_fraction(*hp_num, *hp_den)
            };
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
            let (hn, hd) = if is_omniscient || viewer_side == Some(*side as usize) {
                (*hp_num, *hp_den)
            } else {
                public_hp_fraction(*hp_num, *hp_den)
            };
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
            let (hn, hd) = if is_omniscient || viewer_side == Some(*side as usize) {
                (*hp_num, *hp_den)
            } else {
                public_hp_fraction(*hp_num, *hp_den)
            };
            PkAIEvent::Heal {
                side: *side,
                slot: *slot,
                mon_id: *mon_id,
                hp_num: hn,
                hp_den: hd,
                source: source.clone(),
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
                    if mon.stats.is_some() {
                        violations.push(format!("event[{i}] team_preview leaked opp stats under CTS"));
                    }
                    if mon.moves.is_some() {
                        violations.push(format!("event[{i}] team_preview leaked opp moves under CTS"));
                    }
                }
            }
            PkAIEvent::Switch { side, hp_den, .. }
            | PkAIEvent::Damage { side, hp_den, .. }
            | PkAIEvent::Heal { side, hp_den, .. } => {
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
    fn json_consistency_roundtrip() {
        let lines = [
            r#"{"type":"turn","turn":1}"#,
            r#"{"type":"switch","side":0,"slot":0,"mon_id":2,"species":"latios","hp_num":157,"hp_den":157,"status":"","reason":"lead"}"#,
            r#"{"type":"mega","side":0,"slot":0,"mon_id":0,"new_species":"charizardmegay","item":"charizarditey"}"#,
            r#"{"type":"move","side":0,"slot":0,"mon_id":0,"move":"flamethrower","target_side":1,"target_slot":0,"miss":false,"failed":false}"#,
            r#"{"type":"damage","side":1,"slot":0,"mon_id":3,"hp_num":42,"hp_den":100,"source":"move","crit":false,"effectiveness":1}"#,
            r#"{"type":"boost","side":1,"slot":0,"mon_id":3,"stat":"atk","delta":2}"#,
            r#"{"type":"weather","weather":"sun","source":"drought"}"#,
            r#"{"type":"faint","side":1,"slot":0,"mon_id":3}"#,
            r#"{"type":"end_battle","winner":0,"turns":9,"reason":"ko"}"#,
        ];
        for line in lines {
            let expected: serde_json::Value = serde_json::from_str(line).unwrap();
            let ev: PkAIEvent = serde_json::from_str(line).unwrap();
            let actual = serde_json::to_value(&ev).unwrap();
            assert_eq!(expected, actual);
        }
    }

    #[test]
    fn bound_check_rejects_invalid_indices() {
        // Invalid side (2 > 1)
        let bad_side = json!({"type":"faint","side":2,"slot":0,"mon_id":0});
        assert!(serde_json::from_value::<PkAIEvent>(bad_side).is_err());

        // Invalid mon_id (6 > 5)
        let bad_mon = json!({"type":"faint","side":0,"slot":0,"mon_id":6});
        assert!(serde_json::from_value::<PkAIEvent>(bad_mon).is_err());

        // Invalid move_slot (4 > 3)
        let bad_move = json!({"type":"move","slot":0,"move_slot":4,"mega":false,"target":"none"});
        assert!(serde_json::from_value::<PkAIAction>(bad_move).is_err());

        // Invalid boost delta (7 > 6)
        let bad_boost = json!({"type":"boost","side":0,"slot":0,"mon_id":0,"stat":"atk","delta":7});
        assert!(serde_json::from_value::<PkAIEvent>(bad_boost).is_err());

        // Invalid winner (2 > 1)
        let bad_winner = json!({"type":"end_battle","winner":2,"turns":5,"reason":"ko"});
        assert!(serde_json::from_value::<PkAIEvent>(bad_winner).is_err());
    }
}
