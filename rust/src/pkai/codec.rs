//! Quantized action codecs and multi-mode Showdown choice translation for `PkAI v2.0`.

use super::event::{
    GimmickChoice, PkAIAction, TargetSlot, ACT_MEGA_MOVE_BASE, ACT_MOVE_BASE, ACT_NOOP,
    ACT_STRUGGLE, ACT_SWITCH_BASE, PREVIEW_ACTION_DIM,
};

/// Deterministic lexicographic mapping: preview action id `0..120` -> `[lead, back1, back2]`.
pub fn preview_index_to_order(index: usize) -> Option<[u8; 3]> {
    if index >= PREVIEW_ACTION_DIM {
        return None;
    }
    let mut k = 0usize;
    for lead in 0..6u8 {
        for b1 in 0..6u8 {
            if b1 == lead {
                continue;
            }
            for b2 in 0..6u8 {
                if b2 == lead || b2 == b1 {
                    continue;
                }
                if k == index {
                    return Some([lead, b1, b2]);
                }
                k += 1;
            }
        }
    }
    None
}

/// Inverse mapping: `[lead, back1, back2]` -> preview action id `0..120`.
pub fn order_to_preview_index(order: &[u8]) -> Option<usize> {
    if order.len() != 3 {
        return None;
    }
    let (lead, b1, b2) = (order[0], order[1], order[2]);
    if lead >= 6 || b1 >= 6 || b2 >= 6 || lead == b1 || lead == b2 || b1 == b2 {
        return None;
    }
    let mut k = 0usize;
    for l in 0..6u8 {
        for x in 0..6u8 {
            if x == l {
                continue;
            }
            for y in 0..6u8 {
                if y == l || y == x {
                    continue;
                }
                if l == lead && x == b1 && y == b2 {
                    return Some(k);
                }
                k += 1;
            }
        }
    }
    None
}

/// True if this preview index belongs to the canonical 60 unordered-back subset (`back1 < back2`).
pub fn is_canonical_preview_60(index: usize) -> bool {
    preview_index_to_order(index).is_some_and(|[_, b1, b2]| b1 < b2)
}

/// Decode quantized `singles_63` preview index `0..120` into canonical `PkAIAction::TeamSelect`.
pub fn decode_singles_preview_action(index: usize) -> Option<PkAIAction> {
    preview_index_to_order(index).map(|ord| PkAIAction::TeamSelect {
        order: ord.to_vec(),
    })
}

/// Decode quantized `singles_63` battle action index `0..16` into canonical `PkAIAction`.
/// Slots `4..=7` default to `GimmickChoice::Mega` (Champions); use `decode_singles_battle_action_with_gimmick`
/// for SV Tera formats.
pub fn decode_singles_battle_action(index: usize) -> Option<PkAIAction> {
    decode_singles_battle_action_with_gimmick(index, GimmickChoice::Mega)
}

pub fn decode_singles_battle_action_with_gimmick(
    index: usize,
    gimmick: GimmickChoice,
) -> Option<PkAIAction> {
    match index {
        0..=3 => Some(PkAIAction::Move {
            slot: 0,
            move_slot: index as u8,
            gimmick: GimmickChoice::None,
            target: TargetSlot::None,
        }),
        4..=7 => Some(PkAIAction::Move {
            slot: 0,
            move_slot: (index - ACT_MEGA_MOVE_BASE) as u8,
            gimmick,
            target: TargetSlot::None,
        }),
        8..=13 => Some(PkAIAction::Switch {
            slot: 0,
            to_mon: (index - ACT_SWITCH_BASE) as u8,
        }),
        ACT_STRUGGLE => Some(PkAIAction::Struggle { slot: 0 }),
        ACT_NOOP => Some(PkAIAction::Noop),
        _ => None,
    }
}

/// Encode canonical `PkAIAction` into quantized `singles_63` battle action index `0..16`.
pub fn encode_singles_battle_action(action: &PkAIAction) -> Option<usize> {
    match action {
        PkAIAction::Move {
            slot: 0,
            move_slot,
            gimmick,
            ..
        } if *move_slot < 4 => {
            if *gimmick != GimmickChoice::None {
                Some(ACT_MEGA_MOVE_BASE + *move_slot as usize)
            } else {
                Some(ACT_MOVE_BASE + *move_slot as usize)
            }
        }
        PkAIAction::Switch { slot: 0, to_mon } if *to_mon < 6 => {
            Some(ACT_SWITCH_BASE + *to_mon as usize)
        }
        PkAIAction::Struggle { slot: 0 } => Some(ACT_STRUGGLE),
        PkAIAction::Noop => Some(ACT_NOOP),
        _ => None,
    }
}

/// Translate any `PkAIAction` (Singles, Doubles `Joint`, Mega, Tera) into Pokémon Showdown choice text.
pub fn pkai_to_showdown_choice(action: &PkAIAction, party_order: &[u8]) -> Result<String, String> {
    match action {
        PkAIAction::TeamSelect { order } => {
            let digits: String = order.iter().map(|&m| (m + 1).to_string()).collect();
            Ok(format!("team {digits}"))
        }
        PkAIAction::Move {
            move_slot,
            gimmick,
            target,
            ..
        } => {
            let mut s = format!("move {}", move_slot + 1);
            match target {
                TargetSlot::None => {}
                TargetSlot::Opp0 => s.push_str(" +1"),
                TargetSlot::Opp1 => s.push_str(" +2"),
                TargetSlot::Ally0 => s.push_str(" -1"),
                TargetSlot::Ally1 => s.push_str(" -2"),
            }
            match gimmick {
                GimmickChoice::None => {}
                GimmickChoice::Mega => s.push_str(" mega"),
                GimmickChoice::Tera => s.push_str(" terastallize"),
                GimmickChoice::Dynamax => s.push_str(" dynamax"),
                GimmickChoice::Zmove => s.push_str(" zmove"),
            }
            Ok(s)
        }
        PkAIAction::Switch { to_mon, .. } | PkAIAction::Revive { to_mon, .. } => {
            let pos = party_order
                .iter()
                .position(|&m| m == *to_mon)
                .ok_or_else(|| format!("mon_id {to_mon} not in active party {party_order:?}"))?;
            Ok(format!("switch {}", pos + 1))
        }
        PkAIAction::Struggle { .. } => Ok("move 1".to_string()),
        PkAIAction::Noop => Ok("pass".to_string()),
        PkAIAction::Joint { slot_actions } => {
            let parts: Result<Vec<String>, String> = slot_actions
                .iter()
                .map(|a| pkai_to_showdown_choice(a, party_order))
                .collect();
            Ok(parts?.join(", "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::event::BATTLE_ACTION_DIM;

    #[test]
    fn preview_bijection_120_and_canonical_60() {
        let mut canonical_count = 0usize;
        for idx in 0..PREVIEW_ACTION_DIM {
            let order = preview_index_to_order(idx).unwrap();
            assert_eq!(order_to_preview_index(&order), Some(idx));
            if is_canonical_preview_60(idx) {
                canonical_count += 1;
            }
        }
        assert_eq!(canonical_count, 60);
    }

    #[test]
    fn battle_action_roundtrip() {
        for idx in 0..BATTLE_ACTION_DIM {
            let act = decode_singles_battle_action(idx).unwrap();
            assert_eq!(encode_singles_battle_action(&act), Some(idx));
        }
    }

    #[test]
    fn doubles_and_tera_showdown_formatting() {
        let party = [0, 1, 2, 3];
        let act = PkAIAction::Joint {
            slot_actions: vec![
                PkAIAction::Move {
                    slot: 0,
                    move_slot: 2,
                    gimmick: GimmickChoice::Tera,
                    target: TargetSlot::Opp1,
                },
                PkAIAction::Switch { slot: 1, to_mon: 3 },
            ],
        };
        assert_eq!(
            pkai_to_showdown_choice(&act, &party).unwrap(),
            "move 3 +2 terastallize, switch 4"
        );
    }
}
