//! Native Rust Pokémon Showdown Protocol <-> PkAI v2.0 bidirectional translator.
//! Supports BOTH Singles (`active_slots = 1`) and Doubles (`active_slots = 2`, `p1a`/`p1b`/`p2a`/`p2b`),
//! Champions Mega + SV Terastallization, Illusion `|replace|`, `|swap|`, and multi-target spread moves.

use std::collections::HashMap;

use crate::dex::{to_id, Dex};
use crate::pkai::{
    decode_singles_battle_action_with_gimmick, decode_singles_preview_action,
    pkai_to_showdown_choice, ActionCandidate, GimmickChoice, ItemState, Phase, PkAIAction,
    PkAIEvent, PreviewMon, SlotRequest, TargetRef, TargetSlot, Viewer, PKAI_VERSION,
};
use crate::ruleset::{GimmickRule, RulesetSpec};
use crate::tracker::Tracker;

fn parse_hp_status(raw: &str) -> (u16, u16, String) {
    let raw = raw.trim();
    if raw.starts_with("0 fnt") || raw == "0" {
        return (0, 100, String::new());
    }
    let mut parts = raw.split_whitespace();
    let hp_part = parts.next().unwrap_or("0/100");
    let status = parts.next().unwrap_or("").to_string();
    if let Some((n_s, d_s)) = hp_part.split_once('/') {
        let n = n_s.parse::<u16>().unwrap_or(0);
        let d = d_s.parse::<u16>().unwrap_or(100);
        (n, d, status)
    } else {
        let n = hp_part.parse::<u16>().unwrap_or(0);
        (n, 100, status)
    }
}

fn parse_details(details: &str) -> (String, u8, String) {
    let mut iter = details.split(',').map(str::trim);
    let species = to_id(iter.next().unwrap_or(""));
    let mut level = 50u8;
    let mut gender = "N".to_string();
    for p in iter {
        if let Some(rest) = p.strip_prefix('L') {
            if let Ok(lv) = rest.parse::<u8>() {
                level = lv;
            }
        } else if p == "M" || p == "F" {
            gender = p.to_string();
        }
    }
    (species, level, gender)
}

/// Parse Showdown ident `"p1a: Charizard"` / `"p2b: Heatran"` -> `(side, slot, norm_ident)`.
fn parse_ident(ident: &str) -> (u8, u8, String) {
    let trimmed = ident.trim();
    let side = if trimmed.starts_with("p1") { 0u8 } else { 1u8 };
    let slot = if trimmed.len() >= 3 && trimmed.as_bytes()[2] == b'b' {
        1u8
    } else {
        0u8
    };
    let norm = match trimmed.split_once(':') {
        Some((_, rest)) => format!("p{}:{}", side + 1, rest),
        None => trimmed.to_string(),
    };
    (side, slot, norm)
}

#[derive(Clone, Debug)]
struct PreviewMeta {
    mon_id: u8,
    species: String,
    level: u8,
    gender: String,
}

/// Stateful Showdown protocol -> viewer-isolated PkAI v2.0 translator (Singles & Doubles).
#[derive(Clone, Debug)]
pub struct ShowdownAdapter {
    pub viewer_side: u8,
    pub viewer: Viewer,
    pub format_id: String,
    pub active_slots: u8,
    pub open_team_sheets: bool,
    pub bring_size: u8,
    pub ruleset: RulesetSpec,
    pub turn: u16,
    started: bool,
    preview_emitted: bool,
    preview_species: [Vec<String>; 2],
    preview_meta: [Vec<PreviewMeta>; 2],
    ident_to_mon: HashMap<(u8, String), u8>,
    pub own_party_order: Vec<u8>,
    active_mon_id: [[Option<u8>; 2]; 2],
}

impl ShowdownAdapter {
    pub fn new(
        viewer_side: u8,
        format_id: impl Into<String>,
        open_team_sheets: bool,
        bring_size: u8,
        active_slots: u8,
        ruleset: RulesetSpec,
    ) -> Result<Self, String> {
        if viewer_side > 1 {
            return Err(format!("viewer_side must be 0 or 1, got {viewer_side}"));
        }
        if active_slots == 0 || active_slots > 2 {
            return Err(format!("active_slots must be 1 or 2, got {active_slots}"));
        }
        Ok(Self {
            viewer_side,
            viewer: if viewer_side == 0 { Viewer::P1 } else { Viewer::P2 },
            format_id: format_id.into(),
            active_slots,
            open_team_sheets,
            bring_size,
            ruleset,
            turn: 0,
            started: false,
            preview_emitted: false,
            preview_species: [Vec::new(), Vec::new()],
            preview_meta: [Vec::new(), Vec::new()],
            ident_to_mon: HashMap::new(),
            own_party_order: Vec::new(),
            active_mon_id: [[None; 2]; 2],
        })
    }

    fn resolve_mon_id(&mut self, side: u8, ident: &str, species: &str) -> u8 {
        let key = (side, ident.to_string());
        if let Some(&mid) = self.ident_to_mon.get(&key) {
            return mid;
        }
        let s = side as usize;
        let used: Vec<u8> = self
            .ident_to_mon
            .iter()
            .filter_map(|((ks, _), &m)| if *ks == side { Some(m) } else { None })
            .collect();
        for (mid, sp) in self.preview_species[s].iter().enumerate() {
            let mid_u8 = mid as u8;
            if !used.contains(&mid_u8) && (sp == species || species.starts_with(sp)) {
                self.ident_to_mon.insert(key, mid_u8);
                return mid_u8;
            }
        }
        for (mid, sp) in self.preview_species[s].iter().enumerate() {
            if sp == species || species.starts_with(sp) {
                let mid_u8 = mid as u8;
                self.ident_to_mon.insert(key, mid_u8);
                return mid_u8;
            }
        }
        let mid_u8 = (self.preview_species[s].len().min(5)) as u8;
        if self.preview_species[s].len() < 6 {
            self.preview_species[s].push(species.to_string());
        }
        self.ident_to_mon.insert(key, mid_u8);
        mid_u8
    }

    /// Translate Showdown protocol lines + optional `|request|` JSON into `PkAIEvent`s (v2.0).
    pub fn parse_protocol(
        &mut self,
        log_lines: &[String],
        request_json: Option<&str>,
    ) -> Result<Vec<PkAIEvent>, String> {
        let req_val: Option<serde_json::Value> = match request_json {
            Some(s) if !s.trim().is_empty() => Some(
                serde_json::from_str(s)
                    .map_err(|e| format!("invalid Showdown request JSON: {e}"))?,
            ),
            _ => None,
        };

        let mut out = Vec::with_capacity(log_lines.len() + 2);
        if !self.started {
            self.started = true;
            out.push(PkAIEvent::StartBattle {
                pkai_version: PKAI_VERSION.to_string(),
                format_id: self.format_id.clone(),
                game_type: if self.active_slots == 1 {
                    "singles".to_string()
                } else {
                    "doubles".to_string()
                },
                active_slots: self.active_slots,
                team_size: 6,
                bring_size: self.bring_size,
                open_team_sheets: self.open_team_sheets,
                ruleset: self.ruleset,
                viewer: self.viewer,
                seed: None,
            });
        }

        let mut last_move_id = String::new();

        for raw in log_lines {
            if !raw.starts_with('|') {
                continue;
            }
            let parts: Vec<&str> = raw.split('|').collect();
            let tag = parts.get(1).copied().unwrap_or("");
            match tag {
                "poke" if parts.len() >= 4 => {
                    let side = if parts[2] == "p1" { 0usize } else { 1usize };
                    let (sp, lv, gen) = parse_details(parts[3]);
                    let mid = self.preview_species[side].len() as u8;
                    if mid < 6 {
                        self.preview_species[side].push(sp.clone());
                        self.preview_meta[side].push(PreviewMeta {
                            mon_id: mid,
                            species: sp,
                            level: lv,
                            gender: gen,
                        });
                    }
                }
                "teampreview" if !self.preview_emitted => {
                    self.emit_preview(&mut out, req_val.as_ref());
                }
                "turn" if parts.len() >= 3 => {
                    if let Ok(t) = parts[2].trim().parse::<u16>() {
                        self.turn = t;
                        out.push(PkAIEvent::Turn { turn: t });
                    }
                }
                "switch" | "drag" if parts.len() >= 5 => {
                    let (side, slot, norm) = parse_ident(parts[2]);
                    let (sp, _, _) = parse_details(parts[3]);
                    let mid = self.resolve_mon_id(side, &norm, &sp);
                    let (hp_n, hp_d, st) = parse_hp_status(parts[4]);
                    self.active_mon_id[side as usize][slot as usize] = Some(mid);
                    out.push(PkAIEvent::Switch {
                        side,
                        slot,
                        mon_id: mid,
                        species: sp,
                        hp_num: hp_n,
                        hp_den: hp_d,
                        status: st,
                        reason: if tag == "drag" {
                            "drag".to_string()
                        } else if self.turn == 0 {
                            "lead".to_string()
                        } else {
                            "switch".to_string()
                        },
                    });
                }
                "replace" if parts.len() >= 4 => {
                    let (side, slot, norm) = parse_ident(parts[2]);
                    let (sp, _, _) = parse_details(parts[3]);
                    let mid = self.resolve_mon_id(side, &norm, &sp);
                    let (hp_n, hp_d, st) = parts
                        .get(4)
                        .map(|s| parse_hp_status(s))
                        .unwrap_or((100, 100, String::new()));
                    self.active_mon_id[side as usize][slot as usize] = Some(mid);
                    out.push(PkAIEvent::Replace {
                        side,
                        slot,
                        true_mon_id: mid,
                        species: sp,
                        hp_num: hp_n,
                        hp_den: hp_d,
                        status: st,
                    });
                }
                "swap" if parts.len() >= 4 => {
                    let (side, slot_a, _) = parse_ident(parts[2]);
                    let slot_b = parts[3].trim().parse::<u8>().unwrap_or(1 - slot_a).min(1);
                    self.active_mon_id[side as usize].swap(slot_a as usize, slot_b as usize);
                    out.push(PkAIEvent::SwapPositions {
                        side,
                        slot_a,
                        slot_b,
                    });
                }
                "-mega" if parts.len() >= 5 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    let base = to_id(parts[3]);
                    let item = to_id(parts[4]);
                    let new_sp = if item.ends_with("itex") {
                        format!("{base}megax")
                    } else if item.ends_with("itey") {
                        format!("{base}megay")
                    } else {
                        format!("{base}mega")
                    };
                    out.push(PkAIEvent::Mega {
                        side,
                        slot,
                        mon_id: mid,
                        new_species: new_sp,
                        item,
                    });
                }
                "-terastallize" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    out.push(PkAIEvent::Terastallize {
                        side,
                        slot,
                        mon_id: mid,
                        tera_type: parts[3].trim().to_string(),
                    });
                }
                "detailschange" | "-formechange" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    let (sp, _, _) = parse_details(parts[3]);
                    out.push(PkAIEvent::FormeChange {
                        side,
                        slot,
                        mon_id: mid,
                        new_species: sp,
                        permanent: tag == "detailschange",
                    });
                }
                "move" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    let mv_id = to_id(parts[3]);
                    last_move_id = mv_id.clone();
                    let mut targets = Vec::new();
                    let mut spread = false;
                    let mut failed = false;
                    if let Some(t_str) = parts.get(4) {
                        if t_str.starts_with("p1") || t_str.starts_with("p2") {
                            let (ts, tsl, _) = parse_ident(t_str);
                            targets.push(TargetRef { side: ts, slot: tsl });
                        }
                    }
                    for &extra in parts.iter().skip(5) {
                        if let Some(rest) = extra.strip_prefix("[spread]") {
                            spread = true;
                            targets.clear();
                            for item in rest.split(',') {
                                let trimmed = item.trim();
                                if trimmed.starts_with("p1") || trimmed.starts_with("p2") {
                                    let (ts, tsl, _) = parse_ident(trimmed);
                                    targets.push(TargetRef { side: ts, slot: tsl });
                                }
                            }
                        } else if extra == "[still]" {
                            failed = true;
                        }
                    }
                    out.push(PkAIEvent::Move {
                        side,
                        slot,
                        mon_id: mid,
                        move_id: mv_id,
                        targets,
                        spread,
                        failed,
                    });
                }
                "-miss" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let (ts, tsl, _) = parse_ident(parts[3]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    out.push(PkAIEvent::Miss {
                        side,
                        slot,
                        mon_id: mid,
                        target_side: ts,
                        target_slot: tsl,
                        move_id: last_move_id.clone(),
                    });
                }
                "-immune" if parts.len() >= 3 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    let reason = parts
                        .get(3)
                        .map(|s| s.replace("[from] ", ""))
                        .unwrap_or_else(|| "type".to_string());
                    out.push(PkAIEvent::Immune {
                        side,
                        slot,
                        mon_id: mid,
                        reason,
                    });
                }
                "-activate" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    let eff = to_id(&parts[3].replace("move: ", "").replace("ability: ", ""));
                    out.push(PkAIEvent::Activate {
                        side,
                        slot,
                        mon_id: mid,
                        effect: eff,
                    });
                }
                "-damage" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    let (hp_n, hp_d, _) = parse_hp_status(parts[3]);
                    let src = parts
                        .get(4)
                        .map(|s| s.replace("[from] ", ""))
                        .unwrap_or_else(|| "move".to_string());
                    out.push(PkAIEvent::Damage {
                        side,
                        slot,
                        mon_id: mid,
                        hp_num: hp_n,
                        hp_den: hp_d,
                        source: src,
                        crit: false,
                        effectiveness: 0,
                    });
                }
                "-heal" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    let (hp_n, hp_d, _) = parse_hp_status(parts[3]);
                    let src = parts
                        .get(4)
                        .map(|s| s.replace("[from] ", ""))
                        .unwrap_or_else(|| "heal".to_string());
                    out.push(PkAIEvent::Heal {
                        side,
                        slot,
                        mon_id: mid,
                        hp_num: hp_n,
                        hp_den: hp_d,
                        source: src,
                    });
                }
                "-status" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    out.push(PkAIEvent::Status {
                        side,
                        slot,
                        mon_id: mid,
                        status: parts[3].trim().to_string(),
                        source: parts.get(4).copied().unwrap_or("move").to_string(),
                    });
                }
                "-curestatus" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    out.push(PkAIEvent::CureStatus {
                        side,
                        slot,
                        mon_id: mid,
                        status: parts[3].trim().to_string(),
                        source: "cure".to_string(),
                    });
                }
                "cant" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    out.push(PkAIEvent::Cant {
                        side,
                        slot,
                        mon_id: mid,
                        reason: to_id(parts[3]),
                    });
                }
                "-boost" | "-unboost" if parts.len() >= 5 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    if let Ok(mag) = parts[4].trim().parse::<i8>() {
                        let delta = if tag == "-boost" { mag } else { -mag }.clamp(-6, 6);
                        out.push(PkAIEvent::Boost {
                            side,
                            slot,
                            mon_id: mid,
                            stat: parts[3].trim().to_string(),
                            delta,
                        });
                    }
                }
                "-clearboost" if parts.len() >= 3 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    out.push(PkAIEvent::SetBoosts {
                        side,
                        slot,
                        mon_id: mid,
                        boosts: [0; 7],
                        source: "clearboost".to_string(),
                    });
                }
                "-clearallboost" => {
                    for s in 0..2u8 {
                        for sl in 0..self.active_slots {
                            if let Some(mid) = self.active_mon_id[s as usize][sl as usize] {
                                out.push(PkAIEvent::SetBoosts {
                                    side: s,
                                    slot: sl,
                                    mon_id: mid,
                                    boosts: [0; 7],
                                    source: "haze".to_string(),
                                });
                            }
                        }
                    }
                }
                "-weather" if parts.len() >= 3 => {
                    let w = to_id(parts[2]);
                    out.push(PkAIEvent::Weather {
                        weather: if w == "none" { "none".to_string() } else { w },
                        source: "ps".to_string(),
                    });
                }
                "-fieldstart" if parts.len() >= 3 => {
                    let eff = to_id(&parts[2].replace("move: ", ""));
                    if let Some(t) = eff.strip_suffix("terrain") {
                        out.push(PkAIEvent::Terrain {
                            terrain: t.to_string(),
                            source: "ps".to_string(),
                        });
                    } else {
                        out.push(PkAIEvent::FieldEffect {
                            effect: eff,
                            active: true,
                        });
                    }
                }
                "-fieldend" if parts.len() >= 3 => {
                    let eff = to_id(&parts[2].replace("move: ", ""));
                    if eff.ends_with("terrain") {
                        out.push(PkAIEvent::Terrain {
                            terrain: "none".to_string(),
                            source: "expire".to_string(),
                        });
                    } else {
                        out.push(PkAIEvent::FieldEffect {
                            effect: eff,
                            active: false,
                        });
                    }
                }
                "-sidestart" | "-sideend" if parts.len() >= 4 => {
                    let side = if parts[2].trim().starts_with("p1") { 0 } else { 1 };
                    let cond = to_id(&parts[3].replace("move: ", ""));
                    out.push(PkAIEvent::SideCondition {
                        side,
                        condition: cond,
                        layers: if tag == "-sidestart" { 1 } else { 0 },
                    });
                }
                "-ability" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    out.push(PkAIEvent::RevealAbility {
                        side,
                        slot,
                        mon_id: mid,
                        ability: to_id(parts[3]),
                    });
                }
                "-item" | "-enditem" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    out.push(PkAIEvent::RevealItem {
                        side,
                        slot,
                        mon_id: mid,
                        item: to_id(parts[3]),
                        state: if tag == "-enditem" {
                            ItemState::Consumed
                        } else {
                            ItemState::Held
                        },
                    });
                }
                "-start" | "-end" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    let vol = to_id(&parts[3].replace("move: ", "").replace("ability: ", ""));
                    if vol == "typechange" {
                        if let Some(t_str) = parts.get(4) {
                            let types = t_str.split('/').map(|s| s.trim().to_string()).collect();
                            out.push(PkAIEvent::TypeChange {
                                side,
                                slot,
                                mon_id: mid,
                                types,
                            });
                            continue;
                        }
                    }
                    out.push(PkAIEvent::Volatile {
                        side,
                        slot,
                        mon_id: mid,
                        volatile: vol,
                        active: tag == "-start",
                    });
                }
                "faint" if parts.len() >= 3 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    out.push(PkAIEvent::Faint {
                        side,
                        slot,
                        mon_id: mid,
                    });
                }
                "win" if parts.len() >= 3 => {
                    let name = parts[2].trim().to_ascii_lowercase();
                    let w = if name == "p1" || name == "player 1" { 0 } else { 1 };
                    out.push(PkAIEvent::EndBattle {
                        winner: Some(w),
                        turns: self.turn,
                        reason: "ko".to_string(),
                    });
                }
                "tie" => {
                    out.push(PkAIEvent::EndBattle {
                        winner: None,
                        turns: self.turn,
                        reason: "tie".to_string(),
                    });
                }
                _ => {}
            }
        }

        if let Some(req) = req_val.as_ref() {
            if !self.preview_emitted
                && req.get("teamPreview").and_then(|v| v.as_bool()).unwrap_or(false)
            {
                self.emit_preview(&mut out, Some(req));
            }
            out.push(self.translate_request(req));
        }

        Ok(out)
    }

    /// Zero-JSON-roundtrip direct feed: Showdown lines + request -> Rust `PkAIEvent`s -> `Tracker`.
    pub fn feed_tracker(
        &mut self,
        tracker: &mut Tracker,
        dex: &Dex,
        log_lines: &[String],
        request_json: Option<&str>,
    ) -> Result<ActionCandidate, String> {
        let events = self.parse_protocol(log_lines, request_json)?;
        let mut last_cand = tracker.action_candidate();
        for ev in &events {
            last_cand = tracker.update(ev, dex);
        }
        Ok(last_cand)
    }

    /// Translate a quantized `singles_63` action index straight to Showdown syntax.
    pub fn index_to_showdown(&self, phase: Phase, action_index: usize) -> Result<String, String> {
        let gimmick = match self.ruleset.gimmick {
            GimmickRule::TeraOnly => GimmickChoice::Tera,
            _ => GimmickChoice::Mega,
        };
        let act = match phase {
            Phase::TeamPreview => decode_singles_preview_action(action_index)
                .ok_or_else(|| format!("invalid preview action index {action_index}"))?,
            _ => decode_singles_battle_action_with_gimmick(action_index, gimmick)
                .ok_or_else(|| format!("invalid battle action index {action_index}"))?,
        };
        pkai_to_showdown_choice(&act, &self.own_party_order)
    }

    fn emit_preview(&mut self, out: &mut Vec<PkAIEvent>, req: Option<&serde_json::Value>) {
        self.preview_emitted = true;
        let own_side = self.viewer_side;
        let opp_side = 1 - own_side;
        let mut own_team = Vec::new();

        if let Some(mons) = req
            .and_then(|r| r.get("side"))
            .and_then(|s| s.get("pokemon"))
            .and_then(|p| p.as_array())
        {
            for (idx, p) in mons.iter().take(6).enumerate() {
                let mid = idx as u8;
                let (sp, lv, gen) = parse_details(p["details"].as_str().unwrap_or(""));
                let (_, _, norm) = parse_ident(p["ident"].as_str().unwrap_or(""));
                self.ident_to_mon.insert((own_side, norm), mid);
                let (_, hp_d, _) = parse_hp_status(p["condition"].as_str().unwrap_or("100/100"));
                let st = &p["stats"];
                let stats_arr = [
                    hp_d,
                    st["atk"].as_u64().unwrap_or(0) as u16,
                    st["def"].as_u64().unwrap_or(0) as u16,
                    st["spa"].as_u64().unwrap_or(0) as u16,
                    st["spd"].as_u64().unwrap_or(0) as u16,
                    st["spe"].as_u64().unwrap_or(0) as u16,
                ];
                let ability = p
                    .get("baseAbility")
                    .or_else(|| p.get("ability"))
                    .and_then(|v| v.as_str())
                    .map(to_id);
                let item = p.get("item").and_then(|v| v.as_str()).map(to_id);
                let tera_type = p.get("teraType").and_then(|v| v.as_str()).map(String::from);
                let moves = p.get("moves").and_then(|v| v.as_array()).map(|arr| {
                    arr.iter()
                        .filter_map(|m| m.as_str().map(to_id))
                        .collect::<Vec<_>>()
                });
                own_team.push(PreviewMon {
                    mon_id: mid,
                    species: sp,
                    level: lv,
                    gender: gen,
                    ability,
                    item,
                    nature: None,
                    sp: None,
                    evs: None,
                    ivs: None,
                    tera_type,
                    stats: Some(stats_arr),
                    moves,
                });
            }
        } else {
            for pm in &self.preview_meta[own_side as usize] {
                own_team.push(PreviewMon {
                    mon_id: pm.mon_id,
                    species: pm.species.clone(),
                    level: pm.level,
                    gender: pm.gender.clone(),
                    ability: None,
                    item: None,
                    nature: None,
                    sp: None,
                    evs: None,
                    ivs: None,
                    tera_type: None,
                    stats: None,
                    moves: None,
                });
            }
        }

        let opp_team: Vec<PreviewMon> = self.preview_meta[opp_side as usize]
            .iter()
            .map(|pm| PreviewMon {
                mon_id: pm.mon_id,
                species: pm.species.clone(),
                level: pm.level,
                gender: pm.gender.clone(),
                ability: None,
                item: None,
                nature: None,
                sp: None,
                evs: None,
                ivs: None,
                tera_type: None,
                stats: None,
                moves: None,
            })
            .collect();

        out.push(PkAIEvent::TeamPreview {
            own_side,
            own_team,
            opp_team,
        });
    }

    fn translate_request(&mut self, req: &serde_json::Value) -> PkAIEvent {
        let side_mons = req
            .get("side")
            .and_then(|s| s.get("pokemon"))
            .and_then(|p| p.as_array());

        let mut party_order = Vec::new();
        let mut legal_switch_mask: u8 = 0;
        let mut active_mon_ids = Vec::new();

        if let Some(mons) = side_mons {
            for p in mons {
                let (sp, _, _) = parse_details(p["details"].as_str().unwrap_or(""));
                let (_, _, norm) = parse_ident(p["ident"].as_str().unwrap_or(""));
                let mid = self.resolve_mon_id(self.viewer_side, &norm, &sp);
                party_order.push(mid);
                let is_active = p.get("active").and_then(|v| v.as_bool()).unwrap_or(false);
                let cond = p.get("condition").and_then(|v| v.as_str()).unwrap_or("");
                if is_active {
                    active_mon_ids.push(mid);
                } else if !cond.starts_with('0') && mid < 6 {
                    legal_switch_mask |= 1u8 << mid;
                }
            }
        }
        self.own_party_order = party_order.clone();

        if req.get("wait").and_then(|v| v.as_bool()).unwrap_or(false) {
            return PkAIEvent::Request {
                turn: self.turn,
                phase: Phase::ForceSwitch,
                actor: self.viewer_side,
                needs_action: false,
                active_slots: self.active_slots,
                slot_requests: Vec::new(),
                legal_switch_mask: 0,
                active_mon_ids,
                brought_mon_ids: party_order,
                legal_actions: vec![PkAIAction::Noop],
            };
        }

        if req.get("teamPreview").and_then(|v| v.as_bool()).unwrap_or(false) {
            let mut legal = Vec::new();
            if self.active_slots == 1 && self.bring_size == 3 {
                let n = party_order.len().min(6) as u8;
                for a in 0..n {
                    for b in 0..n {
                        if b == a {
                            continue;
                        }
                        for c in 0..n {
                            if c == a || c == b {
                                continue;
                            }
                            legal.push(PkAIAction::TeamSelect {
                                order: vec![a, b, c],
                            });
                        }
                    }
                }
            }
            return PkAIEvent::Request {
                turn: 0,
                phase: Phase::TeamPreview,
                actor: self.viewer_side,
                needs_action: true,
                active_slots: self.active_slots,
                slot_requests: Vec::new(),
                legal_switch_mask: 0,
                active_mon_ids: Vec::new(),
                brought_mon_ids: Vec::new(),
                legal_actions: legal,
            };
        }

        if let Some(fs_arr) = req.get("forceSwitch").and_then(|v| v.as_array()) {
            let mut slot_requests = Vec::new();
            for (slot_i, flag) in fs_arr.iter().take(2).enumerate() {
                slot_requests.push(SlotRequest {
                    slot: slot_i as u8,
                    mon_id: active_mon_ids.get(slot_i).copied(),
                    force_switch: flag.as_bool().unwrap_or(false),
                    ..Default::default()
                });
            }
            let mut legal = Vec::new();
            if self.active_slots == 1 {
                for mid in 0..6u8 {
                    if (legal_switch_mask & (1u8 << mid)) != 0 {
                        legal.push(PkAIAction::Switch {
                            slot: 0,
                            to_mon: mid,
                        });
                    }
                }
                if legal.is_empty() {
                    legal.push(PkAIAction::Noop);
                }
            }
            return PkAIEvent::Request {
                turn: self.turn,
                phase: Phase::ForceSwitch,
                actor: self.viewer_side,
                needs_action: true,
                active_slots: self.active_slots,
                slot_requests,
                legal_switch_mask,
                active_mon_ids,
                brought_mon_ids: party_order,
                legal_actions: legal,
            };
        }

        let active_arr = req
            .get("active")
            .and_then(|a| a.as_array())
            .cloned()
            .unwrap_or_default();

        let mut slot_requests = Vec::new();
        for (slot_i, info) in active_arr.iter().take(self.active_slots as usize).enumerate() {
            let can_mega = info.get("canMegaEvo").and_then(|v| v.as_bool()).unwrap_or(false);
            let can_tera = info.get("canTerastallize").is_some();
            let trapped = info.get("trapped").and_then(|v| v.as_bool()).unwrap_or(false);
            let mut legal_move_mask = 0u8;
            let mut can_struggle = false;
            if let Some(moves) = info.get("moves").and_then(|m| m.as_array()) {
                if moves.len() == 1
                    && moves[0].get("id").and_then(|v| v.as_str()) == Some("struggle")
                {
                    can_struggle = true;
                } else {
                    for (ms, m) in moves.iter().take(4).enumerate() {
                        if !m.get("disabled").and_then(|v| v.as_bool()).unwrap_or(false) {
                            legal_move_mask |= 1u8 << ms;
                        }
                    }
                }
            }
            slot_requests.push(SlotRequest {
                slot: slot_i as u8,
                mon_id: active_mon_ids.get(slot_i).copied(),
                force_switch: false,
                can_mega,
                can_tera,
                trapped,
                legal_move_mask,
                can_struggle,
            });
        }

        let mut legal = Vec::new();
        if self.active_slots == 1 {
            if let Some(sr) = slot_requests.first() {
                if sr.can_struggle {
                    legal.push(PkAIAction::Struggle { slot: 0 });
                } else {
                    for ms in 0..4u8 {
                        if (sr.legal_move_mask & (1u8 << ms)) != 0 {
                            legal.push(PkAIAction::Move {
                                slot: 0,
                                move_slot: ms,
                                gimmick: GimmickChoice::None,
                                target: TargetSlot::None,
                            });
                            if sr.can_mega {
                                legal.push(PkAIAction::Move {
                                    slot: 0,
                                    move_slot: ms,
                                    gimmick: GimmickChoice::Mega,
                                    target: TargetSlot::None,
                                });
                            }
                            if sr.can_tera {
                                legal.push(PkAIAction::Move {
                                    slot: 0,
                                    move_slot: ms,
                                    gimmick: GimmickChoice::Tera,
                                    target: TargetSlot::None,
                                });
                            }
                        }
                    }
                }
                if !sr.trapped {
                    for mid in 0..6u8 {
                        if (legal_switch_mask & (1u8 << mid)) != 0 {
                            legal.push(PkAIAction::Switch {
                                slot: 0,
                                to_mon: mid,
                            });
                        }
                    }
                }
            }
        }

        PkAIEvent::Request {
            turn: self.turn,
            phase: Phase::Turn,
            actor: self.viewer_side,
            needs_action: true,
            active_slots: self.active_slots,
            slot_requests,
            legal_switch_mask,
            active_mon_ids,
            brought_mon_ids: party_order,
            legal_actions: legal,
        }
    }
}
