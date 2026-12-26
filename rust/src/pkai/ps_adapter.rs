//! Native Rust Pokémon Showdown Protocol <-> PkAI v2.0 bidirectional translator.
//! Supports BOTH Singles (`active_slots = 1`) and Doubles (`active_slots = 2`, `p1a`/`p1b`/`p2a`/`p2b`),
//! Champions Mega + SV Terastallization, Illusion `|replace|`, `|swap|`, multi-target spread moves,
//! Revival Blessing, exact PP / post-Mega stats / bench Regenerator+Natural Cure sync, and complete
//! `[from] ability:` / `[from] item:` CTS reveal parity.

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
        let n = n_s
            .trim_end_matches(|c: char| !c.is_ascii_digit())
            .parse::<u16>()
            .unwrap_or(0);
        // Showdown Champions/Gen 5+ appends health-bar color hints (`g`/`y`/`r`, e.g. `50/100g`, `20/100r`)
        let d = d_s
            .trim_end_matches(|c: char| !c.is_ascii_digit())
            .parse::<u16>()
            .unwrap_or(100);
        (n, d, status)
    } else {
        let n = hp_part
            .trim_end_matches(|c: char| !c.is_ascii_digit())
            .parse::<u16>()
            .unwrap_or(0);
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

/// Parse Showdown ident `"p1a: Charizard"` / `"p2b: Heatran"` / `"p1: Blastoise"` -> `(side, slot, norm_ident)`.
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

fn stat_str_to_idx(s: &str) -> Option<usize> {
    match s.trim() {
        "atk" => Some(0),
        "def" => Some(1),
        "spa" => Some(2),
        "spd" => Some(3),
        "spe" => Some(4),
        "acc" | "accuracy" => Some(5),
        "eva" | "evasion" => Some(6),
        _ => None,
    }
}

fn is_partial_trap_move(mv_id: &str) -> bool {
    matches!(
        mv_id,
        "wrap"
            | "bind"
            | "firespin"
            | "whirlpool"
            | "sandtomb"
            | "infestation"
            | "magmastorm"
            | "snaptrap"
            | "thundercage"
            | "clamp"
    )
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
    player_names: [String; 2],
    preview_species: [Vec<String>; 2],
    preview_meta: [Vec<PreviewMeta>; 2],
    ident_to_mon: HashMap<(u8, String), u8>,
    pub own_party_order: Vec<u8>,
    active_mon_id: [[Option<u8>; 2]; 2],
    active_boosts: [[[i8; 7]; 2]; 2],
    side_spikes: [u8; 2],
    side_tspikes: [u8; 2],
    last_hp: [[(u16, u16); 6]; 2],
    last_status: [[String; 6]; 2],
    own_known_stats: [Option<[u16; 6]>; 6],
    own_move_pp: [[Option<(String, u8)>; 4]; 6],
    /// Pending crit / type-effectiveness annotations emitted right before `|-damage|`.
    pending_crit: Option<(u8, u8)>,
    pending_eff: Option<(u8, u8, i8)>,
    /// Active mon abilities known to this adapter (used for Pressure PP tracking).
    active_ability: [[String; 2]; 2],
    /// Tracks whether a mon's item has been consumed/removed so follow-up `[from] item:` lines
    /// (e.g. `-enditem|Sitrus Berry` + `-heal|[from] item: Sitrus Berry`) never un-consume it.
    item_consumed: [[bool; 6]; 2],
    /// Remaining Wish residuals per side (ticked on `|upkeep` so Wish expiry on fainted/full-HP
    /// slots emits `SlotCondition("wish", false)` even when Showdown logs no `-heal`).
    wish_turns_rem: [u8; 2],
    /// True when Showdown's latest active move list had length 1 (`struggle`, `recharge`, or `lockedmove`).
    last_single_move_request: bool,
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
            player_names: [String::new(), String::new()],
            preview_species: [Vec::new(), Vec::new()],
            preview_meta: [Vec::new(), Vec::new()],
            ident_to_mon: HashMap::new(),
            own_party_order: Vec::new(),
            active_mon_id: [[None; 2]; 2],
            active_boosts: [[[0; 7]; 2]; 2],
            side_spikes: [0; 2],
            side_tspikes: [0; 2],
            last_hp: [[(100, 100); 6]; 2],
            last_status: Default::default(),
            own_known_stats: [None; 6],
            own_move_pp: Default::default(),
            pending_crit: None,
            pending_eff: None,
            active_ability: Default::default(),
            item_consumed: [[false; 6]; 2],
            wish_turns_rem: [0; 2],
            last_single_move_request: false,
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

    fn resolve_existing_or_active(&self, side: u8, slot: u8, norm: &str) -> u8 {
        if let Some(&mid) = self.ident_to_mon.get(&(side, norm.to_string())) {
            return mid;
        }
        self.active_mon_id[side as usize][slot as usize].unwrap_or(0)
    }

    /// Emit `RevealAbility` or `RevealItem` whenever Showdown tags a line with
    /// `[from] ability: <name>` or `[from] item: <name>` (taking `[of] <ident>` as owner if present).
    fn maybe_emit_from_source(
        &mut self,
        parts: &[&str],
        default_side: u8,
        default_slot: u8,
        default_mid: u8,
        allow_item: bool,
        out: &mut Vec<PkAIEvent>,
    ) {
        let mut of_target: Option<(u8, u8, u8)> = None;
        let mut from_ability: Option<String> = None;
        let mut from_item: Option<String> = None;
        for &p in parts.iter().skip(3) {
            if let Some(rest) = p.strip_prefix("[of] ") {
                let (s, sl, norm) = parse_ident(rest);
                let mid = self.resolve_existing_or_active(s, sl, &norm);
                of_target = Some((s, sl, mid));
            } else if let Some(rest) = p.strip_prefix("[from] ability: ") {
                from_ability = Some(to_id(rest));
            } else if let Some(rest) = p.strip_prefix("[from] item: ") {
                from_item = Some(to_id(rest));
            }
        }
        let (s, sl, mid) = of_target.unwrap_or((default_side, default_slot, default_mid));
        if let Some(ab) = from_ability {
            if !ab.is_empty() {
                if self.active_mon_id[s as usize][sl as usize] == Some(mid) {
                    self.active_ability[s as usize][sl as usize] = ab.clone();
                }
                out.push(PkAIEvent::RevealAbility {
                    side: s,
                    slot: sl,
                    mon_id: mid,
                    ability: ab,
                });
            }
        }
        if allow_item {
            if let Some(it) = from_item {
                // `|-heal|p1a: X|...|[from] item: Shell Bell|[of] p2a: Y` belongs to healer (`default`), NOT `[of]`!
                let (is, isl, imid) = if it == "shellbell" {
                    (default_side, default_slot, default_mid)
                } else {
                    (s, sl, mid)
                };
                if !it.is_empty() && !self.item_consumed[is as usize][imid as usize] {
                    out.push(PkAIEvent::RevealItem {
                        side: is,
                        slot: isl,
                        mon_id: imid,
                        item: it,
                        state: ItemState::Held,
                    });
                }
            }
        }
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

        let mut out = Vec::with_capacity(log_lines.len() + 4);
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
        let mut last_move_out_idx: Option<(usize, u8, u8)> = None;
        let mut pending_slot_cond: Option<(u8, u8, String)> = None;

        for raw in log_lines {
            if !raw.starts_with('|') {
                continue;
            }
            let parts: Vec<&str> = raw.split('|').collect();
            let tag = parts.get(1).copied().unwrap_or("");

            // Flush delayed `Wish` / `Healing Wish` slot condition once we see a non-`-fail` tag
            if tag != "-fail" && tag != "-hint" && tag != "" {
                if let Some((ps, psl, pcond)) = pending_slot_cond.take() {
                    if pcond == "wish" {
                        self.wish_turns_rem[ps as usize] = 2;
                    }
                    out.push(PkAIEvent::SlotCondition {
                        side: ps,
                        slot: psl,
                        condition: pcond,
                        active: true,
                    });
                }
            }

            match tag {
                "player" if parts.len() >= 4 => {
                    let s = if parts[2] == "p1" {
                        Some(0usize)
                    } else if parts[2] == "p2" {
                        Some(1usize)
                    } else {
                        None
                    };
                    if let Some(si) = s {
                        let uname = parts[3].trim();
                        if !uname.is_empty() {
                            self.player_names[si] = uname.to_ascii_lowercase();
                        }
                    }
                }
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
                "upkeep" => {
                    for s in 0..2usize {
                        if self.wish_turns_rem[s] > 0 {
                            self.wish_turns_rem[s] -= 1;
                            if self.wish_turns_rem[s] == 0 {
                                out.push(PkAIEvent::SlotCondition {
                                    side: s as u8,
                                    slot: 0,
                                    condition: "wish".to_string(),
                                    active: false,
                                });
                            }
                        }
                    }
                }
                "turn" if parts.len() >= 3 => {
                    self.pending_crit = None;
                    self.pending_eff = None;
                    last_move_out_idx = None;
                    if let Ok(t) = parts[2].trim().parse::<u16>() {
                        self.turn = t;
                        out.push(PkAIEvent::Turn { turn: t });
                    }
                }
                "switch" | "drag" if parts.len() >= 5 => {
                    self.pending_crit = None;
                    self.pending_eff = None;
                    last_move_out_idx = None;
                    let (side, slot, norm) = parse_ident(parts[2]);
                    let (sp, _, _) = parse_details(parts[3]);
                    let mid = self.resolve_mon_id(side, &norm, &sp);
                    let (hp_n, hp_d, st) = parse_hp_status(parts[4]);
                    self.active_mon_id[side as usize][slot as usize] = Some(mid);
                    self.active_boosts[side as usize][slot as usize] = [0; 7];
                    self.active_ability[side as usize][slot as usize].clear();
                    self.last_hp[side as usize][mid as usize] = (hp_n, hp_d);
                    self.last_status[side as usize][mid as usize] = st.clone();
                    let from_shed_tail = parts.iter().skip(5).any(|&p| p == "[from] Shed Tail");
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
                    if from_shed_tail {
                        out.push(PkAIEvent::Volatile {
                            side,
                            slot,
                            mon_id: mid,
                            volatile: "substitute".to_string(),
                            active: true,
                        });
                    }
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
                    self.last_hp[side as usize][mid as usize] = (hp_n, hp_d);
                    self.last_status[side as usize][mid as usize] = st.clone();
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
                    self.active_boosts[side as usize].swap(slot_a as usize, slot_b as usize);
                    self.active_ability[side as usize].swap(slot_a as usize, slot_b as usize);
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
                    // Showdown emits `|detailschange|pXa: Mon|Mon-Mega-Z, L50` immediately BEFORE `|-mega|`;
                    // reuse its exact species ID (handles Mega X/Y/Z and irregular stone names cleanly!)
                    let prev_dc_sp = match out.last() {
                        Some(PkAIEvent::FormeChange {
                            side: fs,
                            mon_id: fm,
                            new_species,
                            ..
                        }) if *fs == side && *fm == mid => Some(new_species.clone()),
                        _ => None,
                    };
                    let new_sp = if let Some(sp) = prev_dc_sp {
                        out.pop();
                        sp
                    } else if item.ends_with("itex") {
                        format!("{base}megax")
                    } else if item.ends_with("itey") {
                        format!("{base}megay")
                    } else if item.ends_with("itez") {
                        format!("{base}megaz")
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
                    // Showdown emits `detailschange` right after `-mega`; emit FormeChange only for non-Mega changes
                    let is_mega_dup = out.last().is_some_and(|ev| {
                        matches!(
                            ev,
                            PkAIEvent::Mega { side: ms, mon_id: mm, new_species, .. }
                            if *ms == side && *mm == mid && *new_species == sp
                        )
                    });
                    if !is_mega_dup {
                        out.push(PkAIEvent::FormeChange {
                            side,
                            slot,
                            mon_id: mid,
                            new_species: sp,
                            permanent: tag == "detailschange",
                        });
                    }
                }
                "move" if parts.len() >= 4 => {
                    self.pending_crit = None;
                    self.pending_eff = None;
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
                    // Track own PP decrement matching Tracker::Move (even failed `[still]` moves spend PP!)
                    if side == self.viewer_side {
                        let opp_side = (1 - side) as usize;
                        let opp_pressure = self.active_ability[opp_side][0] == "pressure";
                        let dec = if opp_pressure && targets.iter().any(|t| t.side != side) {
                            2u8
                        } else {
                            1u8
                        };
                        for slot_pp in &mut self.own_move_pp[mid as usize] {
                            if let Some((ref m, ref mut pp)) = slot_pp {
                                if *m == mv_id {
                                    *pp = pp.saturating_sub(dec);
                                    break;
                                }
                            }
                        }
                    }
                    let mv_idx = out.len();
                    out.push(PkAIEvent::Move {
                        side,
                        slot,
                        mon_id: mid,
                        move_id: mv_id.clone(),
                        targets,
                        spread,
                        failed,
                    });
                    last_move_out_idx = Some((mv_idx, side, slot));
                    if !failed && (mv_id == "wish" || mv_id == "healingwish") {
                        pending_slot_cond = Some((side, slot, mv_id));
                    }
                }
                "-fail" if parts.len() >= 3 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    if let Some((idx, ms, msl)) = last_move_out_idx {
                        if ms == side && msl == slot {
                            if let Some(PkAIEvent::Move { failed, .. }) = out.get_mut(idx) {
                                *failed = true;
                            }
                        }
                    }
                    if pending_slot_cond
                        .as_ref()
                        .is_some_and(|(ps, psl, _)| *ps == side && *psl == slot)
                    {
                        pending_slot_cond = None;
                    }
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    self.maybe_emit_from_source(&parts, side, slot, mid, true, &mut out);
                }
                "-crit" if parts.len() >= 3 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    self.pending_crit = Some((side, slot));
                }
                "-supereffective" if parts.len() >= 3 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mag = parts
                        .get(3)
                        .and_then(|s| s.trim().parse::<i8>().ok())
                        .unwrap_or(1)
                        .clamp(1, 2);
                    self.pending_eff = Some((side, slot, mag));
                }
                "-resisted" if parts.len() >= 3 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mag = parts
                        .get(3)
                        .and_then(|s| s.trim().parse::<i8>().ok())
                        .unwrap_or(1)
                        .clamp(1, 2);
                    self.pending_eff = Some((side, slot, -mag));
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
                    self.maybe_emit_from_source(&parts, side, slot, mid, true, &mut out);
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
                    let raw_eff = parts[3].trim();
                    let eff = to_id(
                        &raw_eff
                            .replace("move: ", "")
                            .replace("ability: ", "")
                            .replace("item: ", ""),
                    );
                    if let Some(item_raw) = raw_eff.strip_prefix("item: ") {
                        let it_id = to_id(item_raw);
                        let consumed = parts.iter().skip(4).any(|&p| p == "[consumed]");
                        if consumed {
                            self.item_consumed[side as usize][mid as usize] = true;
                        }
                        if consumed || !self.item_consumed[side as usize][mid as usize] {
                            out.push(PkAIEvent::RevealItem {
                                side,
                                slot,
                                mon_id: mid,
                                item: it_id.clone(),
                                state: if consumed {
                                    ItemState::Consumed
                                } else {
                                    ItemState::Held
                                },
                            });
                        }
                        if it_id == "leppaberry" {
                            if let Some(mv_name) = parts.get(4) {
                                let mv_id = to_id(mv_name);
                                if !mv_id.is_empty() && !mv_name.starts_with('[') {
                                    let add = if self.active_ability[side as usize][slot as usize]
                                        == "ripen"
                                    {
                                        20i8
                                    } else {
                                        10i8
                                    };
                                    if side == self.viewer_side {
                                        for slot_pp in &mut self.own_move_pp[mid as usize] {
                                            if let Some((ref m, ref mut pp)) = slot_pp {
                                                if *m == mv_id {
                                                    *pp = pp.saturating_add(add as u8);
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    out.push(PkAIEvent::PpChange {
                                        side,
                                        slot,
                                        mon_id: mid,
                                        move_id: mv_id,
                                        delta: add,
                                    });
                                }
                            }
                        }
                    } else if let Some(ab_raw) = raw_eff.strip_prefix("ability: ") {
                        let ab_id = to_id(ab_raw);
                        if !ab_id.is_empty() {
                            self.active_ability[side as usize][slot as usize] = ab_id.clone();
                            out.push(PkAIEvent::RevealAbility {
                                side,
                                slot,
                                mon_id: mid,
                                ability: ab_id,
                            });
                        }
                    } else if eff == "eeriespell" {
                        if let (Some(mv_name), Some(ded_s)) = (parts.get(4), parts.get(5)) {
                            let mv_id = to_id(mv_name);
                            let ded = ded_s.trim().parse::<i8>().unwrap_or(3).abs();
                            if side == self.viewer_side {
                                for slot_pp in &mut self.own_move_pp[mid as usize] {
                                    if let Some((ref m, ref mut pp)) = slot_pp {
                                        if *m == mv_id {
                                            *pp = pp.saturating_sub(ded as u8);
                                            break;
                                        }
                                    }
                                }
                            }
                            out.push(PkAIEvent::PpChange {
                                side,
                                slot,
                                mon_id: mid,
                                move_id: mv_id,
                                delta: -ded,
                            });
                        }
                    } else if is_partial_trap_move(&eff) {
                        out.push(PkAIEvent::Volatile {
                            side,
                            slot,
                            mon_id: mid,
                            volatile: "partiallytrapped".to_string(),
                            active: true,
                        });
                    }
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
                    self.last_hp[side as usize][mid as usize] = (hp_n, hp_d);
                    self.maybe_emit_from_source(&parts, side, slot, mid, true, &mut out);
                    let src = parts
                        .get(4)
                        .map(|s| s.replace("[from] ", ""))
                        .unwrap_or_else(|| "move".to_string());
                    let crit = if self.pending_crit == Some((side, slot)) {
                        self.pending_crit = None;
                        true
                    } else {
                        false
                    };
                    let eff = match self.pending_eff {
                        Some((es, esl, val)) if es == side && esl == slot => {
                            self.pending_eff = None;
                            val
                        }
                        _ => 0,
                    };
                    out.push(PkAIEvent::Damage {
                        side,
                        slot,
                        mon_id: mid,
                        hp_num: hp_n,
                        hp_den: hp_d,
                        source: src,
                        crit,
                        effectiveness: eff,
                    });
                }
                "-heal" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    let (hp_n, hp_d, _) = parse_hp_status(parts[3]);
                    self.last_hp[side as usize][mid as usize] = (hp_n, hp_d);
                    self.maybe_emit_from_source(&parts, side, slot, mid, true, &mut out);
                    let src = parts
                        .get(4)
                        .map(|s| s.replace("[from] ", ""))
                        .unwrap_or_else(|| "heal".to_string());
                    let src_id = to_id(&src.replace("move: ", ""));
                    if src_id == "wish" {
                        self.wish_turns_rem[side as usize] = 0;
                        out.push(PkAIEvent::SlotCondition {
                            side,
                            slot,
                            condition: "wish".to_string(),
                            active: false,
                        });
                    } else if src_id == "healingwish" {
                        out.push(PkAIEvent::SlotCondition {
                            side,
                            slot,
                            condition: "healingwish".to_string(),
                            active: false,
                        });
                    }
                    out.push(PkAIEvent::Heal {
                        side,
                        slot,
                        mon_id: mid,
                        hp_num: hp_n,
                        hp_den: hp_d,
                        source: src,
                    });
                }
                "-sethp" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    let (hp_n, hp_d, _) = parse_hp_status(parts[3]);
                    let (prev_n, prev_d) = self.last_hp[side as usize][mid as usize];
                    self.last_hp[side as usize][mid as usize] = (hp_n, hp_d);
                    let lowered = (hp_n as u32 * prev_d.max(1) as u32)
                        < (prev_n as u32 * hp_d.max(1) as u32);
                    if lowered {
                        out.push(PkAIEvent::Damage {
                            side,
                            slot,
                            mon_id: mid,
                            hp_num: hp_n,
                            hp_den: hp_d,
                            source: "painsplit".to_string(),
                            crit: false,
                            effectiveness: 0,
                        });
                    } else {
                        out.push(PkAIEvent::Heal {
                            side,
                            slot,
                            mon_id: mid,
                            hp_num: hp_n,
                            hp_den: hp_d,
                            source: "painsplit".to_string(),
                        });
                    }
                }
                "-status" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    self.maybe_emit_from_source(&parts, side, slot, mid, true, &mut out);
                    let st = parts[3].trim().to_string();
                    self.last_status[side as usize][mid as usize] = st.clone();
                    out.push(PkAIEvent::Status {
                        side,
                        slot,
                        mon_id: mid,
                        status: st,
                        source: parts.get(4).copied().unwrap_or("move").to_string(),
                    });
                }
                "-curestatus" if parts.len() >= 4 => {
                    let (side, slot, norm) = parse_ident(parts[2]);
                    let mid = self.resolve_existing_or_active(side, slot, &norm);
                    self.maybe_emit_from_source(&parts, side, slot, mid, true, &mut out);
                    self.last_status[side as usize][mid as usize].clear();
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
                        reason: to_id(&parts[3].replace("move: ", "").replace("ability: ", "")),
                    });
                }
                "-boost" | "-unboost" if parts.len() >= 5 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    self.maybe_emit_from_source(&parts, side, slot, mid, true, &mut out);
                    if let Ok(mag) = parts[4].trim().parse::<i8>() {
                        let delta = if tag == "-boost" { mag } else { -mag }.clamp(-6, 6);
                        if let Some(si) = stat_str_to_idx(parts[3]) {
                            let b = &mut self.active_boosts[side as usize][slot as usize][si];
                            *b = (*b + delta).clamp(-6, 6);
                        }
                        out.push(PkAIEvent::Boost {
                            side,
                            slot,
                            mon_id: mid,
                            stat: parts[3].trim().to_string(),
                            delta,
                        });
                    }
                }
                "-setboost" if parts.len() >= 5 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    self.maybe_emit_from_source(&parts, side, slot, mid, true, &mut out);
                    if let (Some(si), Ok(val)) =
                        (stat_str_to_idx(parts[3]), parts[4].trim().parse::<i8>())
                    {
                        self.active_boosts[side as usize][slot as usize][si] = val.clamp(-6, 6);
                        out.push(PkAIEvent::SetBoosts {
                            side,
                            slot,
                            mon_id: mid,
                            boosts: self.active_boosts[side as usize][slot as usize],
                            source: "setboost".to_string(),
                        });
                    }
                }
                "-clearboost" if parts.len() >= 3 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    self.active_boosts[side as usize][slot as usize] = [0; 7];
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
                            self.active_boosts[s as usize][sl as usize] = [0; 7];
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
                "-clearnegativeboost" if parts.len() >= 3 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    for b in &mut self.active_boosts[side as usize][slot as usize] {
                        if *b < 0 {
                            *b = 0;
                        }
                    }
                    out.push(PkAIEvent::SetBoosts {
                        side,
                        slot,
                        mon_id: mid,
                        boosts: self.active_boosts[side as usize][slot as usize],
                        source: "clearnegativeboost".to_string(),
                    });
                }
                "-invertboost" if parts.len() >= 3 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    for b in &mut self.active_boosts[side as usize][slot as usize] {
                        *b = -*b;
                    }
                    out.push(PkAIEvent::SetBoosts {
                        side,
                        slot,
                        mon_id: mid,
                        boosts: self.active_boosts[side as usize][slot as usize],
                        source: "topsyturvy".to_string(),
                    });
                }
                "-copyboost" if parts.len() >= 4 => {
                    let (dst_s, dst_sl, _) = parse_ident(parts[2]);
                    let (src_s, src_sl, _) = parse_ident(parts[3]);
                    let dst_mid = self.active_mon_id[dst_s as usize][dst_sl as usize].unwrap_or(0);
                    let copied = self.active_boosts[src_s as usize][src_sl as usize];
                    self.active_boosts[dst_s as usize][dst_sl as usize] = copied;
                    out.push(PkAIEvent::SetBoosts {
                        side: dst_s,
                        slot: dst_sl,
                        mon_id: dst_mid,
                        boosts: copied,
                        source: "psychup".to_string(),
                    });
                }
                "-swapboost" if parts.len() >= 4 => {
                    let (s1, sl1, _) = parse_ident(parts[2]);
                    let (s2, sl2, _) = parse_ident(parts[3]);
                    let m1 = self.active_mon_id[s1 as usize][sl1 as usize].unwrap_or(0);
                    let m2 = self.active_mon_id[s2 as usize][sl2 as usize].unwrap_or(0);
                    let stats_filter: Vec<usize> = parts
                        .get(4)
                        .filter(|p| !p.starts_with('['))
                        .map(|s| s.split(',').filter_map(stat_str_to_idx).collect())
                        .unwrap_or_default();
                    if stats_filter.is_empty() {
                        let tmp = self.active_boosts[s1 as usize][sl1 as usize];
                        self.active_boosts[s1 as usize][sl1 as usize] =
                            self.active_boosts[s2 as usize][sl2 as usize];
                        self.active_boosts[s2 as usize][sl2 as usize] = tmp;
                    } else {
                        for si in stats_filter {
                            let tmp = self.active_boosts[s1 as usize][sl1 as usize][si];
                            self.active_boosts[s1 as usize][sl1 as usize][si] =
                                self.active_boosts[s2 as usize][sl2 as usize][si];
                            self.active_boosts[s2 as usize][sl2 as usize][si] = tmp;
                        }
                    }
                    out.push(PkAIEvent::SetBoosts {
                        side: s1,
                        slot: sl1,
                        mon_id: m1,
                        boosts: self.active_boosts[s1 as usize][sl1 as usize],
                        source: "swapboost".to_string(),
                    });
                    out.push(PkAIEvent::SetBoosts {
                        side: s2,
                        slot: sl2,
                        mon_id: m2,
                        boosts: self.active_boosts[s2 as usize][sl2 as usize],
                        source: "swapboost".to_string(),
                    });
                }
                "-weather" if parts.len() >= 3 => {
                    if parts.iter().skip(3).any(|&p| p == "[upkeep]") {
                        continue;
                    }
                    self.maybe_emit_from_source(&parts, 0, 0, 0, false, &mut out);
                    let w = to_id(parts[2]);
                    out.push(PkAIEvent::Weather {
                        weather: if w == "none" { "none".to_string() } else { w },
                        source: "ps".to_string(),
                    });
                }
                "-fieldstart" if parts.len() >= 3 => {
                    self.maybe_emit_from_source(&parts, 0, 0, 0, false, &mut out);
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
                    let layers = if tag == "-sidestart" {
                        match cond.as_str() {
                            "spikes" => {
                                self.side_spikes[side as usize] =
                                    (self.side_spikes[side as usize] + 1).min(3);
                                self.side_spikes[side as usize]
                            }
                            "toxicspikes" => {
                                self.side_tspikes[side as usize] =
                                    (self.side_tspikes[side as usize] + 1).min(2);
                                self.side_tspikes[side as usize]
                            }
                            _ => 1,
                        }
                    } else {
                        match cond.as_str() {
                            "spikes" => self.side_spikes[side as usize] = 0,
                            "toxicspikes" => self.side_tspikes[side as usize] = 0,
                            _ => {}
                        }
                        0
                    };
                    out.push(PkAIEvent::SideCondition {
                        side,
                        condition: cond,
                        layers,
                    });
                }
                "-ability" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    let ab_id = to_id(parts[3]);
                    self.active_ability[side as usize][slot as usize] = ab_id.clone();

                    let from_trace = parts.iter().skip(4).any(|&p| p == "[from] ability: Trace");
                    let is_change = from_trace
                        || parts.iter().skip(4).any(|&p| {
                            p.starts_with("[from] move: Skill Swap")
                                || p.starts_with("[from] move: Entrainment")
                                || p.starts_with("[from] move: Worry Seed")
                                || p.starts_with("[from] move: Simple Beam")
                                || p.starts_with("[from] move: Role Play")
                                || p.starts_with("[from] move: Doodle")
                                || p.starts_with("[from] ability: Mummy")
                                || p.starts_with("[from] ability: Lingering Aroma")
                                || p.starts_with("[from] ability: Wandering Spirit")
                                || p.starts_with("[from] ability: Receiver")
                                || p.starts_with("[from] ability: Power of Alchemy")
                        });
                    // Note: Showdown logs `|-ability|p1a: X|Intimidate|boost` or `|Stamina|boost`
                    // where `parts[4] == "boost"` is NOT an old ability!
                    let old_ab = if is_change {
                        parts
                            .get(4)
                            .filter(|p| {
                                !p.starts_with('[')
                                    && !p.trim().is_empty()
                                    && !p.eq_ignore_ascii_case("boost")
                            })
                            .map(|s| to_id(s))
                    } else {
                        None
                    };
                    if is_change {
                        out.push(PkAIEvent::AbilityChange {
                            side,
                            slot,
                            mon_id: mid,
                            ability: ab_id.clone(),
                            old_ability: old_ab.or_else(|| {
                                if from_trace {
                                    Some("trace".to_string())
                                } else {
                                    None
                                }
                            }),
                        });
                        if from_trace {
                            for &p in parts.iter().skip(4) {
                                if let Some(rest) = p.strip_prefix("[of] ") {
                                    let (os, osl, norm) = parse_ident(rest);
                                    let omid = self.resolve_existing_or_active(os, osl, &norm);
                                    self.active_ability[os as usize][osl as usize] = ab_id.clone();
                                    out.push(PkAIEvent::RevealAbility {
                                        side: os,
                                        slot: osl,
                                        mon_id: omid,
                                        ability: ab_id.clone(),
                                    });
                                }
                            }
                        }
                    } else {
                        out.push(PkAIEvent::RevealAbility {
                            side,
                            slot,
                            mon_id: mid,
                            ability: ab_id,
                        });
                    }
                }
                "-item" | "-enditem" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    let item = to_id(parts[3]);
                    let state = if tag == "-enditem" {
                        self.item_consumed[side as usize][mid as usize] = true;
                        let is_removed = item == "airballoon"
                            || parts.iter().skip(4).any(|&p| {
                                p.starts_with("[from] move: Knock Off")
                                    || p.starts_with("[from] move: Thief")
                                    || p.starts_with("[from] move: Covet")
                                    || p.starts_with("[from] move: Trick")
                                    || p.starts_with("[from] move: Switcheroo")
                                    || p.starts_with("[from] move: Incinerate")
                                    || p.starts_with("[from] move: Corrosive Gas")
                            });
                        if is_removed {
                            ItemState::Removed
                        } else {
                            ItemState::Consumed
                        }
                    } else {
                        self.item_consumed[side as usize][mid as usize] = false;
                        let is_tricked = parts.iter().skip(4).any(|&p| {
                            p.starts_with("[from] move: Trick")
                                || p.starts_with("[from] move: Switcheroo")
                                || p.starts_with("[from] move: Thief")
                                || p.starts_with("[from] move: Covet")
                        });
                        if is_tricked {
                            ItemState::Tricked
                        } else {
                            ItemState::Held
                        }
                    };
                    out.push(PkAIEvent::RevealItem {
                        side,
                        slot,
                        mon_id: mid,
                        item,
                        state,
                    });
                }
                "-singlemove" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    let vol = to_id(&parts[3].replace("move: ", ""));
                    if vol == "destinybond" || vol == "glaiverush" {
                        out.push(PkAIEvent::Volatile {
                            side,
                            slot,
                            mon_id: mid,
                            volatile: vol,
                            active: true,
                        });
                    }
                }
                "-start" | "-end" if parts.len() >= 4 => {
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    self.maybe_emit_from_source(&parts, side, slot, mid, true, &mut out);
                    let vol = to_id(
                        &parts[3]
                            .replace("move: ", "")
                            .replace("ability: ", ""),
                    );
                    if tag == "-end" && parts.iter().skip(4).any(|&p| p == "[partiallytrapped]") {
                        out.push(PkAIEvent::Volatile {
                            side,
                            slot,
                            mon_id: mid,
                            volatile: "partiallytrapped".to_string(),
                            active: false,
                        });
                        continue;
                    }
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
                    self.pending_crit = None;
                    self.pending_eff = None;
                    let (side, slot, _) = parse_ident(parts[2]);
                    let mid = self.active_mon_id[side as usize][slot as usize].unwrap_or(0);
                    self.active_boosts[side as usize][slot as usize] = [0; 7];
                    self.last_hp[side as usize][mid as usize].0 = 0;
                    self.last_status[side as usize][mid as usize].clear();
                    out.push(PkAIEvent::Faint {
                        side,
                        slot,
                        mon_id: mid,
                    });
                }
                "win" if parts.len() >= 3 => {
                    let name = parts[2].trim().to_ascii_lowercase();
                    let w = if !self.player_names[0].is_empty() && name == self.player_names[0] {
                        0
                    } else if !self.player_names[1].is_empty() && name == self.player_names[1] {
                        1
                    } else if name == "p1" || name == "player 1" {
                        0
                    } else {
                        1
                    };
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

        if let Some((ps, psl, pcond)) = pending_slot_cond.take() {
            if pcond == "wish" {
                self.wish_turns_rem[ps as usize] = 2;
            }
            out.push(PkAIEvent::SlotCondition {
                side: ps,
                slot: psl,
                condition: pcond,
                active: true,
            });
        }

        if let Some(req) = req_val.as_ref() {
            if !self.preview_emitted
                && req
                    .get("teamPreview")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
            {
                self.emit_preview(&mut out, Some(req));
            }
            let req_ev = self.translate_request(req, &mut out);
            out.push(req_ev);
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
        if phase == Phase::Turn && action_index < 8 && self.last_single_move_request {
            return Ok("move 1".to_string());
        }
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
                let (hp_n, hp_d, st_str) =
                    parse_hp_status(p["condition"].as_str().unwrap_or("100/100"));
                self.last_hp[own_side as usize][mid as usize] = (hp_n, hp_d);
                self.last_status[own_side as usize][mid as usize] = st_str;
                let st = &p["stats"];
                let stats_arr = [
                    hp_d,
                    st["atk"].as_u64().unwrap_or(0) as u16,
                    st["def"].as_u64().unwrap_or(0) as u16,
                    st["spa"].as_u64().unwrap_or(0) as u16,
                    st["spd"].as_u64().unwrap_or(0) as u16,
                    st["spe"].as_u64().unwrap_or(0) as u16,
                ];
                self.own_known_stats[mid as usize] = Some(stats_arr);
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

    fn translate_request(&mut self, req: &serde_json::Value, out: &mut Vec<PkAIEvent>) -> PkAIEvent {
        let side_mons = req
            .get("side")
            .and_then(|s| s.get("pokemon"))
            .and_then(|p| p.as_array());

        let mut party_order = Vec::new();
        let mut legal_switch_mask: u8 = 0;
        let mut legal_revive_mask: u8 = 0;
        let mut active_mon_ids = Vec::new();
        let mut own_stats_updates = Vec::new();

        if let Some(mons) = side_mons {
            for p in mons {
                let (sp, _, _) = parse_details(p["details"].as_str().unwrap_or(""));
                let (_, _, norm) = parse_ident(p["ident"].as_str().unwrap_or(""));
                let mid = self.resolve_mon_id(self.viewer_side, &norm, &sp);
                party_order.push(mid);
                let is_active = p.get("active").and_then(|v| v.as_bool()).unwrap_or(false);
                let cond = p.get("condition").and_then(|v| v.as_str()).unwrap_or("");
                let (hp_n, hp_d, st_str) = parse_hp_status(cond);
                if is_active {
                    active_mon_ids.push(mid);
                } else if cond.starts_with('0') {
                    if mid < 6 {
                        legal_revive_mask |= 1u8 << mid;
                    }
                } else if mid < 6 {
                    legal_switch_mask |= 1u8 << mid;
                    // Silent bench heals/cures (Regenerator / Natural Cure) visible ONLY to own viewer!
                    let (prev_n, prev_d) = self.last_hp[self.viewer_side as usize][mid as usize];
                    if hp_d > 0 && prev_d == hp_d && hp_n > prev_n {
                        self.last_hp[self.viewer_side as usize][mid as usize] = (hp_n, hp_d);
                        out.push(PkAIEvent::Heal {
                            side: self.viewer_side,
                            slot: 0,
                            mon_id: mid,
                            hp_num: hp_n,
                            hp_den: hp_d,
                            source: "regenerator".to_string(),
                        });
                    }
                    let prev_st = self.last_status[self.viewer_side as usize][mid as usize].clone();
                    if !prev_st.is_empty() && st_str.is_empty() {
                        self.last_status[self.viewer_side as usize][mid as usize].clear();
                        out.push(PkAIEvent::CureStatus {
                            side: self.viewer_side,
                            slot: 0,
                            mon_id: mid,
                            status: prev_st,
                            source: "naturalcure".to_string(),
                        });
                    }
                }
                // Post-Mega / post-FormeChange exact stat updates for own party
                if mid < 6 {
                    if let Some(st) = p.get("stats").and_then(|v| v.as_object()) {
                        let base_hp = self.own_known_stats[mid as usize]
                            .map(|s| s[0])
                            .unwrap_or(if cond.starts_with('0') { 100 } else { hp_d });
                        let cur_stats = [
                            base_hp,
                            st.get("atk").and_then(|v| v.as_u64()).unwrap_or(0) as u16,
                            st.get("def").and_then(|v| v.as_u64()).unwrap_or(0) as u16,
                            st.get("spa").and_then(|v| v.as_u64()).unwrap_or(0) as u16,
                            st.get("spd").and_then(|v| v.as_u64()).unwrap_or(0) as u16,
                            st.get("spe").and_then(|v| v.as_u64()).unwrap_or(0) as u16,
                        ];
                        if cur_stats[1] > 0 && self.own_known_stats[mid as usize] != Some(cur_stats)
                        {
                            self.own_known_stats[mid as usize] = Some(cur_stats);
                            own_stats_updates.push((mid, cur_stats));
                        }
                    }
                }
            }
        }
        self.own_party_order = party_order.clone();

        // Reconcile exact own active PP against Showdown's authoritative `req.active[slot].moves`
        if let Some(active_arr) = req.get("active").and_then(|a| a.as_array()) {
            for (slot_i, info) in active_arr.iter().take(self.active_slots as usize).enumerate() {
                let Some(&mid) = active_mon_ids.get(slot_i) else { continue };
                if mid >= 6 {
                    continue;
                }
                if let Some(moves) = info.get("moves").and_then(|m| m.as_array()) {
                    if moves.len() == 1
                        && matches!(
                            moves[0].get("id").and_then(|v| v.as_str()),
                            Some("struggle") | Some("recharge")
                        )
                    {
                        continue;
                    }
                    for (ms, m) in moves.iter().take(4).enumerate() {
                        let mv_id = m.get("id").and_then(|v| v.as_str()).map(to_id).unwrap_or_default();
                        let Some(req_pp) = m.get("pp").and_then(|v| v.as_u64()).map(|x| x as u8) else {
                            continue;
                        };
                        let Some(req_maxpp) = m.get("maxpp").and_then(|v| v.as_u64()).map(|x| x as u8) else {
                            continue;
                        };
                        if mv_id.is_empty() {
                            continue;
                        }
                        if let Some((ref prev_id, prev_pp)) = self.own_move_pp[mid as usize][ms] {
                            if *prev_id == mv_id && prev_pp != req_pp {
                                let delta = (req_pp as i16 - prev_pp as i16).clamp(-64, 64) as i8;
                                out.push(PkAIEvent::PpChange {
                                    side: self.viewer_side,
                                    slot: slot_i as u8,
                                    mon_id: mid,
                                    move_id: mv_id.clone(),
                                    delta,
                                });
                            }
                        } else if req_pp != req_maxpp {
                            let delta = (req_pp as i16 - req_maxpp as i16).clamp(-64, 64) as i8;
                            out.push(PkAIEvent::PpChange {
                                side: self.viewer_side,
                                slot: slot_i as u8,
                                mon_id: mid,
                                move_id: mv_id.clone(),
                                delta,
                            });
                        }
                        self.own_move_pp[mid as usize][ms] = Some((mv_id, req_pp));
                    }
                }
            }
        }

        if req.get("wait").and_then(|v| v.as_bool()).unwrap_or(false) {
            return PkAIEvent::Request {
                turn: self.turn,
                phase: Phase::ForceSwitch,
                actor: self.viewer_side,
                needs_action: false,
                active_slots: self.active_slots,
                slot_requests: Vec::new(),
                legal_switch_mask: 0,
                legal_revive_mask: 0,
                active_mon_ids,
                brought_mon_ids: party_order,
                legal_actions: vec![PkAIAction::Noop],
                own_stats: own_stats_updates,
            };
        }

        if req
            .get("teamPreview")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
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
                legal_revive_mask: 0,
                active_mon_ids: Vec::new(),
                brought_mon_ids: Vec::new(),
                legal_actions: legal,
                own_stats: Vec::new(),
            };
        }

        if let Some(fs_arr) = req.get("forceSwitch").and_then(|v| v.as_array()) {
            let is_reviving = side_mons.is_some_and(|mons| {
                mons.iter()
                    .any(|p| p.get("reviving").and_then(|v| v.as_bool()).unwrap_or(false))
            });
            let mut slot_requests = Vec::new();
            for (slot_i, flag) in fs_arr.iter().take(2).enumerate() {
                let fs = flag.as_bool().unwrap_or(false);
                slot_requests.push(SlotRequest {
                    slot: slot_i as u8,
                    mon_id: active_mon_ids.get(slot_i).copied(),
                    force_switch: fs,
                    can_revive: fs && is_reviving,
                    ..Default::default()
                });
            }
            let mut legal = Vec::new();
            if self.active_slots == 1 {
                if is_reviving {
                    for mid in 0..6u8 {
                        if (legal_revive_mask & (1u8 << mid)) != 0 {
                            legal.push(PkAIAction::Revive {
                                slot: 0,
                                to_mon: mid,
                            });
                        }
                    }
                } else {
                    for mid in 0..6u8 {
                        if (legal_switch_mask & (1u8 << mid)) != 0 {
                            legal.push(PkAIAction::Switch {
                                slot: 0,
                                to_mon: mid,
                            });
                        }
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
                legal_switch_mask: if is_reviving { 0 } else { legal_switch_mask },
                legal_revive_mask: if is_reviving { legal_revive_mask } else { 0 },
                active_mon_ids,
                brought_mon_ids: party_order,
                legal_actions: legal,
                own_stats: own_stats_updates,
            };
        }

        let active_arr = req
            .get("active")
            .and_then(|a| a.as_array())
            .cloned()
            .unwrap_or_default();
        self.last_single_move_request = active_arr
            .first()
            .and_then(|info| info.get("moves"))
            .and_then(|m| m.as_array())
            .is_some_and(|m| m.len() == 1);

        let mut slot_requests = Vec::new();
        for (slot_i, info) in active_arr
            .iter()
            .take(self.active_slots as usize)
            .enumerate()
        {
            let can_mega = info
                .get("canMegaEvo")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let can_tera = info.get("canTerastallize").is_some();
            let mut trapped = info
                .get("trapped")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let mut legal_move_mask = 0u8;
            let mut can_struggle = false;
            if let Some(moves) = info.get("moves").and_then(|m| m.as_array()) {
                if moves.len() == 1
                    && moves[0].get("id").and_then(|v| v.as_str()) == Some("struggle")
                {
                    can_struggle = true;
                } else if moves.len() == 1
                    && moves[0].get("id").and_then(|v| v.as_str()) == Some("recharge")
                {
                    legal_move_mask = 1u8;
                    trapped = true;
                } else if moves.len() == 1 {
                    // Locked multi-turn move (Outrage/Thrash/Petal Dance/Raging Fury): map to actual move slot!
                    trapped = true;
                    let locked_id = moves[0]
                        .get("id")
                        .and_then(|v| v.as_str())
                        .map(to_id)
                        .unwrap_or_default();
                    let mapped_slot = active_mon_ids
                        .get(slot_i)
                        .and_then(|&mid| {
                            side_mons.and_then(|sm| {
                                sm.iter().find_map(|p| {
                                    let (_, _, norm) = parse_ident(p["ident"].as_str().unwrap_or(""));
                                    if self.ident_to_mon.get(&(self.viewer_side, norm)) == Some(&mid)
                                    {
                                        p.get("moves").and_then(|v| v.as_array()).and_then(|arr| {
                                            arr.iter()
                                                .position(|m| m.as_str().map(to_id).as_deref() == Some(locked_id.as_str()))
                                        })
                                    } else {
                                        None
                                    }
                                })
                            })
                        })
                        .unwrap_or(0);
                    if mapped_slot < 4 {
                        legal_move_mask |= 1u8 << mapped_slot;
                    }
                } else {
                    for (ms, m) in moves.iter().take(4).enumerate() {
                        if !m
                            .get("disabled")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false)
                        {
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
                can_revive: false,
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
            legal_revive_mask: 0,
            active_mon_ids,
            brought_mon_ids: party_order,
            legal_actions: legal,
            own_stats: own_stats_updates,
        }
    }
}
