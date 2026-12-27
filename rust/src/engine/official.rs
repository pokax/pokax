//! Reg M-D match lifecycle. The caller supplies monotonic elapsed milliseconds.
use super::{BattleCore, BattleEngine, Dex, Phase, Rng, RulesetConfig, TeamSet, ACT_SWITCH_BASE};
use crate::dex::to_id;
use std::{collections::HashSet, sync::Arc};

const PERSONAL: u64 = 420_000;
const PREVIEW: u64 = 90_000;
const DECISION: u64 = 55_000;
const DISCONNECT: u64 = 300_000;

#[derive(Clone, Debug, serde::Serialize)]
pub struct MatchClock {
    pub personal_ms: [u64; 2],
    pub decision_ms: [u64; 2],
    pub disconnect_ms: [u64; 2],
    pub connected: [bool; 2],
    pub match_ms: Option<u64>,
    #[serde(skip)]
    pub(super) choices: [Option<usize>; 2],
}

impl Dex {
    /// Validate against the pinned Champions format export before consuming any RNG.
    pub fn parse_reg_md_team(&self, text: &str) -> Result<Vec<TeamSet>, String> {
        let mut team = self.parse_team(text, 50)?;
        if team.len() != 6 {
            return Err("expected exactly 6 Pokémon".into());
        }
        let mut species = HashSet::new();
        let mut items = HashSet::new();
        let mut names = HashSet::new();
        for set in &mut team {
            let id = &set.species;
            let sp = &self.species[self
                .species_idx(id)
                .ok_or_else(|| format!("unavailable species: {id}"))?];
            if sp.restricted
                || sp.is_mega
                || sp.battle_only.is_some()
                || sp.required_item.as_ref().is_some_and(|it| it != &set.item)
            {
                return Err(format!("unavailable form: {id}"));
            }
            if !species.insert(&sp.base_species) {
                return Err(format!("Species Clause: {id}"));
            }
            let nick = to_id(&set.name);
            if nick != sp.base_species
                && nick != *id
                && (self.species_idx(&nick).is_some() || !names.insert(nick))
            {
                return Err(format!("Nickname Clause: {}", set.name));
            }
            if !set.item.is_empty() {
                if self.item_idx(&set.item).is_none() {
                    return Err(format!("unknown item: {}", set.item));
                }
                if !items.insert(&set.item) {
                    return Err(format!("Item Clause: {}", set.item));
                }
            }
            if !sp.abilities.contains(&set.ability) || self.ability_idx(&set.ability).is_none() {
                return Err(format!("illegal ability for {id}: {}", set.ability));
            }
            if !self.natures.contains_key(&set.nature) {
                return Err(format!("invalid nature for {id}"));
            }
            if !set.gender.is_empty()
                && ((!sp.gender.is_empty() && set.gender != sp.gender)
                    || (sp.gender.is_empty() && !matches!(set.gender.as_str(), "M" | "F")))
            {
                return Err(format!("invalid gender for {id}"));
            }
            if set.ivs != [31; 6] {
                return Err(format!("Champions requires all IVs to be 31 for {id}"));
            }
            if set.evs == [0; 6] && set.nature == "serious" {
                return Err(format!("uninvested SP with Serious nature for {id}"));
            }
            if set.evs.iter().any(|&v| v > 32)
                || set.evs.iter().map(|&v| u16::from(v)).sum::<u16>() > 66
            {
                return Err(format!("SP limit exceeded for {id}"));
            }
            if !(1..=4).contains(&set.moves.len()) {
                return Err(format!("expected 1–4 moves for {id}"));
            }
            let mut moves = HashSet::new();
            for mv in &set.moves {
                if !moves.insert(mv)
                    || self.move_idx(mv).is_none()
                    || !self.learnsets.get(id).is_some_and(|ls| ls.contains(mv))
                {
                    return Err(format!("illegal move for {id}: {mv}"));
                }
            }
            set.level = 50;
        }
        Ok(team)
    }
}

impl BattleEngine {
    pub fn new_official(
        dex: Arc<Dex>,
        config: RulesetConfig,
        teams: [&str; 2],
        rng: Rng,
        record_log: bool,
        match_ms: Option<u64>,
    ) -> Result<Self, String> {
        if config != RulesetConfig::champions_singles_reg_md(config.open_team_sheets)
            || !matches!(
                dex.format_id.as_str(),
                "gen9championsbssregmd" | "gen9championsbssregmdots"
            )
        {
            return Err("official matches require Champions Singles Reg M-D".into());
        }
        if match_ms == Some(0) {
            return Err("match duration must be positive".into());
        }
        let first = dex
            .parse_reg_md_team(teams[0])
            .map_err(|e| format!("p1: {e}"))?;
        let second = dex
            .parse_reg_md_team(teams[1])
            .map_err(|e| format!("p2: {e}"))?;
        let mut engine = Self::new_from_sets(dex, config, [first, second], rng, record_log)?;
        engine.clock = Some(Box::new(MatchClock {
            personal_ms: [PERSONAL; 2],
            decision_ms: [PREVIEW; 2],
            disconnect_ms: [DISCONNECT; 2],
            connected: [true; 2],
            match_ms,
            choices: [None; 2],
        }));
        Ok(engine)
    }

    pub fn match_clock(&self) -> Option<&MatchClock> {
        self.clock.as_deref()
    }

    fn live_clock(&mut self) -> Result<&mut MatchClock, String> {
        if self.state.phase == Phase::Terminal {
            return Err("match ended".into());
        }
        self.clock
            .as_deref_mut()
            .ok_or_else(|| "requires an official match".into())
    }

    pub fn set_connected(&mut self, side: usize, connected: bool) -> Result<(), String> {
        if side >= 2 {
            return Err("invalid side".into());
        }
        self.live_clock()?.connected[side] = connected;
        Ok(())
    }

    pub fn cancel_choice(&mut self, side: usize) -> Result<(), String> {
        let c = self.live_clock()?;
        if side >= 2
            || !c.connected[side]
            || c.decision_ms[side] == 0
            || c.choices[side].take().is_none()
        {
            return Err("no cancellable choice".into());
        }
        self.trackers[side].needs_action = true;
        if self.state.phase == Phase::TeamPreview {
            self.trackers[side].preview_mask = self.legal_preview_mask(side);
        } else {
            self.trackers[side].battle_mask = self.legal_battle_mask(side);
        }
        Ok(())
    }

    fn hold_choice(&mut self, side: usize, action: usize) -> Result<(), String> {
        self.live_clock()?.choices[side] = Some(action);
        let tracker = &mut self.trackers[side];
        tracker.needs_action = false;
        tracker.preview_mask.fill(false);
        tracker.battle_mask.fill(false);
        Ok(())
    }

    pub fn submit_choice(&mut self, side: usize, action: usize) -> Result<(), String> {
        if !self.needs_action(side) || !self.live_clock()?.connected[side] {
            return Err("not awaiting this player".into());
        }
        let legal = if self.state.phase == Phase::TeamPreview {
            self.legal_preview_mask(side).get(action).copied()
        } else {
            self.legal_battle_mask(side).get(action).copied()
        };
        if legal != Some(true) {
            return Err(format!("illegal choice {action}"));
        }
        self.hold_choice(side, action)?;
        self.resolve_choices()
    }

    fn resolve_choices(&mut self) -> Result<(), String> {
        if self.needs_action(0) || self.needs_action(1) {
            return Ok(());
        }
        let mut clock = self.clock.take().unwrap();
        let result = self.step_indices(clock.choices.map(|x| x.unwrap_or_default()));
        clock.choices = [None; 2];
        clock.decision_ms = clock.personal_ms.map(|ms| ms.min(DECISION));
        self.clock = Some(clock);
        result
    }

    fn default_choice(&self, side: usize) -> usize {
        if self.state.phase == Phase::TeamPreview {
            return 0;
        }
        let mask = self.legal_battle_mask(side);
        if self.state.phase == Phase::ForceSwitch {
            for &id in &self.state.sides[side].party_order {
                let i = ACT_SWITCH_BASE + id as usize;
                if mask[i] {
                    return i;
                }
            }
        }
        mask.iter().position(|&ok| ok).expect("actionable request")
    }

    /// Process deadlines in chronological order even when one update spans several requests.
    pub fn advance_time(&mut self, mut ms: u64) -> Result<(), String> {
        while ms > 0 && self.state.phase != Phase::Terminal {
            let waiting = [self.needs_action(0), self.needs_action(1)];
            let preview = self.state.phase == Phase::TeamPreview;
            let c = self.live_clock()?;
            let mut dt = ms.min(c.match_ms.unwrap_or(ms));
            for (s, &active) in waiting.iter().enumerate() {
                if active {
                    dt = dt.min(if c.connected[s] {
                        c.decision_ms[s]
                    } else {
                        c.disconnect_ms[s]
                    });
                }
            }
            ms -= dt;
            if let Some(left) = &mut c.match_ms {
                *left -= dt;
            }
            let mut lost = [false; 2];
            let mut auto = [false; 2];
            for (s, &active) in waiting.iter().enumerate() {
                if !active {
                    continue;
                }
                if !c.connected[s] {
                    c.disconnect_ms[s] -= dt;
                    lost[s] = c.disconnect_ms[s] == 0;
                } else {
                    c.decision_ms[s] -= dt;
                    if !preview {
                        c.personal_ms[s] -= dt;
                    }
                    lost[s] = c.personal_ms[s] == 0;
                    auto[s] = c.decision_ms[s] == 0;
                }
            }
            if lost[0] || lost[1] {
                self.conclude(
                    match lost {
                        [true, true] => None,
                        [true, false] => Some(1),
                        _ => Some(0),
                    },
                    "timeout",
                );
            } else if c.match_ms == Some(0) {
                self.conclude(self.judge_turn_limit_winner(), "timeout");
            } else if auto[0] || auto[1] {
                for (s, &expired) in auto.iter().enumerate() {
                    if expired {
                        let action = self.default_choice(s);
                        self.hold_choice(s, action)?;
                    }
                }
                self.resolve_choices()?;
            }
        }
        Ok(())
    }
}

impl<const N: usize> BattleCore<N> {
    pub fn forfeit(&mut self, side: usize) -> Result<(), String> {
        if side >= 2 || self.state.phase == Phase::Terminal {
            return Err("invalid side or finished battle".into());
        }
        self.conclude(Some(1 - side as u8), "forfeit");
        Ok(())
    }
}
