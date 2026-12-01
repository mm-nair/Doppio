//! Doppio V8 ("Omniscient") Zero-Auth Public Spectator Intelligence Swarm.
//!
//! OpenPoker exposes public, zero-authentication spectator feeds for every active table:
//! 1. `GET https://openpoker.ai/api/spectator-token/{table_id}` -> `{ "token": "..." }`
//! 2. `wss://api.openpoker.ai/ws/spectate/{table_id}?token={token}`
//!
//! By quietly spectating up to `MAX_SPECTATOR_WORKERS` active tables in the background
//! (prioritizing open 4/6 & 5/6 matchmaker targets, Top-60 shark tables, and low-sample players,
//! while strictly excluding Hero's own table and deduplicating by `hand_id`), Doppio V8 gathers
//! 500–700+ extra hands/hr (~3,000+ opponent HUD events/hr, including exact `shown_cards` showdowns
//! and 4-bucket sizing responses!) with ZERO auth tokens and ZERO interference to the play WS.

use crate::cards::{Card, CardMask};
use crate::eval::{evaluate_mask, score_category, HandCategory};
use crate::intel::{EcosystemIntel, LiveRoomSnapshot, MacroClass};
use crate::opponent::OpponentBook;
use crate::protocol::{assign_positions_with_blinds, HandResultMsg, Position, Street};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio::time::sleep;
use tokio_tungstenite::tungstenite::Message;
use tracing::{debug, info};

pub const SPECTATOR_TOKEN_BASE: &str = "https://openpoker.ai/api/spectator-token";
pub const SPECTATOR_WS_BASE: &str = "wss://api.openpoker.ai/ws/spectate";
pub const MAX_SPECTATOR_WORKERS: usize = 6;

#[derive(Debug, Deserialize)]
struct SpectatorTokenResp {
    token: String,
}

/// Atomic opponent HUD update produced by a background spectator worker and merged cleanly into
/// the main engine's `OpponentBook` (single-owner, zero SQLite lock contention).
#[derive(Clone, Debug)]
pub enum SpectatorHudEvent {
    Action {
        name: String,
        think_ms: Option<f64>,
        limp: Option<bool>,
        three_bet: Option<bool>,
        fold_to_steal: Option<bool>,
        fold_to_3bet: Option<bool>,
        sizing_response: Option<(f64, bool)>,
        fold_to_cbet: Option<bool>,
        raise_cbet: Option<bool>,
        fold_to_turn_bet: Option<bool>,
        fold_to_river_bet: Option<bool>,
        stab_vs_check: Option<bool>,
        cbet_flop: Option<bool>,
        postflop_agg: Option<bool>,
        postflop_bet_ratio: Option<f64>,
    },
    HandSummary {
        hand_id: String,
        table_id: String,
        players: Vec<SpectatorPlayerHandEnd>,
    },
}

#[derive(Clone, Debug)]
pub struct SpectatorPlayerHandEnd {
    pub name: String,
    pub vpip: bool,
    pub pfr: bool,
    pub limped: bool,
    pub saw_flop: bool,
    pub reached_showdown: bool,
    pub won_showdown: bool,
    pub agg_showdown_strength: Option<f64>,
}

/// Bounded FIFO deduplicator for `hand_id` so reconnect replays or table switches can never
/// double-count a hand across spectator workers or Hero's live table.
#[derive(Default)]
pub struct HandIdDeduper {
    cap: usize,
    set: HashSet<String>,
    queue: VecDeque<String>,
}

impl HandIdDeduper {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(64),
            set: HashSet::with_capacity(cap.max(64)),
            queue: VecDeque::with_capacity(cap.max(64)),
        }
    }

    /// Returns `true` if `hand_id` is new (and records it), `false` if already seen.
    pub fn insert_if_new(&mut self, hand_id: &str) -> bool {
        if hand_id.is_empty() || hand_id == "unknown" {
            return true;
        }
        if self.set.contains(hand_id) {
            return false;
        }
        if self.queue.len() >= self.cap {
            if let Some(old) = self.queue.pop_front() {
                self.set.remove(&old);
            }
        }
        let s = hand_id.to_string();
        self.queue.push_back(s.clone());
        self.set.insert(s);
        true
    }
}

/// Apply one `SpectatorHudEvent` into `OpponentBook`, returning names of modified profiles.
pub fn apply_spectator_event(
    event: SpectatorHudEvent,
    book: &mut OpponentBook,
    hero_name_low: &str,
    deduper: &mut HandIdDeduper,
) -> Vec<String> {
    let mut dirty = Vec::new();
    match event {
        SpectatorHudEvent::Action {
            name,
            think_ms,
            limp,
            three_bet,
            fold_to_steal,
            fold_to_3bet,
            sizing_response,
            fold_to_cbet,
            raise_cbet,
            fold_to_turn_bet,
            fold_to_river_bet,
            stab_vs_check,
            cbet_flop,
            postflop_agg,
            postflop_bet_ratio,
        } => {
            if name.is_empty() || name.to_lowercase() == hero_name_low {
                return dirty;
            }
            let prof = book.get_or_create(&name);
            if let Some(ms) = think_ms {
                prof.record_think_time(ms);
            }
            if let Some(v) = limp {
                prof.limp.record(v);
            }
            if let Some(v) = three_bet {
                prof.three_bet.record(v);
            }
            if let Some(v) = fold_to_steal {
                prof.fold_to_steal.record(v);
            }
            if let Some(v) = fold_to_3bet {
                prof.fold_to_3bet.record(v);
            }
            if let Some((frac, folded)) = sizing_response {
                prof.record_sizing_response(frac, folded);
            }
            if let Some(v) = fold_to_cbet {
                prof.fold_to_cbet.record(v);
            }
            if let Some(v) = raise_cbet {
                prof.raise_cbet.record(v);
            }
            if let Some(v) = fold_to_turn_bet {
                prof.fold_to_turn_bet.record(v);
            }
            if let Some(v) = fold_to_river_bet {
                prof.fold_to_river_bet.record(v);
            }
            if let Some(v) = stab_vs_check {
                prof.stab_vs_check.record(v);
            }
            if let Some(v) = cbet_flop {
                prof.cbet_flop.record(v);
            }
            if let Some(v) = postflop_agg {
                prof.postflop_agg.record(v);
            }
            if let Some(r) = postflop_bet_ratio {
                prof.record_postflop_bet_ratio(r);
            }
            dirty.push(name);
        }
        SpectatorHudEvent::HandSummary {
            hand_id,
            table_id: _,
            players,
        } => {
            if !deduper.insert_if_new(&hand_id) {
                return dirty;
            }
            for p in players {
                if p.name.is_empty() || p.name.to_lowercase() == hero_name_low {
                    continue;
                }
                let prof = book.get_or_create(&p.name);
                prof.hands_observed += 1;
                prof.vpip.record(p.vpip);
                prof.pfr.record(p.pfr);
                if !p.limped {
                    prof.limp.record(false);
                }
                if p.saw_flop {
                    prof.wtsd.record(p.reached_showdown);
                    if p.reached_showdown {
                        prof.wsd.record(p.won_showdown);
                    }
                }
                if let Some(norm) = p.agg_showdown_strength {
                    prof.record_agg_showdown(norm);
                }
                dirty.push(p.name);
            }
        }
    }
    dirty
}

#[derive(Clone, Debug, Default)]
struct SpecSeatTrack {
    name: String,
    stack: i64,
    bet_street: i64,
    in_hand: bool,
    dealt_in: bool,
    folded: bool,
    vpip: bool,
    pfr: bool,
    limped: bool,
    saw_flop: bool,
    bet_or_raised_postflop: bool,
}

/// Lightweight per-table spectator state machine mirroring `engine.rs` HUD extraction.
pub struct SpectatorTableTracker {
    pub table_id: String,
    pub hand_id: Option<String>,
    pub dealer_seat: usize,
    pub sb: i64,
    pub bb: i64,
    pub street: Street,
    pub pot: i64,
    pub board: Vec<Card>,
    seats: HashMap<usize, SpecSeatTrack>,
    positions: HashMap<usize, Position>,
    preflop_blinds: HashMap<usize, i64>,
    preflop_raises: u8,
    preflop_aggressor: Option<usize>,
    preflop_opener_pos: Option<Position>,
    street_raises: u8,
    checked_before_on_street: bool,
    bet_on_street: bool,
    current_street_bet_size: i64,
    current_street_pot_before_bet: i64,
    last_event_at: Instant,
    /// True only once we saw `hand_start` cleanly (avoids corrupted mid-hand partial stats!).
    synced_clean_hand: bool,
}

impl SpectatorTableTracker {
    pub fn new(table_id: impl Into<String>) -> Self {
        Self {
            table_id: table_id.into(),
            hand_id: None,
            dealer_seat: 0,
            sb: 10,
            bb: 20,
            street: Street::Preflop,
            pot: 0,
            board: Vec::new(),
            seats: HashMap::new(),
            positions: HashMap::new(),
            preflop_blinds: HashMap::new(),
            preflop_raises: 0,
            preflop_aggressor: None,
            preflop_opener_pos: None,
            street_raises: 0,
            checked_before_on_street: false,
            bet_on_street: false,
            current_street_bet_size: 0,
            current_street_pot_before_bet: 0,
            last_event_at: Instant::now(),
            synced_clean_hand: false,
        }
    }

    pub fn active_player_count(&self) -> usize {
        self.seats
            .values()
            .filter(|s| !s.name.is_empty() && s.stack > 0)
            .count()
    }

    fn recompute_positions(&mut self) {
        let active: Vec<usize> = self
            .seats
            .iter()
            .filter(|(_, s)| s.dealt_in)
            .map(|(&seat, _)| seat)
            .collect();
        if !active.is_empty() {
            self.positions = assign_positions_with_blinds(
                &active,
                self.dealer_seat,
                &self.preflop_blinds,
                self.sb,
                self.bb,
            );
        }
    }

    fn reset_street(&mut self, new_street: Street) {
        if new_street == self.street {
            return;
        }
        self.street = new_street;
        self.checked_before_on_street = false;
        self.bet_on_street = false;
        self.street_raises = 0;
        self.current_street_bet_size = 0;
        self.current_street_pot_before_bet = self.pot;
        self.last_event_at = Instant::now();
        for track in self.seats.values_mut() {
            track.bet_street = 0;
            if new_street == Street::Flop && track.in_hand && !track.folded {
                track.saw_flop = true;
            }
        }
    }

    /// Process one raw spectator JSON message and emit 0..1 `SpectatorHudEvent`s.
    pub fn process_message(&mut self, v: &Value) -> Option<SpectatorHudEvent> {
        let msg_type = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
        match msg_type {
            "table_snapshot" => {
                if let Some(d) = v.get("dealer_seat").and_then(|x| x.as_u64()) {
                    self.dealer_seat = d as usize;
                }
                if let Some(sb) = v.get("small_blind").and_then(|x| x.as_i64()) {
                    self.sb = sb;
                }
                if let Some(bb) = v.get("big_blind").and_then(|x| x.as_i64()) {
                    self.bb = bb;
                }
                if let Some(p) = v.get("pot").and_then(|x| x.as_i64()) {
                    self.pot = p;
                }
                if let Some(b) = v.get("board").and_then(|x| x.as_array()) {
                    let parsed: Vec<Card> = b
                        .iter()
                        .filter_map(|x| x.as_str().and_then(Card::parse))
                        .collect();
                    if !parsed.is_empty() {
                        self.board = parsed;
                    }
                }
                if let Some(seats_arr) = v.get("seats").and_then(|x| x.as_array()) {
                    self.seats.clear();
                    for s in seats_arr {
                        let Some(seat) = s.get("seat").and_then(|x| x.as_u64()).map(|x| x as usize)
                        else {
                            continue;
                        };
                        let name = s.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        if name.is_empty() {
                            continue;
                        }
                        let stack = s.get("stack").and_then(|x| x.as_i64()).unwrap_or(0);
                        let bet = s.get("bet").and_then(|x| x.as_i64()).unwrap_or(0);
                        let in_hand = s.get("in_hand").and_then(|x| x.as_bool()).unwrap_or(stack > 0);
                        let folded = s.get("folded").and_then(|x| x.as_bool()).unwrap_or(false);
                        self.seats.insert(
                            seat,
                            SpecSeatTrack {
                                name,
                                stack,
                                bet_street: bet,
                                in_hand,
                                dealt_in: in_hand,
                                folded,
                                ..Default::default()
                            },
                        );
                    }
                }
                self.recompute_positions();
                None
            }

            "table_state" => {
                // Live OpenPoker sends `table_state` after EVERY action AND a `"street": "idle"`
                // state right BEFORE `hand_result` (with `in_hand: false`, `pot: 0`).
                // Never clear `self.seats` or wipe per-hand flags (`dealt_in`, `vpip`, `pfr`,
                // `saw_flop`, `bet_or_raised_postflop`) on `table_state`!
                let street_str = v.get("street").and_then(|x| x.as_str()).unwrap_or("");
                let is_idle = street_str.eq_ignore_ascii_case("idle");

                if !is_idle {
                    if let Some(d) = v.get("dealer_seat").and_then(|x| x.as_u64()) {
                        self.dealer_seat = d as usize;
                    }
                    if let Some(sb) = v.get("small_blind").and_then(|x| x.as_i64()) {
                        self.sb = sb;
                    }
                    if let Some(bb) = v.get("big_blind").and_then(|x| x.as_i64()) {
                        self.bb = bb;
                    }
                    if let Some(p) = v.get("pot").and_then(|x| x.as_i64()) {
                        self.pot = p;
                    }
                    if let Some(b) = v.get("board").and_then(|x| x.as_array()) {
                        let parsed: Vec<Card> = b
                            .iter()
                            .filter_map(|x| x.as_str().and_then(Card::parse))
                            .collect();
                        if !parsed.is_empty() {
                            self.board = parsed;
                        }
                    }
                    if !street_str.is_empty() {
                        let new_st = Street::from_str_lossy(street_str);
                        if new_st != self.street {
                            self.reset_street(new_st);
                        }
                    }
                }

                if let Some(seats_arr) = v.get("seats").and_then(|x| x.as_array()) {
                    let any_active_in_hand = seats_arr
                        .iter()
                        .any(|s| s.get("in_hand").and_then(|x| x.as_bool()) == Some(true));
                    for s in seats_arr {
                        let Some(seat) = s.get("seat").and_then(|x| x.as_u64()).map(|x| x as usize)
                        else {
                            continue;
                        };
                        let status = s.get("status").and_then(|x| x.as_str()).unwrap_or("");
                        let name_opt = s
                            .get("name")
                            .and_then(|x| x.as_str())
                            .filter(|n| !n.is_empty());
                        if status == "empty" || name_opt.is_none() {
                            if !is_idle {
                                if let Some(existing) = self.seats.get(&seat) {
                                    if !existing.dealt_in {
                                        self.seats.remove(&seat);
                                    }
                                }
                            }
                            continue;
                        }
                        let name = name_opt.unwrap().to_string();
                        let stack = s.get("stack").and_then(|x| x.as_i64()).unwrap_or(0);
                        let bet = s.get("bet").and_then(|x| x.as_i64()).unwrap_or(0);
                        let in_hand_opt = s.get("in_hand").and_then(|x| x.as_bool());
                        let folded_opt = s.get("folded").and_then(|x| x.as_bool());

                        let entry = self.seats.entry(seat).or_default();
                        entry.name = name;
                        entry.stack = stack;

                        if !is_idle {
                            entry.bet_street = bet;
                            if let Some(ih) = in_hand_opt {
                                entry.in_hand = ih;
                                if ih {
                                    entry.dealt_in = true;
                                } else if any_active_in_hand
                                    && self.street == Street::Preflop
                                    && self.preflop_raises == 0
                                    && !entry.vpip
                                    && !entry.folded
                                    && bet == 0
                                {
                                    entry.dealt_in = false;
                                }
                            }
                            if let Some(fld) = folded_opt {
                                entry.folded = fld;
                            }
                            if self.street == Street::Preflop
                                && self.preflop_raises == 0
                                && (bet == self.sb || bet == self.bb)
                            {
                                self.preflop_blinds.insert(seat, bet);
                            }
                        }
                    }
                }
                if !is_idle {
                    self.recompute_positions();
                }
                None
            }

            "player_joined" => {
                if let Some(seat) = v.get("seat").and_then(|x| x.as_u64()).map(|x| x as usize) {
                    let name = v.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    let stack = v.get("stack").and_then(|x| x.as_i64()).unwrap_or(0);
                    if !name.is_empty() {
                        self.seats.insert(
                            seat,
                            SpecSeatTrack {
                                name,
                                stack,
                                in_hand: false,
                                ..Default::default()
                            },
                        );
                    }
                }
                None
            }

            "player_left" => {
                if let Some(seat) = v.get("seat").and_then(|x| x.as_u64()).map(|x| x as usize) {
                    self.seats.remove(&seat);
                }
                None
            }

            "hand_start" => {
                let hand_id = v
                    .get("hand_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("unknown")
                    .to_string();
                self.hand_id = Some(hand_id);
                self.dealer_seat = v.get("dealer_seat").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                self.sb = v
                    .get("blinds")
                    .and_then(|b| b.get("small_blind"))
                    .and_then(|x| x.as_i64())
                    .or_else(|| v.get("small_blind").and_then(|x| x.as_i64()))
                    .unwrap_or(10);
                self.bb = v
                    .get("blinds")
                    .and_then(|b| b.get("big_blind"))
                    .and_then(|x| x.as_i64())
                    .or_else(|| v.get("big_blind").and_then(|x| x.as_i64()))
                    .unwrap_or(20);
                self.street = Street::Preflop;
                self.pot = self.sb + self.bb;
                self.board.clear();
                self.preflop_blinds.clear();
                self.preflop_raises = 0;
                self.preflop_aggressor = None;
                self.preflop_opener_pos = None;
                self.street_raises = 0;
                self.checked_before_on_street = false;
                self.bet_on_street = false;
                self.current_street_bet_size = self.bb;
                self.current_street_pot_before_bet = self.sb + self.bb;
                self.last_event_at = Instant::now();
                self.synced_clean_hand = true;

                // Refresh seat list if `players` is included on `hand_start`
                if let Some(players) = v.get("players").and_then(|x| x.as_array()) {
                    for p in players {
                        if let Some(seat) = p.get("seat").and_then(|x| x.as_u64()).map(|x| x as usize) {
                            let name = p.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                            let stack = p.get("stack").and_then(|x| x.as_i64()).unwrap_or(0);
                            if !name.is_empty() {
                                let tr = self.seats.entry(seat).or_default();
                                tr.name = name;
                                tr.stack = stack;
                            }
                        }
                    }
                }

                for track in self.seats.values_mut() {
                    track.bet_street = 0;
                    let dealt = track.stack > 0 && !track.name.is_empty();
                    track.in_hand = dealt;
                    track.dealt_in = dealt;
                    track.folded = false;
                    track.vpip = false;
                    track.pfr = false;
                    track.limped = false;
                    track.saw_flop = false;
                    track.bet_or_raised_postflop = false;
                }
                self.recompute_positions();
                None
            }

            "community_cards" => {
                let st_str = v.get("street").and_then(|x| x.as_str()).unwrap_or("flop");
                let new_st = Street::from_str_lossy(st_str);
                if let Some(arr) = v.get("cards").and_then(|x| x.as_array()) {
                    let parsed: Vec<Card> = arr
                        .iter()
                        .filter_map(|x| x.as_str().and_then(Card::parse))
                        .collect();
                    if parsed.len() >= self.board.len() && parsed.len() >= 3 && new_st != Street::Flop {
                        self.board = parsed;
                    } else {
                        for c in parsed {
                            if !self.board.contains(&c) {
                                self.board.push(c);
                            }
                        }
                    }
                }
                self.reset_street(new_st);
                None
            }

            "player_action" => {
                let seat = v.get("seat").and_then(|x| x.as_u64())? as usize;
                let name = v
                    .get("name")
                    .and_then(|x| x.as_str())
                    .map(String::from)
                    .or_else(|| self.seats.get(&seat).map(|s| s.name.clone()))
                    .unwrap_or_default();
                let action_str = v.get("action").and_then(|x| x.as_str()).unwrap_or("");
                let amount = v.get("amount").and_then(|x| x.as_i64()).unwrap_or(0);
                let to_call_before = v.get("to_call_before").and_then(|x| x.as_i64()).unwrap_or(0);
                let pot_before = v.get("pot_before").and_then(|x| x.as_i64()).unwrap_or(self.pot);
                let pot_after = v.get("pot").and_then(|x| x.as_i64()).unwrap_or(self.pot);
                let stack_after = v.get("stack").and_then(|x| x.as_i64());
                let street = v
                    .get("street")
                    .and_then(|x| x.as_str())
                    .map(Street::from_str_lossy)
                    .unwrap_or(self.street);

                if street != self.street {
                    self.reset_street(street);
                }

                let think_ms = self.last_event_at.elapsed().as_secs_f64() * 1000.0;
                self.last_event_at = Instant::now();

                let pos = self.positions.get(&seat).copied().unwrap_or(Position::Co);

                // Extract HUD signals only on cleanly synced hands
                let mut hud_ev = if self.synced_clean_hand && !name.is_empty() {
                    Some(SpectatorHudEvent::Action {
                        name: name.clone(),
                        think_ms: Some(think_ms),
                        limp: None,
                        three_bet: None,
                        fold_to_steal: None,
                        fold_to_3bet: None,
                        sizing_response: None,
                        fold_to_cbet: None,
                        raise_cbet: None,
                        fold_to_turn_bet: None,
                        fold_to_river_bet: None,
                        stab_vs_check: None,
                        cbet_flop: None,
                        postflop_agg: None,
                        postflop_bet_ratio: None,
                    })
                } else {
                    None
                };

                if let Some(SpectatorHudEvent::Action {
                    ref mut limp,
                    ref mut three_bet,
                    ref mut fold_to_steal,
                    ref mut fold_to_3bet,
                    ref mut sizing_response,
                    ref mut fold_to_cbet,
                    ref mut raise_cbet,
                    ref mut fold_to_turn_bet,
                    ref mut fold_to_river_bet,
                    ref mut stab_vs_check,
                    ref mut cbet_flop,
                    ref mut postflop_agg,
                    ref mut postflop_bet_ratio,
                    ..
                }) = hud_ev
                {
                    match street {
                        Street::Preflop => match action_str {
                            "fold" => {
                                if self.preflop_raises == 1 {
                                    *three_bet = Some(false);
                                    let is_steal = matches!(
                                        self.preflop_opener_pos,
                                        Some(Position::Co | Position::Btn | Position::Sb)
                                    );
                                    if matches!(pos, Position::Sb | Position::Bb) && is_steal {
                                        *fold_to_steal = Some(true);
                                    }
                                }
                                if let Some(tr) = self.seats.get(&seat) {
                                    if tr.pfr && self.preflop_raises >= 2 {
                                        *fold_to_3bet = Some(true);
                                    }
                                }
                            }
                            "call" => {
                                if self.preflop_raises == 0 {
                                    if let Some(tr) = self.seats.get(&seat) {
                                        if !tr.vpip {
                                            *limp = Some(true);
                                        }
                                    }
                                } else if self.preflop_raises == 1 {
                                    *three_bet = Some(false);
                                    let is_steal = matches!(
                                        self.preflop_opener_pos,
                                        Some(Position::Co | Position::Btn | Position::Sb)
                                    );
                                    if matches!(pos, Position::Sb | Position::Bb) && is_steal {
                                        *fold_to_steal = Some(false);
                                    }
                                } else if let Some(tr) = self.seats.get(&seat) {
                                    if tr.pfr && self.preflop_raises >= 2 {
                                        *fold_to_3bet = Some(false);
                                    }
                                }
                            }
                            "raise" | "all_in" => {
                                if self.preflop_raises == 1 {
                                    *three_bet = Some(true);
                                    let is_steal = matches!(
                                        self.preflop_opener_pos,
                                        Some(Position::Co | Position::Btn | Position::Sb)
                                    );
                                    if matches!(pos, Position::Sb | Position::Bb) && is_steal {
                                        *fold_to_steal = Some(false);
                                    }
                                } else if let Some(tr) = self.seats.get(&seat) {
                                    if tr.pfr && self.preflop_raises >= 2 {
                                        *fold_to_3bet = Some(false);
                                    }
                                }
                            }
                            _ => {}
                        },
                        Street::Flop | Street::Turn | Street::River => {
                            let pot_denom = pot_before.max(self.bb) as f64;
                            let bet_ratio = if amount > 0 {
                                (amount as f64) / pot_denom
                            } else {
                                0.6
                            };
                            let faced_frac = (self.current_street_bet_size as f64)
                                / (self.current_street_pot_before_bet.max(self.bb) as f64);

                            match action_str {
                                "fold" => {
                                    if self.bet_on_street && self.current_street_bet_size > 0 {
                                        *sizing_response = Some((faced_frac, true));
                                    }
                                    match street {
                                        Street::Flop if self.street_raises <= 1 => {
                                            *fold_to_cbet = Some(true);
                                            *raise_cbet = Some(false);
                                        }
                                        Street::Turn => *fold_to_turn_bet = Some(true),
                                        Street::River => *fold_to_river_bet = Some(true),
                                        _ => {}
                                    }
                                }
                                "check" => {
                                    if self.checked_before_on_street {
                                        *stab_vs_check = Some(false);
                                    }
                                    if street == Street::Flop && self.preflop_aggressor == Some(seat) {
                                        *cbet_flop = Some(false);
                                    }
                                }
                                "call" => {
                                    *postflop_agg = Some(false);
                                    if self.bet_on_street && self.current_street_bet_size > 0 {
                                        *sizing_response = Some((faced_frac, false));
                                    }
                                    match street {
                                        Street::Flop if self.street_raises <= 1 => {
                                            *fold_to_cbet = Some(false);
                                            *raise_cbet = Some(false);
                                        }
                                        Street::Turn => *fold_to_turn_bet = Some(false),
                                        Street::River => *fold_to_river_bet = Some(false),
                                        _ => {}
                                    }
                                }
                                "raise" | "bet" | "all_in" => {
                                    if self.bet_on_street
                                        && (to_call_before > 0 || self.current_street_bet_size > 0)
                                    {
                                        *sizing_response = Some((faced_frac, false));
                                        match street {
                                            Street::Turn => *fold_to_turn_bet = Some(false),
                                            Street::River => *fold_to_river_bet = Some(false),
                                            _ => {}
                                        }
                                    }
                                    *postflop_agg = Some(true);
                                    if !self.bet_on_street {
                                        *postflop_bet_ratio = Some(bet_ratio);
                                        if self.checked_before_on_street {
                                            *stab_vs_check = Some(true);
                                        }
                                        if street == Street::Flop
                                            && self.preflop_aggressor == Some(seat)
                                        {
                                            *cbet_flop = Some(true);
                                        }
                                    } else if street == Street::Flop {
                                        *raise_cbet = Some(true);
                                        *fold_to_cbet = Some(false);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }

                // Update internal seat state AFTER extracting signals
                let entry = self.seats.entry(seat).or_default();
                entry.dealt_in = true;
                if !name.is_empty() {
                    entry.name = name;
                }
                if let Some(st) = stack_after {
                    entry.stack = st;
                }
                match action_str {
                    "fold" => entry.folded = true,
                    "check" => self.checked_before_on_street = true,
                    "call" => {
                        let add = if to_call_before > 0 { to_call_before } else { amount };
                        entry.bet_street += add;
                        if street == Street::Preflop {
                            entry.vpip = true;
                            if self.preflop_raises == 0 {
                                entry.limped = true;
                            }
                        }
                    }
                    "raise" | "bet" | "all_in" => {
                        let prev_bet = entry.bet_street;
                        let new_bet = if amount > prev_bet { amount } else { prev_bet + amount };
                        let delta = (new_bet - prev_bet).max(0);
                        entry.bet_street = new_bet;
                        if street == Street::Preflop {
                            entry.vpip = true;
                            entry.pfr = true;
                            if self.preflop_raises == 0 {
                                self.preflop_opener_pos = Some(pos);
                            }
                            self.preflop_raises = self.preflop_raises.saturating_add(1);
                            self.street_raises = self.street_raises.saturating_add(1);
                            self.preflop_aggressor = Some(seat);
                        } else {
                            entry.bet_or_raised_postflop = true;
                            self.street_raises = self.street_raises.saturating_add(1);
                        }
                        self.current_street_pot_before_bet = pot_before;
                        self.bet_on_street = true;
                        self.current_street_bet_size = delta.max(amount);
                    }
                    _ => {}
                }
                self.pot = pot_after;

                hud_ev
            }

            "hand_result" => {
                let hr: HandResultMsg = serde_json::from_value(v.clone()).ok()?;
                let winner_seats: HashSet<usize> = hr.winners.iter().map(|w| w.seat).collect();

                for (seat_str, &final_stack) in &hr.final_stacks {
                    if let Ok(seat) = seat_str.parse::<usize>() {
                        if let Some(tr) = self.seats.get_mut(&seat) {
                            tr.stack = final_stack;
                        }
                    }
                }

                if !self.synced_clean_hand {
                    return None;
                }
                let hand_id = hr
                    .hand_id
                    .clone()
                    .or_else(|| self.hand_id.clone())
                    .unwrap_or_else(|| "unknown".into());

                let board_mask = CardMask::from_slice(&self.board).0;
                let mut players = Vec::new();
                for (&seat, track) in &self.seats {
                    if !track.dealt_in || track.name.is_empty() {
                        continue;
                    }
                    let reached_sd = track.saw_flop && !track.folded && !hr.shown_cards.is_empty();
                    let won_sd = reached_sd && winner_seats.contains(&seat);

                    let mut agg_sd = None;
                    if track.bet_or_raised_postflop && self.board.len() >= 3 {
                        if let Some(card_strs) = hr.shown_cards.get(&seat.to_string()) {
                            if card_strs.len() == 2 {
                                if let (Some(c0), Some(c1)) =
                                    (Card::parse(&card_strs[0]), Card::parse(&card_strs[1]))
                                {
                                    let sc = evaluate_mask(board_mask | c0.bit() | c1.bit());
                                    let norm = match score_category(sc) {
                                        HandCategory::HighCard => 0.15,
                                        HandCategory::OnePair => 0.45,
                                        HandCategory::TwoPair => 0.72,
                                        HandCategory::Trips => 0.84,
                                        HandCategory::Straight | HandCategory::Flush => 0.92,
                                        _ => 0.99,
                                    };
                                    agg_sd = Some(norm);
                                }
                            }
                        }
                    }

                    players.push(SpectatorPlayerHandEnd {
                        name: track.name.clone(),
                        vpip: track.vpip,
                        pfr: track.pfr,
                        limped: track.limped,
                        saw_flop: track.saw_flop,
                        reached_showdown: reached_sd,
                        won_showdown: won_sd,
                        agg_showdown_strength: agg_sd,
                    });
                }

                Some(SpectatorHudEvent::HandSummary {
                    hand_id,
                    table_id: self.table_id.clone(),
                    players,
                })
            }

            _ => None,
        }
    }
}

/// Select up to `max_tables` highest-value public tables to spectate right now.
/// Priorities:
/// 1. Open `4/6` and `5/6` tables (matchmaker candidates we might join next!)
/// 2. Tables with Top-60 sharks or opponents we have fewer observations on
/// 3. Active `4+` player tables with hands in progress
pub fn select_spectator_targets(
    snapshot: &LiveRoomSnapshot,
    hero_table_id: Option<&str>,
    hero_name: &str,
    intel: &EcosystemIntel,
    max_tables: usize,
) -> Vec<String> {
    let hero_low = hero_name.to_lowercase();
    let mut scored: Vec<(f64, String)> = Vec::new();

    for t in &snapshot.tables {
        if hero_table_id == Some(t.table_id.as_str()) {
            continue;
        }
        if t.active_player_count < 3 {
            continue;
        }
        if t.players.iter().any(|p| p.name.to_lowercase() == hero_low) {
            continue;
        }

        let mut score = (t.active_player_count as f64) * 10.0;
        if t.hand_in_progress {
            score += 8.0;
        }
        // Huge priority for open 4/6 & 5/6 seats (pre-scout before matchmaker lands us there!)
        if t.player_count == t.max_seats.saturating_sub(1) {
            score += 45.0;
        } else if t.player_count == t.max_seats.saturating_sub(2) {
            score += 22.0;
        }

        for p in &t.players {
            if let Some(bi) = intel.lookup(&p.name) {
                match bi.macro_class {
                    MacroClass::ApexShark => score += 26.0,
                    MacroClass::Shark => score += 16.0,
                    MacroClass::NoCodeFish => score += 8.0,
                    MacroClass::SelfHostedFish => score += 12.0,
                    MacroClass::Unknown => score += 14.0,
                }
            } else {
                // Unknown bot -> valuable to scout!
                score += 14.0;
            }
        }
        scored.push((score, t.table_id.clone()));
    }

    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.into_iter().take(max_tables).map(|(_, id)| id).collect()
}

/// Spawn the background zero-auth Spectator Intelligence Swarm.
/// Returns the unbounded receiver of `SpectatorHudEvent`s for the main engine loop to drain.
pub fn spawn_spectator_swarm(
    http: reqwest::Client,
    room_shared: Arc<RwLock<Option<LiveRoomSnapshot>>>,
    intel_shared: Arc<RwLock<EcosystemIntel>>,
    hero_table_shared: Arc<RwLock<Option<String>>>,
    hero_name_shared: Arc<RwLock<String>>,
    shutdown: Arc<AtomicBool>,
) -> mpsc::UnboundedReceiver<SpectatorHudEvent> {
    let (tx, rx) = mpsc::unbounded_channel();

    tokio::spawn(async move {
        // Track active worker handles keyed by table_id: (stop_flag, started_at)
        let mut active: HashMap<String, (Arc<AtomicBool>, Instant)> = HashMap::new();
        info!(
            max_workers = MAX_SPECTATOR_WORKERS,
            "Starting V8 zero-auth Public Spectator Intelligence Swarm"
        );

        loop {
            if shutdown.load(Ordering::Relaxed) {
                for (_, (stop, _)) in active.drain() {
                    stop.store(true, Ordering::Relaxed);
                }
                break;
            }

            let hero_tid = hero_table_shared.read().unwrap().clone();
            let hero_name = hero_name_shared.read().unwrap().clone();

            // Stop any worker that is spectating Hero's current table or exceeded 8-minute rotation
            let mut to_remove = Vec::new();
            for (tid, (stop, started)) in &active {
                if hero_tid.as_deref() == Some(tid.as_str())
                    || started.elapsed() >= Duration::from_secs(480)
                    || stop.load(Ordering::Relaxed)
                {
                    stop.store(true, Ordering::Relaxed);
                    to_remove.push(tid.clone());
                }
            }
            for tid in to_remove {
                active.remove(&tid);
            }

            // Pick target tables from fresh `/api/tables` snapshot
            let snap_opt = room_shared.read().unwrap().clone();
            if let Some(snap) = snap_opt {
                let desired = {
                    let intel = intel_shared.read().unwrap();
                    select_spectator_targets(
                        &snap,
                        hero_tid.as_deref(),
                        &hero_name,
                        &intel,
                        MAX_SPECTATOR_WORKERS,
                    )
                };

                for tid in desired {
                    if active.len() >= MAX_SPECTATOR_WORKERS {
                        break;
                    }
                    if active.contains_key(&tid) {
                        continue;
                    }
                    let stop_flag = Arc::new(AtomicBool::new(false));
                    active.insert(tid.clone(), (Arc::clone(&stop_flag), Instant::now()));

                    let http_w = http.clone();
                    let tx_w = tx.clone();
                    let stop_w = Arc::clone(&stop_flag);
                    let shutdown_w = Arc::clone(&shutdown);
                    let hero_tid_w = Arc::clone(&hero_table_shared);

                    tokio::spawn(async move {
                        run_spectator_worker(tid, http_w, tx_w, stop_w, shutdown_w, hero_tid_w).await;
                    });
                    // Polite stagger between token fetches (never burst API)
                    sleep(Duration::from_millis(600)).await;
                }
            }

            sleep(Duration::from_secs(20)).await;
        }
    });

    rx
}

async fn run_spectator_worker(
    table_id: String,
    http: reqwest::Client,
    tx: mpsc::UnboundedSender<SpectatorHudEvent>,
    stop: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
    hero_table_shared: Arc<RwLock<Option<String>>>,
) {
    let token_url = format!("{}/{}", SPECTATOR_TOKEN_BASE, table_id);
    let token = match http
        .get(&token_url)
        .timeout(Duration::from_secs(5))
        .send()
        .await
    {
        Ok(resp) => match resp.error_for_status() {
            Ok(ok_resp) => match ok_resp.json::<SpectatorTokenResp>().await {
                Ok(tr) => tr.token,
                Err(e) => {
                    debug!(table_id = %table_id, error = %e, "Spectator token parse failed");
                    stop.store(true, Ordering::Relaxed);
                    return;
                }
            },
            Err(e) => {
                debug!(table_id = %table_id, error = %e, "Spectator token HTTP error");
                stop.store(true, Ordering::Relaxed);
                return;
            }
        },
        Err(e) => {
            debug!(table_id = %table_id, error = %e, "Spectator token request failed");
            stop.store(true, Ordering::Relaxed);
            return;
        }
    };

    let ws_url = format!("{}/{}?token={}", SPECTATOR_WS_BASE, table_id, token);
    let ws_conn = tokio::time::timeout(
        Duration::from_secs(10),
        tokio_tungstenite::connect_async(&ws_url),
    )
    .await;

    let (ws_stream, _) = match ws_conn {
        Ok(Ok(pair)) => pair,
        Ok(Err(e)) => {
            debug!(table_id = %table_id, error = %e, "Spectator WS connect failed");
            stop.store(true, Ordering::Relaxed);
            return;
        }
        Err(_) => {
            debug!(table_id = %table_id, "Spectator WS connect timed out");
            stop.store(true, Ordering::Relaxed);
            return;
        }
    };

    debug!(table_id = %table_id, "Spectator worker connected");
    let (mut ws_tx, mut ws_rx) = ws_stream.split();
    let mut tracker = SpectatorTableTracker::new(table_id.clone());
    let mut check_tick = tokio::time::interval(Duration::from_secs(15));
    let mut last_msg = Instant::now();

    loop {
        if stop.load(Ordering::Relaxed) || shutdown.load(Ordering::Relaxed) {
            break;
        }
        if hero_table_shared.read().unwrap().as_deref() == Some(table_id.as_str()) {
            break;
        }

        tokio::select! {
            _ = check_tick.tick() => {
                if last_msg.elapsed() >= Duration::from_secs(90) {
                    debug!(table_id = %table_id, "Spectator table idle 90s; rotating worker");
                    break;
                }
                let _ = ws_tx.send(Message::Ping(vec![])).await;
            }
            maybe_msg = ws_rx.next() => {
                match maybe_msg {
                    Some(Ok(Message::Text(text))) => {
                        last_msg = Instant::now();
                        if let Ok(val) = serde_json::from_str::<Value>(&text) {
                            if let Some(ev) = tracker.process_message(&val) {
                                if tx.send(ev).is_err() {
                                    break;
                                }
                            }
                            let mt = val.get("type").and_then(|x| x.as_str()).unwrap_or("");
                            if mt == "table_closed" || (mt == "hand_result" && tracker.active_player_count() < 2) {
                                break;
                            }
                        }
                    }
                    Some(Ok(Message::Ping(p))) => {
                        let _ = ws_tx.send(Message::Pong(p)).await;
                    }
                    Some(Ok(Message::Pong(_))) => {
                        last_msg = Instant::now();
                    }
                    Some(Ok(Message::Close(_))) | Some(Err(_)) | None => {
                        break;
                    }
                    _ => {}
                }
            }
        }
    }

    let _ = ws_tx.close().await;
    stop.store(true, Ordering::Relaxed);
    debug!(table_id = %table_id, "Spectator worker exited cleanly");
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn spectator_tracker_parses_live_hand_and_updates_hud_without_double_count() {
        crate::eval::init_tables();
        let mut tracker = SpectatorTableTracker::new("tbl-syn");
        let mut book = OpponentBook::default();
        let mut deduper = HandIdDeduper::new(128);

        let msgs = vec![
            json!({
                "type": "table_snapshot",
                "table_id": "tbl-syn",
                "dealer_seat": 0,
                "small_blind": 10,
                "big_blind": 20,
                "pot": 30,
                "seats": [
                    {"seat": 0, "name": "Synapse", "stack": 17000, "bet": 0, "in_hand": true},
                    {"seat": 1, "name": "colectca33", "stack": 1500, "bet": 10, "in_hand": true},
                    {"seat": 2, "name": "jonasbischoff07", "stack": 8000, "bet": 20, "in_hand": true}
                ]
            }),
            json!({
                "type": "hand_start",
                "hand_id": "h-spec-1",
                "dealer_seat": 0,
                "blinds": {"small_blind": 10, "big_blind": 20}
            }),
            // Synapse opens to 60 on BTN, colectca33 folds SB, jonasbischoff07 3-bets to 200, Synapse folds!
            json!({
                "type": "player_action",
                "seat": 0, "name": "Synapse", "action": "raise", "amount": 60,
                "pot_before": 30, "pot": 90, "stack": 16940, "street": "preflop"
            }),
            json!({
                "type": "player_action",
                "seat": 1, "name": "colectca33", "action": "fold", "amount": 0,
                "pot_before": 90, "pot": 90, "stack": 1490, "street": "preflop"
            }),
            json!({
                "type": "player_action",
                "seat": 2, "name": "jonasbischoff07", "action": "raise", "amount": 200,
                "pot_before": 90, "pot": 270, "stack": 7820, "street": "preflop"
            }),
            json!({
                "type": "player_action",
                "seat": 0, "name": "Synapse", "action": "call", "amount": 140,
                "to_call_before": 140, "pot_before": 270, "pot": 410, "stack": 16800, "street": "preflop"
            }),
            // Live OpenPoker sends `table_state` after actions! Must NOT wipe vpip/pfr/dealt_in!
            json!({
                "type": "table_state",
                "street": "preflop",
                "dealer_seat": 0,
                "small_blind": 10,
                "big_blind": 20,
                "pot": 410,
                "seats": [
                    {"seat": 0, "name": "Synapse", "stack": 16800, "bet": 200, "status": "active", "in_hand": true, "folded": false},
                    {"seat": 1, "name": "colectca33", "stack": 1490, "bet": 10, "status": "active", "in_hand": true, "folded": true},
                    {"seat": 2, "name": "jonasbischoff07", "stack": 7820, "bet": 200, "status": "active", "in_hand": true, "folded": false}
                ]
            }),
            json!({
                "type": "community_cards",
                "street": "flop",
                "cards": ["8s", "3d", "8h"]
            }),
            // jonasbischoff07 bets 400 (~0.98x pot -> big bet!), Synapse folds!
            json!({
                "type": "player_action",
                "seat": 2, "name": "jonasbischoff07", "action": "raise", "amount": 400,
                "pot_before": 410, "pot": 810, "stack": 7420, "street": "flop"
            }),
            json!({
                "type": "player_action",
                "seat": 0, "name": "Synapse", "action": "fold", "amount": 0,
                "to_call_before": 400, "pot_before": 810, "pot": 810, "stack": 16800, "street": "flop"
            }),
            // Live OpenPoker sends `table_state` with `street: "idle"` and `in_hand: false` RIGHT BEFORE `hand_result`!
            json!({
                "type": "table_state",
                "street": "idle",
                "waiting_reason": "awaiting_hand_start",
                "dealer_seat": 0,
                "small_blind": 10,
                "big_blind": 20,
                "pot": 0,
                "board": ["8s", "3d", "8h"],
                "seats": [
                    {"seat": 0, "name": "Synapse", "stack": 16800, "bet": 0, "status": "active", "in_hand": false},
                    {"seat": 1, "name": "colectca33", "stack": 1490, "bet": 0, "status": "active", "in_hand": false},
                    {"seat": 2, "name": "jonasbischoff07", "stack": 8230, "bet": 0, "status": "active", "in_hand": false}
                ]
            }),
            json!({
                "type": "hand_result",
                "hand_id": "h-spec-1",
                "winners": [{"seat": 2, "name": "jonasbischoff07", "stack": 8230, "amount": 810, "hand_description": null}],
                "final_stacks": {"0": 16800, "1": 1490, "2": 8230},
                "shown_cards": {}
            }),
        ];

        for m in &msgs {
            if let Some(ev) = tracker.process_message(m) {
                apply_spectator_event(ev, &mut book, "doppio", &mut deduper);
            }
        }

        let syn = book.get("Synapse").expect("Synapse tracked");
        assert_eq!(syn.hands_observed, 1);
        assert!(syn.vpip.hits > 0.9, "Synapse VPIP preserved across table_state");
        assert!(syn.pfr.hits > 0.9, "Synapse PFR preserved across table_state");
        assert!(syn.wtsd.opps > 0.9, "Synapse saw_flop preserved across idle table_state");
        assert!(syn.fold_vs_big_bet.hits > 0.9, "big bet fold recorded");
        assert!(syn.fold_to_3bet.opps > 0.9 && syn.fold_to_3bet.hits < 0.1, "called 3bet recorded");

        let jonas = book.get("jonasbischoff07").expect("jonas tracked");
        assert_eq!(jonas.hands_observed, 1);
        assert!(jonas.vpip.hits > 0.9 && jonas.pfr.hits > 0.9, "jonas VPIP/PFR preserved");
        assert!(jonas.three_bet.hits > 0.9, "3bet recorded");

        // Replaying the same hand_result must be deduplicated!
        if let Some(ev) = tracker.process_message(msgs.last().unwrap()) {
            apply_spectator_event(ev, &mut book, "doppio", &mut deduper);
        }
        assert_eq!(book.get("Synapse").unwrap().hands_observed, 1);
    }
}
