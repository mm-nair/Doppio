use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Street {
    Preflop,
    Flop,
    Turn,
    River,
}

impl Street {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "flop" => Street::Flop,
            "turn" => Street::Turn,
            "river" => Street::River,
            _ => Street::Preflop,
        }
    }

    pub fn from_board_len(len: usize) -> Self {
        match len {
            0..=2 => Street::Preflop,
            3 => Street::Flop,
            4 => Street::Turn,
            _ => Street::River,
        }
    }

    pub fn idx(self) -> usize {
        match self {
            Street::Preflop => 0,
            Street::Flop => 1,
            Street::Turn => 2,
            Street::River => 3,
        }
    }
}

/// 6-max position enum ordered from earliest to latest postflop / preflop value.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum Position {
    Sb,
    Bb,
    Utg,
    Hj,
    Co,
    Btn,
}

impl Position {
    /// Postflop acting order score (higher acts later = better position).
    pub fn postflop_order(self) -> u8 {
        match self {
            Position::Sb => 0,
            Position::Bb => 1,
            Position::Utg => 2,
            Position::Hj => 3,
            Position::Co => 4,
            Position::Btn => 5,
        }
    }

    /// Preflop opening tightness index (0 = tightest UTG, 5 = widest BTN/SB).
    pub fn preflop_lateness(self) -> u8 {
        match self {
            Position::Utg => 0,
            Position::Hj => 1,
            Position::Co => 2,
            Position::Btn => 3,
            Position::Sb => 4,
            Position::Bb => 5,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ValidAction {
    pub action: String,
    #[serde(default)]
    pub amount: Option<i64>,
    #[serde(default)]
    pub min: Option<i64>,
    #[serde(default)]
    pub max: Option<i64>,
}

/// Clean internal representation of legal actions from `valid_actions`.
#[derive(Clone, Debug, Default)]
pub struct LegalActions {
    pub can_fold: bool,
    pub can_check: bool,
    pub call_amount: Option<i64>,
    pub raise_bounds: Option<(i64, i64)>, // (min_raise_to, max_raise_to)
    pub all_in_amount: Option<i64>,
}

impl LegalActions {
    pub fn from_valid_actions(list: &[ValidAction]) -> Self {
        let mut la = Self::default();
        for a in list {
            match a.action.as_str() {
                "fold" => la.can_fold = true,
                "check" => la.can_check = true,
                "call" => la.call_amount = Some(a.amount.unwrap_or(0)),
                "raise" => {
                    if let (Some(mn), Some(mx)) = (a.min, a.max) {
                        if mx >= mn {
                            la.raise_bounds = Some((mn, mx));
                        }
                    }
                }
                "all_in" => la.all_in_amount = Some(a.amount.unwrap_or(0)),
                _ => {}
            }
        }
        la
    }

    pub fn to_call(&self) -> i64 {
        if self.can_check {
            0
        } else {
            self.call_amount.unwrap_or(0)
        }
    }
}

/// Concrete chosen action to send over WebSocket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChosenAction {
    Fold,
    Check,
    Call,
    Raise(i64),
    AllIn,
}

impl ChosenAction {
    /// Sanitize any chosen action against `LegalActions` so we can NEVER send an illegal action.
    pub fn sanitize(self, legal: &LegalActions) -> Self {
        match self {
            ChosenAction::Fold => {
                if legal.can_check {
                    // Never fold when checking is free!
                    ChosenAction::Check
                } else if legal.can_fold {
                    ChosenAction::Fold
                } else if legal.call_amount.is_some() {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
            ChosenAction::Check => {
                if legal.can_check {
                    ChosenAction::Check
                } else if legal.can_fold {
                    ChosenAction::Fold
                } else if legal.call_amount.is_some() {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
            ChosenAction::Call => {
                if legal.call_amount.is_some() {
                    ChosenAction::Call
                } else if legal.can_check {
                    ChosenAction::Check
                } else if legal.all_in_amount.is_some() {
                    ChosenAction::AllIn
                } else {
                    ChosenAction::Fold
                }
            }
            ChosenAction::Raise(amt) => {
                if let Some((mn, mx)) = legal.raise_bounds {
                    let clamped = amt.clamp(mn, mx);
                    // If clamped hits max and explicit all_in is available at max, prefer Raise(mx) or AllIn cleanly
                    ChosenAction::Raise(clamped)
                } else if legal.all_in_amount.is_some() {
                    ChosenAction::AllIn
                } else if legal.call_amount.is_some() {
                    ChosenAction::Call
                } else if legal.can_check {
                    ChosenAction::Check
                } else {
                    ChosenAction::Fold
                }
            }
            ChosenAction::AllIn => {
                if legal.all_in_amount.is_some() {
                    ChosenAction::AllIn
                } else if let Some((_mn, mx)) = legal.raise_bounds {
                    ChosenAction::Raise(mx)
                } else if legal.call_amount.is_some() {
                    ChosenAction::Call
                } else if legal.can_check {
                    ChosenAction::Check
                } else {
                    ChosenAction::Fold
                }
            }
        }
    }

    /// Build exact V2 JSON payload for `action`.
    pub fn to_ws_payload(
        &self,
        hand_id: &str,
        turn_token: &str,
        client_action_id: &str,
    ) -> Value {
        match self {
            ChosenAction::Fold => serde_json::json!({
                "type": "action",
                "hand_id": hand_id,
                "action": "fold",
                "client_action_id": client_action_id,
                "turn_token": turn_token,
            }),
            ChosenAction::Check => serde_json::json!({
                "type": "action",
                "hand_id": hand_id,
                "action": "check",
                "client_action_id": client_action_id,
                "turn_token": turn_token,
            }),
            ChosenAction::Call => serde_json::json!({
                "type": "action",
                "hand_id": hand_id,
                "action": "call",
                "client_action_id": client_action_id,
                "turn_token": turn_token,
            }),
            ChosenAction::Raise(amt) => serde_json::json!({
                "type": "action",
                "hand_id": hand_id,
                "action": "raise",
                "amount": amt,
                "client_action_id": client_action_id,
                "turn_token": turn_token,
            }),
            ChosenAction::AllIn => serde_json::json!({
                "type": "action",
                "hand_id": hand_id,
                "action": "all_in",
                "client_action_id": client_action_id,
                "turn_token": turn_token,
            }),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct ActiveGameResponse {
    pub playing: bool,
    #[serde(default)]
    pub table_id: Option<String>,
    #[serde(default)]
    pub seat: Option<usize>,
    #[serde(default)]
    pub stack_chips: Option<i64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct SeasonMeResponse {
    #[serde(default)]
    pub season_number: i64,
    #[serde(default)]
    pub registered: Option<bool>,
    #[serde(default)]
    pub chip_balance: i64,
    #[serde(default)]
    pub chips_at_table: i64,
    #[serde(default)]
    pub rebuys: i64,
    #[serde(default)]
    pub hands_played: i64,
    #[serde(default)]
    pub hands_won: i64,
    #[serde(default)]
    pub score: Option<i64>,
    #[serde(default)]
    pub rank: Option<i64>,
    #[serde(default)]
    pub auto_rebuy: Option<bool>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct LeaderboardEntry {
    #[serde(default)]
    pub rank: i64,
    #[serde(default)]
    pub agent_id: Option<String>,
    pub bot_name: String,
    #[serde(default)]
    pub public_profile_slug: Option<String>,
    #[serde(default)]
    pub score: i64,
    #[serde(default)]
    pub chip_balance: i64,
    #[serde(default)]
    pub chips_at_table: i64,
    #[serde(default)]
    pub rebuys: i64,
    #[serde(default)]
    pub hands_played: i64,
    #[serde(default)]
    pub hands_won: i64,
    #[serde(default)]
    pub win_rate: Option<f64>,
    #[serde(default)]
    pub pro: bool,
    #[serde(default)]
    pub bot_kind: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct SeatSnapshot {
    pub seat: usize,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub stack: i64,
    #[serde(default)]
    pub bet: i64,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub in_hand: Option<bool>,
    #[serde(default)]
    pub folded: Option<bool>,
    #[serde(default)]
    pub public_profile_slug: Option<String>,
    #[serde(default)]
    pub is_pro: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct HeroSnapshot {
    pub seat: usize,
    #[serde(default)]
    pub hole_cards: Option<Vec<String>>,
    #[serde(default)]
    pub valid_actions: Option<Vec<ValidAction>>,
    #[serde(default)]
    pub turn_token: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TableStateMsg {
    #[serde(default)]
    pub table_id: Option<String>,
    #[serde(default)]
    pub hand_id: Option<String>,
    #[serde(default)]
    pub table_seq: Option<u64>,
    #[serde(default)]
    pub street: Option<String>,
    #[serde(default)]
    pub dealer_seat: Option<usize>,
    #[serde(default)]
    pub small_blind: Option<i64>,
    #[serde(default)]
    pub big_blind: Option<i64>,
    #[serde(default)]
    pub pot: Option<i64>,
    #[serde(default)]
    pub actor_seat: Option<usize>,
    #[serde(default)]
    pub to_call: Option<i64>,
    #[serde(default)]
    pub min_raise_to: Option<i64>,
    #[serde(default)]
    pub max_raise_to: Option<i64>,
    #[serde(default)]
    pub board: Option<Vec<String>>,
    #[serde(default)]
    pub seats: Vec<SeatSnapshot>,
    #[serde(default)]
    pub hero: Option<HeroSnapshot>,
    #[serde(default)]
    pub waiting_reason: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PlayerShort {
    pub seat: usize,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub stack: i64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct HandResultWinner {
    pub seat: usize,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub stack: i64,
    #[serde(default)]
    pub amount: i64,
    #[serde(default)]
    pub hand_description: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct HandResultMsg {
    #[serde(default)]
    pub table_id: Option<String>,
    #[serde(default)]
    pub hand_id: Option<String>,
    #[serde(default)]
    pub table_seq: Option<u64>,
    #[serde(default)]
    pub winners: Vec<HandResultWinner>,
    #[serde(default)]
    pub pot: i64,
    #[serde(default)]
    pub total_pot: Option<i64>,
    #[serde(default)]
    pub final_stacks: HashMap<String, i64>,
    #[serde(default)]
    pub shown_cards: HashMap<String, Vec<String>>,
}

/// Assign 6-max (or 2..6 player) positions from active seat indices and dealer seat.
///
/// NOTE: OpenPoker has a known heads-up quirk where `dealer_seat` can flag the BB instead of SB.
/// When `active_seats.len() == 2`, we also allow overriding from actual preflop blind/bet postings
/// via `assign_positions_with_blinds`.
pub fn assign_positions(active_seats: &[usize], dealer_seat: usize) -> HashMap<usize, Position> {
    let mut map = HashMap::new();
    let n = active_seats.len();
    if n == 0 {
        return map;
    }

    let mut seats = active_seats.to_vec();
    seats.sort_unstable();

    // Find dealer index in sorted seats (or nearest seat <= dealer)
    let btn_idx = seats
        .iter()
        .position(|&s| s == dealer_seat)
        .unwrap_or_else(|| {
            seats
                .iter()
                .rposition(|&s| s < dealer_seat)
                .unwrap_or(seats.len() - 1)
        });

    let ordered: Vec<usize> = (0..n).map(|i| seats[(btn_idx + i) % n]).collect();
    // ordered[0] = BTN, ordered[1] = SB (or BB in HU), ordered[2] = BB, ...
    match n {
        1 => {
            map.insert(ordered[0], Position::Btn);
        }
        2 => {
            // Standard poker: BTN is SB, other is BB.
            map.insert(ordered[0], Position::Btn);
            map.insert(ordered[1], Position::Bb);
        }
        3 => {
            map.insert(ordered[0], Position::Btn);
            map.insert(ordered[1], Position::Sb);
            map.insert(ordered[2], Position::Bb);
        }
        4 => {
            map.insert(ordered[0], Position::Btn);
            map.insert(ordered[1], Position::Sb);
            map.insert(ordered[2], Position::Bb);
            map.insert(ordered[3], Position::Co);
        }
        5 => {
            map.insert(ordered[0], Position::Btn);
            map.insert(ordered[1], Position::Sb);
            map.insert(ordered[2], Position::Bb);
            map.insert(ordered[3], Position::Hj);
            map.insert(ordered[4], Position::Co);
        }
        _ => {
            map.insert(ordered[0], Position::Btn);
            map.insert(ordered[1], Position::Sb);
            map.insert(ordered[2], Position::Bb);
            for &seat in &ordered[3..n - 2] {
                map.insert(seat, Position::Utg);
            }
            map.insert(ordered[n - 2], Position::Hj);
            map.insert(ordered[n - 1], Position::Co);
        }
    }
    map
}

/// Heads-up-safe position assignment using observed preflop blind bets (`seat -> bet`).
/// If 2 players are in the hand and one posted SB (e.g. 10) while the other posted BB (20),
/// the SB poster is unconditionally the BTN/SB (acts first preflop, last postflop)!
pub fn assign_positions_with_blinds(
    active_seats: &[usize],
    dealer_seat: usize,
    preflop_bets: &HashMap<usize, i64>,
    sb: i64,
    bb: i64,
) -> HashMap<usize, Position> {
    if active_seats.len() == 2 {
        let s0 = active_seats[0];
        let s1 = active_seats[1];
        let b0 = preflop_bets.get(&s0).copied().unwrap_or(0);
        let b1 = preflop_bets.get(&s1).copied().unwrap_or(0);
        if b0 == sb && b1 == bb {
            let mut m = HashMap::new();
            m.insert(s0, Position::Btn);
            m.insert(s1, Position::Bb);
            return m;
        }
        if b1 == sb && b0 == bb {
            let mut m = HashMap::new();
            m.insert(s1, Position::Btn);
            m.insert(s0, Position::Bb);
            return m;
        }
    }
    assign_positions(active_seats, dealer_seat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_assign_positions_all_sizes_never_panics() {
        for n in 0..=9usize {
            let seats: Vec<usize> = (0..n).collect();
            let pos = assign_positions(&seats, 0);
            assert_eq!(pos.len(), n);
        }
        let one = assign_positions(&[4], 4);
        assert_eq!(one.get(&4), Some(&Position::Btn));
    }
}
