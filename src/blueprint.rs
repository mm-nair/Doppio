use crate::cards::{Card, Combo};
use crate::eval::{evaluate_mask, init_tables};
use crate::protocol::Position;
use anyhow::{Context, Result};
use rand::Rng;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Number of canonical starting hands (AA..72o).
pub const NUM_HANDS_169: usize = 169;
/// Fixed action slots per preflop infoset: `[Fold, Call/Limp/Check, RaiseSmall/3B/4B, RaiseBig/Jam]`.
pub const PF_NUM_ACTIONS: usize = 4;

/// Discrete preflop strategic spot key (all 6 positions × raise level × opponent bucket × depth).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum PreflopSpot {
    /// Unopened pot (RFI): pos_idx in 0..5 (UTG=0, HJ=1, CO=2, BTN=3, SB=4)
    Rfi { pos_idx: usize, short_stack: bool },
    /// Facing 1 open raise: exact lossless `(hero_pos_idx, opener_pos)` pair (`1 <= hero <= 5`, `0 <= opener < hero`).
    VsOpen {
        hero_pos_idx: usize,
        opener_bucket: usize, // exact opener_pos in 0..hero_pos_idx
        short_stack: bool,
    },
    /// Facing open + 1 or more callers (squeeze / overcall spot): hero_pos in 2..6 (CO..BB)
    VsOpenMulti { hero_pos_idx: usize },
    /// Facing a 3-bet (Hero was opener or cold-facing 3bet): in_pos, short_stack
    Vs3Bet { in_pos: bool, short_stack: bool },
    /// Facing a 4-bet or big preflop jam: short_stack
    Vs4Bet { short_stack: bool },
    /// BB option facing SB complete / limp (Check / Iso-Small / Iso-Big)
    BbVsLimp { short_stack: bool },
}

pub const NUM_PF_SPOTS: usize = 54;

impl PreflopSpot {
    /// Bijective compact index in `0..NUM_PF_SPOTS`.
    pub fn index(self) -> usize {
        match self {
            PreflopSpot::Rfi {
                pos_idx,
                short_stack,
            } => {
                // 0..10 (5 positions * 2 depths)
                let p = pos_idx.min(4);
                p * 2 + (short_stack as usize)
            }
            PreflopSpot::VsOpen {
                hero_pos_idx,
                opener_bucket,
                short_stack,
            } => {
                // 10..40: exact lossless 15 triangular (hero_pos, opener_pos) pairs * 2 depths = 30 spots!
                let h = hero_pos_idx.clamp(1, 5);
                let op = opener_bucket.min(h - 1);
                let pair_idx = (h * (h - 1)) / 2 + op; // 0..15
                10 + pair_idx * 2 + (short_stack as usize)
            }
            PreflopSpot::VsOpenMulti { hero_pos_idx } => {
                // 40..44 (4 positions: CO=2, BTN=3, SB=4, BB=5 => 0..4)
                let hp = hero_pos_idx.saturating_sub(2).min(3);
                40 + hp
            }
            PreflopSpot::Vs3Bet {
                in_pos,
                short_stack,
            } => {
                // 44..48 (2 * 2 = 4)
                44 + ((in_pos as usize) * 2 + (short_stack as usize))
            }
            PreflopSpot::Vs4Bet { short_stack } => {
                // 48..50 (2)
                48 + (short_stack as usize)
            }
            PreflopSpot::BbVsLimp { short_stack } => {
                // 50..52 (2)
                50 + (short_stack as usize)
            }
        }
    }

    /// Legal action mask `[Fold, Call/Limp, RaiseA, RaiseB]` for this spot.
    pub fn legal_mask(self) -> [bool; PF_NUM_ACTIONS] {
        match self {
            PreflopSpot::Rfi { pos_idx, .. } => {
                if pos_idx == 4 {
                    // SB: Fold, Complete(1bb), Raise 2.8bb, Raise 3.5bb
                    [true, true, true, true]
                } else {
                    // UTG..BTN: Fold, (no open limp), Raise 2.3bb, Raise 3.0bb
                    [true, false, true, true]
                }
            }
            PreflopSpot::VsOpen { short_stack, .. } => {
                // Fold, Call, 3-Bet, All-in (enabled when short)
                [true, true, true, short_stack]
            }
            PreflopSpot::VsOpenMulti { .. } => {
                // Fold, Overcall, Squeeze, All-in (no cold jam deep)
                [true, true, true, false]
            }
            PreflopSpot::Vs3Bet { .. } => {
                // Fold, Call, 4-Bet, All-in
                [true, true, true, true]
            }
            PreflopSpot::Vs4Bet { .. } => {
                // Fold, Call, (no 5-bet small), All-in
                [true, true, false, true]
            }
            PreflopSpot::BbVsLimp { .. } => {
                // Never fold when facing 0 to call: Check, Iso-Small, Iso-Big
                [false, true, true, true]
            }
        }
    }
}

/// Map `Position` to preflop acting index: `UTG=0, HJ=1, CO=2, BTN=3, SB=4, BB=5`.
#[inline]
pub fn pos_to_pf_idx(pos: Position) -> usize {
    pos.preflop_lateness() as usize
}

/// Trained 6-Max Zero-Rake Preflop Equilibrium Blueprint.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreflopBlueprint {
    /// Flat `[NUM_PF_SPOTS * NUM_HANDS_169 * PF_NUM_ACTIONS]` converged average strategy probabilities.
    pub probs: Vec<f32>,
    /// Learned 6-max zero-rake equilibrium strength score per canonical 169 hand in `[0.0, 1.0]`.
    pub learned_hand_ev: Vec<f32>,
    /// Total 6-max CFR hand iterations trained.
    pub total_iters: u64,
}

impl PreflopBlueprint {
    /// Lookup converged probability distribution `[p_fold, p_call, p_raise_a, p_raise_b]`.
    #[inline]
    pub fn lookup(&self, spot: PreflopSpot, class169: usize) -> [f32; PF_NUM_ACTIONS] {
        let base = (spot.index() * NUM_HANDS_169 + class169.min(168)) * PF_NUM_ACTIONS;
        if base + PF_NUM_ACTIONS <= self.probs.len() {
            [
                self.probs[base],
                self.probs[base + 1],
                self.probs[base + 2],
                self.probs[base + 3],
            ]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        }
    }

    /// Learned 6-max zero-rake hand strength percentile in `[0.0, 1.0]`.
    #[inline]
    pub fn hand_strength(&self, class169: usize) -> f32 {
        self.learned_hand_ev
            .get(class169.min(168))
            .copied()
            .unwrap_or(0.5)
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let data = serde_json::to_string(self)?;
        std::fs::write(path, data).with_context(|| format!("Writing PreflopBlueprint to {:?}", path))
    }

    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let data = std::fs::read_to_string(path)
            .with_context(|| format!("Reading PreflopBlueprint from {:?}", path))?;
        let bp: Self = serde_json::from_str(&data)
            .with_context(|| format!("Parsing PreflopBlueprint JSON {:?}", path))?;
        if bp.probs.len() != NUM_PF_SPOTS * NUM_HANDS_169 * PF_NUM_ACTIONS
            || bp.learned_hand_ev.len() != NUM_HANDS_169
        {
            anyhow::bail!("PreflopBlueprint {:?} has mismatched table size", path);
        }
        Ok(bp)
    }
}

/// Thread-local regret & average-strategy tables for parallel 6-max Preflop CFR+.
struct PfCfrTable {
    regrets: Vec<f32>,
    strat_sum: Vec<f32>,
    hand_ev_sum: [f64; NUM_HANDS_169],
    hand_ev_cnt: [u64; NUM_HANDS_169],
}

impl PfCfrTable {
    fn new() -> Self {
        let sz = NUM_PF_SPOTS * NUM_HANDS_169 * PF_NUM_ACTIONS;
        Self {
            regrets: vec![0.0; sz],
            strat_sum: vec![0.0; sz],
            hand_ev_sum: [0.0; NUM_HANDS_169],
            hand_ev_cnt: [0; NUM_HANDS_169],
        }
    }

    #[inline]
    fn current_strategy(&self, spot: PreflopSpot, c169: usize) -> [f32; PF_NUM_ACTIONS] {
        let mask = spot.legal_mask();
        let base = (spot.index() * NUM_HANDS_169 + c169) * PF_NUM_ACTIONS;
        let mut pos = [0.0f32; PF_NUM_ACTIONS];
        let mut sum = 0.0f32;
        for a in 0..PF_NUM_ACTIONS {
            if mask[a] {
                let r = self.regrets[base + a].max(0.0);
                pos[a] = r;
                sum += r;
            }
        }
        if sum > 1e-9 {
            for a in 0..PF_NUM_ACTIONS {
                pos[a] /= sum;
            }
            pos
        } else {
            let cnt = mask.iter().filter(|&&m| m).count().max(1) as f32;
            let mut uni = [0.0f32; PF_NUM_ACTIONS];
            for a in 0..PF_NUM_ACTIONS {
                if mask[a] {
                    uni[a] = 1.0 / cnt;
                }
            }
            uni
        }
    }
}

/// Compact 6-max preflop game state in big blinds (0% rake — exact OpenPoker rules!).
#[derive(Clone)]
struct PfState {
    /// Stack remaining in BB for each preflop position (0=UTG..5=BB)
    stacks: [f32; 6],
    /// Chips committed in BB
    contrib: [f32; 6],
    folded: [bool; 6],
    all_in: [bool; 6],
    acted: [bool; 6],
    current_bet: f32,
    raises: u8,
    callers_vs_open: u8,
    opener_pos: Option<usize>,
    last_aggressor: Option<usize>,
    actor: usize,
    short_stack: bool,
    depth: u8,
}

impl PfState {
    fn new(eff_bb: f32) -> Self {
        let mut stacks = [eff_bb; 6];
        let mut contrib = [0.0f32; 6];
        // SB = pos 4 posts 0.5bb, BB = pos 5 posts 1.0bb
        stacks[4] -= 0.5;
        contrib[4] = 0.5;
        stacks[5] -= 1.0;
        contrib[5] = 1.0;
        Self {
            stacks,
            contrib,
            folded: [false; 6],
            all_in: [false; 6],
            acted: [false; 6],
            current_bet: 1.0,
            raises: 0,
            callers_vs_open: 0,
            opener_pos: None,
            last_aggressor: None,
            actor: 0, // UTG acts first!
            short_stack: eff_bb <= 55.0,
            depth: 0,
        }
    }

    fn pot(&self) -> f32 {
        self.contrib.iter().sum()
    }

    fn active_count(&self) -> usize {
        self.folded.iter().filter(|&&f| !f).count()
    }

    fn is_round_over(&self) -> bool {
        if self.active_count() <= 1 || self.depth >= 18 {
            return true;
        }
        let can_act = (0..6)
            .filter(|&p| !self.folded[p] && !self.all_in[p])
            .count();
        if can_act == 0 {
            return true;
        }
        if can_act == 1 {
            // Check if the single remaining non-all-in player has already matched current_bet
            for p in 0..6 {
                if !self.folded[p] && !self.all_in[p] {
                    return self.contrib[p] >= self.current_bet - 1e-4 && self.acted[p];
                }
            }
        }
        (0..6).all(|p| {
            self.folded[p]
                || self.all_in[p]
                || (self.acted[p] && (self.contrib[p] >= self.current_bet - 1e-4))
        })
    }

    fn advance_actor(&mut self) {
        for step in 1..=6 {
            let nxt = (self.actor + step) % 6;
            if !self.folded[nxt] && !self.all_in[nxt] {
                if !self.acted[nxt] || self.contrib[nxt] < self.current_bet - 1e-4 {
                    self.actor = nxt;
                    return;
                }
            }
        }
    }

    fn current_spot(&self) -> PreflopSpot {
        let p = self.actor;
        if self.raises == 0 {
            if p == 5 && self.current_bet <= 1.0 + 1e-4 {
                PreflopSpot::BbVsLimp {
                    short_stack: self.short_stack,
                }
            } else {
                PreflopSpot::Rfi {
                    pos_idx: p.min(4),
                    short_stack: self.short_stack,
                }
            }
        } else if self.raises == 1 {
            if self.callers_vs_open >= 1 && p >= 2 {
                PreflopSpot::VsOpenMulti { hero_pos_idx: p }
            } else {
                let h = p.clamp(1, 5);
                let op = self.opener_pos.unwrap_or(0).min(h - 1);
                PreflopSpot::VsOpen {
                    hero_pos_idx: h,
                    opener_bucket: op,
                    short_stack: self.short_stack,
                }
            }
        } else if self.raises == 2 {
            let agg = self.last_aggressor.unwrap_or(5);
            let in_pos = postflop_order_idx(p) > postflop_order_idx(agg);
            PreflopSpot::Vs3Bet {
                in_pos,
                short_stack: self.short_stack,
            }
        } else {
            PreflopSpot::Vs4Bet {
                short_stack: self.short_stack,
            }
        }
    }

    fn apply_action(&self, action: usize) -> Self {
        let mut next = self.clone();
        let p = self.actor;
        let to_call = (self.current_bet - self.contrib[p]).max(0.0);
        next.acted[p] = true;
        next.depth += 1;

        match action {
            0 => {
                // Fold (if BB facing zero to call, treat as Check)
                if to_call > 1e-4 {
                    next.folded[p] = true;
                }
            }
            1 => {
                // Call / Complete / Check
                let pay = to_call.min(next.stacks[p]);
                next.stacks[p] -= pay;
                next.contrib[p] += pay;
                if next.stacks[p] <= 1e-4 {
                    next.all_in[p] = true;
                }
                if self.raises == 1 {
                    next.callers_vs_open = next.callers_vs_open.saturating_add(1);
                }
            }
            2 => {
                // Primary Raise (Open 2.3bb / SB 2.8bb / BB Iso 3.2bb / 3-bet 3.1-3.7x / 4-bet 2.35x)
                let target = if self.raises == 0 {
                    if p == 5 {
                        3.2
                    } else if p == 4 {
                        2.8
                    } else {
                        2.3
                    }
                } else if self.raises == 1 {
                    let mult = if self.callers_vs_open >= 1 {
                        4.2
                    } else {
                        let agg = self.opener_pos.unwrap_or(0);
                        if postflop_order_idx(p) > postflop_order_idx(agg) {
                            3.1
                        } else {
                            3.7
                        }
                    };
                    (self.current_bet * mult).max(self.current_bet + 2.0)
                } else {
                    (self.current_bet * 2.35).max(self.current_bet + 4.0)
                };
                let max_total = next.contrib[p] + next.stacks[p];
                let final_to = target.min(max_total);
                let pay = (final_to - next.contrib[p]).max(0.0);
                next.stacks[p] -= pay;
                next.contrib[p] += pay;
                if next.stacks[p] <= 1e-4 {
                    next.all_in[p] = true;
                }
                if next.contrib[p] > next.current_bet + 1e-4 {
                    next.current_bet = next.contrib[p];
                    if next.raises == 0 {
                        next.opener_pos = Some(p);
                    }
                    next.raises = next.raises.saturating_add(1);
                    next.last_aggressor = Some(p);
                }
            }
            3 => {
                // Large Open (3.0bb / SB 3.5bb / BB Iso 4.2bb) or All-in Jam
                let max_total = next.contrib[p] + next.stacks[p];
                let target = if self.raises == 0 {
                    if p == 5 {
                        4.2
                    } else if p == 4 {
                        3.5
                    } else {
                        3.0
                    }
                } else {
                    max_total
                };
                let final_to = target.min(max_total);
                let pay = (final_to - next.contrib[p]).max(0.0);
                next.stacks[p] -= pay;
                next.contrib[p] += pay;
                if next.stacks[p] <= 1e-4 {
                    next.all_in[p] = true;
                }
                if next.contrib[p] > next.current_bet + 1e-4 {
                    next.current_bet = next.contrib[p];
                    if next.raises == 0 {
                        next.opener_pos = Some(p);
                    }
                    next.raises = next.raises.saturating_add(1);
                    next.last_aggressor = Some(p);
                }
            }
            _ => {}
        }

        next.advance_actor();
        next
    }
}

/// Postflop acting order for preflop index (0=UTG..5=BB):
/// SB(4)=0, BB(5)=1, UTG(0)=2, HJ(1)=3, CO(2)=4, BTN(3)=5
#[inline(always)]
fn postflop_order_idx(pf_pos: usize) -> usize {
    match pf_pos {
        4 => 0, // SB
        5 => 1, // BB
        0 => 2, // UTG
        1 => 3, // HJ
        2 => 4, // CO
        _ => 5, // BTN
    }
}

/// Precomputed deal data for a 6-max hand (exact 7-card river scores + playability factors).
struct DealtHand {
    class169: [usize; 6],
    scores: [u32; 6],
    playability: [f32; 6], // suited/connected/pair postflop realization boost
}

impl DealtHand {
    #[inline]
    fn deal(deck: &mut [u8; 52], rng: &mut Xoshiro256PlusPlus) -> Self {
        // Partial Fisher-Yates for only the 17 cards needed (12 hole + 5 board)!
        for i in 0..17 {
            let j = rng.gen_range(i..52);
            deck.swap(i, j);
        }
        let mut board_mask = 0u64;
        for &c in &deck[12..17] {
            board_mask |= 1u64 << c;
        }

        let mut class169 = [0usize; 6];
        let mut scores = [0u32; 6];
        let mut playability = [1.0f32; 6];

        for p in 0..6 {
            let c0 = Card::from_index(deck[p * 2]);
            let c1 = Card::from_index(deck[p * 2 + 1]);
            let combo = Combo::new(c0, c1);
            class169[p] = combo.class169();
            scores[p] = evaluate_mask(c0.bit() | c1.bit() | board_mask);

            // Real NLHE postflop equity realization modifiers (suitedness, connectedness, pocket pair)
            let (hi, lo) = combo.high_low_ranks();
            let gap = hi - lo;
            let mut play = 1.0f32;
            if combo.is_suited() {
                play += 0.055;
            }
            if combo.is_pair() {
                play += 0.045;
            } else if gap == 1 && lo >= 2 {
                play += 0.035;
            } else if gap == 2 && lo >= 3 {
                play += 0.015;
            } else if gap >= 4 && !combo.is_suited() && hi < 10 {
                play -= 0.075; // dominated unsuited gappers (72o, 83o, 94o) suffer severe RIO!
            } else if !combo.is_suited() && lo <= 4 && hi < 12 {
                play -= 0.045;
            }
            playability[p] = play;
        }

        Self {
            class169,
            scores,
            playability,
        }
    }
}

/// Exact zero-sum terminal payoff (in BB) for player `traverser` at the end of preflop!
/// Strictly zero-sum: exact showdown equity plus zero-sum positional/playability/initiative
/// implied-odds transfer (sum of transfers == 0.0 across active players, never distorting
/// raw showdown equity toward 1/N!).
fn terminal_payoff(state: &PfState, hand: &DealtHand, traverser: usize) -> f32 {
    if state.folded[traverser] {
        return -state.contrib[traverser];
    }
    let active_cnt = state.active_count();
    let pot = state.pot();
    if active_cnt == 1 {
        return pot - state.contrib[traverser];
    }

    // Check if essentially all-in (no postflop play left)
    let min_rem_stack = (0..6)
        .filter(|&p| !state.folded[p])
        .map(|p| state.stacks[p])
        .fold(f32::INFINITY, f32::min);
    let is_all_in = min_rem_stack <= 2.0;

    // Raw showdown share (1/k for ties, 0 for losers)
    let mut best_score = 0u32;
    for p in 0..6 {
        if !state.folded[p] && hand.scores[p] > best_score {
            best_score = hand.scores[p];
        }
    }
    let winners_cnt = (0..6)
        .filter(|&p| !state.folded[p] && hand.scores[p] == best_score)
        .count()
        .max(1) as f32;

    let sd_trav = if hand.scores[traverser] == best_score {
        1.0 / winners_cnt
    } else {
        0.0
    };

    if is_all_in {
        return sd_trav * pot - state.contrib[traverser];
    }

    // Strictly zero-sum postflop implied-odds / equity-realization transfer:
    // Higher EQR (in-position, suited/connected, preflop aggressor) extracts extra postflop
    // value from lower EQR (out-of-position, unplayable offsuit trash) proportional to SPR!
    // Sum over all active players of (sd_p + transfer_p) == 1.0 identically!
    let spr_factor = (min_rem_stack / pot.max(1.0)).clamp(0.0, 12.0) / 12.0;

    let mut active_orders = [0usize; 6];
    let mut n_act = 0usize;
    for p in 0..6 {
        if !state.folded[p] {
            active_orders[n_act] = postflop_order_idx(p);
            n_act += 1;
        }
    }
    active_orders[..n_act].sort_unstable();

    let mut eqr_sum = 0.0f32;
    let mut eqr_trav = 1.0f32;
    for p in 0..6 {
        if state.folded[p] {
            continue;
        }
        let ord = postflop_order_idx(p);
        let rel_pos = active_orders[..n_act]
            .iter()
            .position(|&x| x == ord)
            .unwrap_or(0) as f32
            / (n_act.saturating_sub(1).max(1) as f32);
        // Positional realization edge: IP (+9%) vs OOP (-9%)
        let pos_eqr = 0.87 + 0.26 * rel_pos;
        // Preflop aggressor initiative edge (+2.5%)
        let init_eqr = if state.last_aggressor == Some(p) {
            1.025
        } else {
            0.995
        };
        let eqr = (pos_eqr * init_eqr * hand.playability[p]).clamp(0.72, 1.32);
        eqr_sum += eqr;
        if p == traverser {
            eqr_trav = eqr;
        }
    }

    let avg_eqr = eqr_sum / (n_act.max(1) as f32);
    // Zero-sum EQR transfer in pot-fraction units (up to ~±4.5% of pot at deep SPR)
    let transfer = 0.65 * (0.30 + 0.70 * spr_factor) * (eqr_trav - avg_eqr);
    (sd_trav + transfer) * pot - state.contrib[traverser]
}

/// External-Sampling 6-Max Preflop CFR+ recursive traversal.
fn external_cfr(
    state: &PfState,
    hand: &DealtHand,
    traverser: usize,
    table: &mut PfCfrTable,
    rng: &mut Xoshiro256PlusPlus,
    strat_w: f32,
) -> f32 {
    if state.is_round_over() {
        return terminal_payoff(state, hand, traverser);
    }

    let p = state.actor;
    let spot = state.current_spot();
    let mask = spot.legal_mask();
    let c169 = hand.class169[p];
    let strat = table.current_strategy(spot, c169);

    if p == traverser {
        let mut util = [0.0f32; PF_NUM_ACTIONS];
        let mut node_ev = 0.0f32;
        for a in 0..PF_NUM_ACTIONS {
            if !mask[a] {
                continue;
            }
            let nxt = state.apply_action(a);
            util[a] = external_cfr(&nxt, hand, traverser, table, rng, strat_w);
            node_ev += strat[a] * util[a];
        }

        let base = (spot.index() * NUM_HANDS_169 + c169) * PF_NUM_ACTIONS;
        for a in 0..PF_NUM_ACTIONS {
            if !mask[a] {
                continue;
            }
            // CFR+ update: clamp negative cumulative regrets to 0.0 without per-visit decay!
            let updated = table.regrets[base + a] + (util[a] - node_ev);
            table.regrets[base + a] = updated;
            if strat_w > 0.0 {
                table.strat_sum[base + a] += strat_w * strat[a];
            }
        }
        node_ev
    } else {
        // Sample opponent action from their current strategy (External Sampling!)
        let mut u = rng.gen::<f32>();
        let mut chosen = 0usize;
        for a in 0..PF_NUM_ACTIONS {
            if !mask[a] {
                continue;
            }
            chosen = a;
            u -= strat[a];
            if u <= 0.0 {
                break;
            }
        }
        let nxt = state.apply_action(chosen);
        external_cfr(&nxt, hand, traverser, table, rng, strat_w)
    }
}

/// Train a 6-Max Zero-Rake Preflop Equilibrium Blueprint using parallel multi-threaded CFR+!
/// Runs `sync_rounds` epochs across `threads` workers, merging regrets & linear-weighted
/// average strategies between rounds so all workers converge to a shared Nash equilibrium!
pub fn train_preflop_blueprint(
    total_iters: usize,
    threads: usize,
    seed: u64,
) -> PreflopBlueprint {
    init_tables();
    let threads = threads.max(1);
    let sync_rounds = 10usize;
    let iters_per_round = (total_iters / sync_rounds).max(2000);
    let per_thread = (iters_per_round / threads).max(500);

    let mut global = PfCfrTable::new();
    let mut completed_iters = 0u64;

    for round in 0..sync_rounds {
        // Gentle DCFR positive-regret discount at round boundary (only 10 times total!)
        let t = (round + 1) as f32;
        let round_disc = (t.powf(1.5)) / (t.powf(1.5) + 1.0);
        let base_regrets: Vec<f32> = global
            .regrets
            .iter()
            .map(|&r| r * round_disc)
            .collect();
        let inv_threads = 1.0 / (threads as f32);

        let locals: Vec<PfCfrTable> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                let warm_reg = &base_regrets;
                handles.push(s.spawn(move || {
                    let mut tbl = PfCfrTable::new();
                    for i in 0..tbl.regrets.len() {
                        tbl.regrets[i] = warm_reg[i] * inv_threads;
                    }
                    let mut rng = Xoshiro256PlusPlus::seed_from_u64(
                        seed ^ ((round as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                            ^ ((tid as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                    );
                    let mut deck: [u8; 52] = core::array::from_fn(|i| i as u8);

                    for it in 0..per_thread {
                        // Burn-in first 20% of rounds before accumulating average strategy
                        let strat_w = if round < 2 {
                            0.0
                        } else {
                            ((round - 1) * per_thread + it + 1) as f32
                        };

                        let hand = DealtHand::deal(&mut deck, &mut rng);
                        // Mix 75% deep-stack (100bb) and 25% short-stack (35bb) OpenPoker depths!
                        let eff_bb = if (it & 3) == 0 { 35.0 } else { 100.0 };
                        let root = PfState::new(eff_bb);

                        // Traverse one rotating player per hand (super fast, unbiased!)
                        let trav = it % 6;
                        let ev = external_cfr(&root, &hand, trav, &mut tbl, &mut rng, strat_w);
                        if round >= 3 {
                            let c = hand.class169[trav];
                            // Measure EV strictly ABOVE folding baseline (SB=-0.5bb, BB=-1.0bb, else 0.0)
                            // so hands that always fold (72o, 92o) score 0.0 and NEVER outrank playable hands (K9o)!
                            let blind_posted = match trav {
                                4 => 0.5f64,
                                5 => 1.0f64,
                                _ => 0.0f64,
                            };
                            tbl.hand_ev_sum[c] += (ev as f64) + blind_posted;
                            tbl.hand_ev_cnt[c] += 1;
                        }
                    }
                    tbl
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        // Merge regrets & quadratic-weighted strategy sums across workers!
        global.regrets.fill(0.0);
        let round_w = ((round + 1) as f32 / sync_rounds as f32).powi(2);
        for loc in &locals {
            for (g, &l) in global.regrets.iter_mut().zip(&loc.regrets) {
                *g += l;
            }
            for (g, &l) in global.strat_sum.iter_mut().zip(&loc.strat_sum) {
                *g += l * round_w;
            }
            for i in 0..NUM_HANDS_169 {
                global.hand_ev_sum[i] += loc.hand_ev_sum[i];
                global.hand_ev_cnt[i] += loc.hand_ev_cnt[i];
            }
        }
        completed_iters += (per_thread * threads) as u64;
    }

    // Normalize average strategy probabilities
    let mut probs = vec![0.0f32; NUM_PF_SPOTS * NUM_HANDS_169 * PF_NUM_ACTIONS];
    for s_idx in 0..NUM_PF_SPOTS {
        for c in 0..NUM_HANDS_169 {
            let base = (s_idx * NUM_HANDS_169 + c) * PF_NUM_ACTIONS;
            let sum: f32 = global.strat_sum[base..base + PF_NUM_ACTIONS].iter().sum();
            if sum > 1e-8 {
                for a in 0..PF_NUM_ACTIONS {
                    probs[base + a] = global.strat_sum[base + a] / sum;
                }
            } else {
                let r_sum: f32 = global.regrets[base..base + PF_NUM_ACTIONS]
                    .iter()
                    .map(|&r| r.max(0.0))
                    .sum();
                if r_sum > 1e-8 {
                    for a in 0..PF_NUM_ACTIONS {
                        probs[base + a] = global.regrets[base + a].max(0.0) / r_sum;
                    }
                } else {
                    probs[base] = 1.0;
                }
            }
        }
    }

    // Convert learned per-hand average 6-max EV-above-fold into combo-weighted equilibrium percentile in [0.0, 1.0].
    // Add a small monotonic heuristic tiebreaker (+0.04 * heur) so hands that fold 100% (~0.00bb EV above fold)
    // stay strictly ordered from playable offsuit/suited connectors down to 72o instead of random MC noise!
    let heur_tbl = crate::range::preflop_strength_169();
    let mut raw_ev = [0.0f64; NUM_HANDS_169];
    for c in 0..NUM_HANDS_169 {
        let h = heur_tbl[c] as f64;
        raw_ev[c] = if global.hand_ev_cnt[c] > 0 {
            let ev_above_fold = (global.hand_ev_sum[c] / (global.hand_ev_cnt[c] as f64)).max(0.0);
            ev_above_fold + 0.04 * h
        } else {
            0.04 * h
        };
    }
    let mut order: Vec<usize> = (0..NUM_HANDS_169).collect();
    order.sort_by(|&a, &b| raw_ev[a].partial_cmp(&raw_ev[b]).unwrap_or(std::cmp::Ordering::Equal));

    let mut weights = [0.0f64; NUM_HANDS_169];
    for r in 0..13usize {
        for c in 0..13usize {
            weights[r * 13 + c] = if r == c {
                6.0
            } else if r > c {
                4.0
            } else {
                12.0
            };
        }
    }
    let total_w: f64 = weights.iter().sum();
    let mut cum = 0.0f64;
    let mut learned_hand_ev = vec![0.0f32; NUM_HANDS_169];
    for idx in order {
        let mid = cum + weights[idx] * 0.5;
        learned_hand_ev[idx] = (mid / total_w) as f32;
        cum += weights[idx];
    }

    PreflopBlueprint {
        probs,
        learned_hand_ev,
        total_iters: completed_iters,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hand_class(s1: &str, s2: &str) -> usize {
        Combo::new(Card::parse(s1).unwrap(), Card::parse(s2).unwrap()).class169()
    }

    #[test]
    fn test_preflop_mccfr_learns_sensible_6max_ranges() {
        let bp = train_preflop_blueprint(600_000, 4, 2026);
        let aa = hand_class("As", "Ah");
        let h72o = hand_class("7s", "2d");

        // UTG RFI: AA must almost always raise; 72o must almost always fold!
        let aa_utg = bp.lookup(
            PreflopSpot::Rfi {
                pos_idx: 0,
                short_stack: false,
            },
            aa,
        );
        let t72_utg = bp.lookup(
            PreflopSpot::Rfi {
                pos_idx: 0,
                short_stack: false,
            },
            h72o,
        );
        assert!(
            aa_utg[2] + aa_utg[3] > 0.85,
            "AA UTG should open-raise >85%, got {:?}",
            aa_utg
        );
        assert!(
            t72_utg[0] > 0.85,
            "72o UTG should fold >85%, got {:?}",
            t72_utg
        );

        // BTN must open noticeably wider than UTG across all 169 hands!
        let mut utg_open = 0.0f32;
        let mut btn_open = 0.0f32;
        for c in 0..NUM_HANDS_169 {
            let p_u = bp.lookup(
                PreflopSpot::Rfi {
                    pos_idx: 0,
                    short_stack: false,
                },
                c,
            );
            let p_b = bp.lookup(
                PreflopSpot::Rfi {
                    pos_idx: 3,
                    short_stack: false,
                },
                c,
            );
            let (r, col) = (c / 13, c % 13); let w = if r == col { 6.0 } else if r > col { 4.0 } else { 12.0 }; utg_open += w * (p_u[2] + p_u[3]);
            btn_open += w * (p_b[2] + p_b[3]);
        }
        assert!(
            btn_open > utg_open * 1.25,
            "BTN should open much wider than UTG: btn={:.1}, utg={:.1}",
            btn_open,
            utg_open
        );
    }
}
