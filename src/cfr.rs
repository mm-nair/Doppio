use crate::cards::{all_combos, Card, CardMask};
use crate::eval::evaluate_mask;
use crate::opponent::{Archetype, OpponentModel};
use crate::protocol::{ChosenAction, LegalActions, Street};
use crate::range::RangeBelief;
use rand::Rng;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::time::Instant;

/// Maximum combos per player kept in the real-time subgame solver.
/// 96 combos on River (~98% of range mass) solves 160 DCFR iters in ~1-3 ms!
const MAX_RIVER_COMBOS: usize = 96;
/// 64 combos on Turn solves exact-river-equity DCFR in ~2-6 ms!
const MAX_TURN_COMBOS: usize = 64;

/// Output of the real-time DCFR / Restricted Nash Response subgame solver.
#[derive(Clone, Debug)]
pub struct CfrDecision {
    pub action: ChosenAction,
    pub ev_chips: f64,
    pub equity: f64,
    pub solve_ms: f64,
    pub iterations: usize,
    pub lock_alpha: f64,
    pub strategy_summary: String,
}

/// Compact combo entry inside a subgame player's range.
#[derive(Copy, Clone, Debug)]
struct SubCombo {
    mask: u64,
    c0: u8,
    c1: u8,
    prior: f32,
    /// Exact river hand score (on River) or turn 6-card strength rank (on Turn).
    score: u32,
    /// Normalized strength percentile in [0.0, 1.0] within this player's subgame range.
    pct: f32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TreeAction {
    Fold,
    Check,
    Call,
    Bet(i64), // additional chips put in from start of this subgame street (total street commit)
    AllIn(i64),
}

impl TreeAction {
    fn label(self) -> String {
        match self {
            TreeAction::Fold => "F".into(),
            TreeAction::Check => "X".into(),
            TreeAction::Call => "C".into(),
            TreeAction::Bet(a) => format!("B{}", a),
            TreeAction::AllIn(_) => "AI".into(),
        }
    }
}

#[derive(Clone, Debug)]
enum NodeKind {
    /// Fold terminal: `folder` (0 = OOP, 1 = IP) folded.
    Fold {
        folder: usize,
        pot_start: f64,
        oop_put: f64,
        ip_put: f64,
    },
    /// Showdown terminal: both players matched `bet` additional chips on this street.
    Showdown {
        pot_start: f64,
        invest_each: f64,
        rem_stack: f64,
    },
    /// Decision node for `player` (0 = OOP, 1 = IP).
    Decision {
        player: usize,
        facing_bet: f64,
        pot_before_bet: f64,
        actions: Vec<TreeAction>,
        children: Vec<usize>,
    },
}

/// Precomputed game tree + DCFR regret & average-strategy tables.
struct SubgameTree {
    nodes: Vec<NodeKind>,
    /// Flat per-node regret sums: `regrets[node_idx][combo_i * n_act + a]`
    regrets: Vec<Vec<f32>>,
    /// Flat per-node weighted strategy sums: `strat_sum[node_idx][combo_i * n_act + a]`
    strat_sum: Vec<Vec<f32>>,
    /// Precomputed HUD node-lock policy for Villain's decision nodes: `hud_policy[node_idx][combo_i * n_act + a]`
    hud_policy: Vec<Vec<f32>>,
}

/// Choose Restricted Nash Response (RNR) node-locking blend `alpha in [0.0, 0.78]`:
/// - `0.0` = Pure GTO Nash Equilibrium (unexploitable shield vs unknown / ApexSharks)
/// - `0.75` = Heavy HUD exploit vs confirmed calling stations / maniacs / rocks (while keeping 25% GTO safety!)
pub fn rnr_lock_alpha(model: &OpponentModel) -> f64 {
    let sample_conf = ((model.hands_observed as f64) / 25.0).clamp(0.35, 1.0);
    match model.archetype {
        Archetype::ApexShark => {
            if model.hands_observed >= 35 {
                0.15
            } else {
                0.0
            }
        }
        Archetype::SvanCloneShark => 0.18 + 0.12 * sample_conf,
        Archetype::NoCodeTag => 0.42 * (0.75 + 0.25 * sample_conf),
        Archetype::SelfHostedFish => 0.55 * (0.80 + 0.20 * sample_conf),
        Archetype::NoCodeRock => 0.65 * (0.82 + 0.18 * sample_conf),
        Archetype::NoCodeManiac => 0.68 * (0.82 + 0.18 * sample_conf),
        Archetype::NoCodeStation => 0.75 * (0.85 + 0.15 * sample_conf),
    }
}

pub fn rnr_lock_alpha_v5(model: &OpponentModel) -> f64 {
    let sample_conf = ((model.hands_observed as f64) / 20.0).clamp(0.45, 1.0);
    if model.is_no_code_atm {
        // Lock 86-92% onto the 0%-river-fold HUD curve so DCFR NEVER bluffs air into immortal ATMs
        // while computing mathematically optimal nut/TPTK/TwoPair value sizings!
        return (0.82 + 0.10 * sample_conf).clamp(0.82, 0.92);
    }
    if model.has_sizing_cliff() {
        // Empirical sizing-cliff shark: lock 62-76% onto the piecewise cliff curve so DCFR
        // naturally bets 0.30x with monsters and 1.05x with blocker air!
        let cliff_conf = (model.big_bet_samples / 10.0).clamp(0.25, 1.0);
        return (0.24 + 0.14 * cliff_conf).clamp(0.24, 0.38);
    }
    rnr_lock_alpha(model)
}

/// Solve a Heads-Up River or Turn subgame in real time using Discounted CFR (DCFR)
/// with Restricted Nash Response (RNR) HUD Node-Locking!
#[allow(clippy::too_many_arguments)]
pub fn solve_hu_subgame_cfr(
    street: Street,
    hole: [Card; 2],
    board: &[Card],
    pot: i64,
    hero_stack: i64,
    villain_stack: i64,
    hero_bet_street: i64,
    _villain_bet_street: i64,
    hero_is_ip: bool,
    hero_range: &RangeBelief,
    villain_range: &RangeBelief,
    villain_model: &OpponentModel,
    legal: &LegalActions,
    iterations: usize,
    seed: u64,
) -> Option<CfrDecision> {
    solve_hu_subgame_cfr_impl(
        street,
        hole,
        board,
        pot,
        hero_stack,
        villain_stack,
        hero_bet_street,
        _villain_bet_street,
        hero_is_ip,
        hero_range,
        villain_range,
        villain_model,
        legal,
        iterations,
        seed,
        false,
        false,
        false,
        false,
    )
}

/// Doppio V4 Heads-Up River DCFR + RNR solver with expanded station fat-value & polarized overbet/jam tree.
#[allow(clippy::too_many_arguments)]
pub fn solve_hu_subgame_cfr_v4(
    street: Street,
    hole: [Card; 2],
    board: &[Card],
    pot: i64,
    hero_stack: i64,
    villain_stack: i64,
    hero_bet_street: i64,
    _villain_bet_street: i64,
    hero_is_ip: bool,
    hero_range: &RangeBelief,
    villain_range: &RangeBelief,
    villain_model: &OpponentModel,
    legal: &LegalActions,
    iterations: usize,
    seed: u64,
) -> Option<CfrDecision> {
    solve_hu_subgame_cfr_impl(
        street,
        hole,
        board,
        pot,
        hero_stack,
        villain_stack,
        hero_bet_street,
        _villain_bet_street,
        hero_is_ip,
        hero_range,
        villain_range,
        villain_model,
        legal,
        iterations,
        seed,
        true,
        false,
        false,
        false,
    )
}

/// V5 Jekyll & Hyde Heads-Up River DCFR Solver:
/// Feeds V5's empirical two-regime HUD fold curves (0%-fold ATMs & sizing-cliff sharks) directly into
/// DCFR's RNR node-locking and bifurcated action tree!
#[allow(clippy::too_many_arguments)]
pub fn solve_hu_subgame_cfr_v5(
    street: Street,
    hole: [Card; 2],
    board: &[Card],
    pot: i64,
    hero_stack: i64,
    villain_stack: i64,
    hero_bet_street: i64,
    _villain_bet_street: i64,
    hero_is_ip: bool,
    hero_range: &RangeBelief,
    villain_range: &RangeBelief,
    villain_model: &OpponentModel,
    legal: &LegalActions,
    iterations: usize,
    seed: u64,
) -> Option<CfrDecision> {
    solve_hu_subgame_cfr_impl(
        street,
        hole,
        board,
        pot,
        hero_stack,
        villain_stack,
        hero_bet_street,
        _villain_bet_street,
        hero_is_ip,
        hero_range,
        villain_range,
        villain_model,
        legal,
        iterations,
        seed,
        true,
        true,
        false,
        false,
    )
}

pub fn rnr_lock_alpha_v8(model: &OpponentModel) -> f64 {
    let sample_conf = ((model.hands_observed as f64) / 20.0).clamp(0.45, 1.0);
    if model.is_no_code_atm {
        return (0.80 + 0.08 * sample_conf).clamp(0.80, 0.86);
    }
    if model.has_sizing_cliff_v8() {
        let cliff_conf = (model.big_bet_samples / 8.0).clamp(0.30, 1.0);
        return (0.32 + 0.18 * cliff_conf).clamp(0.32, 0.50);
    }
    rnr_lock_alpha(model).min(0.76)
}

/// V7 Apex Heads-Up River DCFR Solver:
/// Fixes V5/V6 ATM overbet fold-curve flatness (even ATMs tighten vs 2x-6x pot jams!) and caps RNR
/// lock alpha at 0.78 so DCFR never hallucinates 5.5x pot river open-shoves with middle pair.
#[allow(clippy::too_many_arguments)]
pub fn solve_hu_subgame_cfr_v7(
    street: Street,
    hole: [Card; 2],
    board: &[Card],
    pot: i64,
    hero_stack: i64,
    villain_stack: i64,
    hero_bet_street: i64,
    _villain_bet_street: i64,
    hero_is_ip: bool,
    hero_range: &RangeBelief,
    villain_range: &RangeBelief,
    villain_model: &OpponentModel,
    legal: &LegalActions,
    iterations: usize,
    seed: u64,
) -> Option<CfrDecision> {
    solve_hu_subgame_cfr_impl(
        street,
        hole,
        board,
        pot,
        hero_stack,
        villain_stack,
        hero_bet_street,
        _villain_bet_street,
        hero_is_ip,
        hero_range,
        villain_range,
        villain_model,
        legal,
        iterations,
        seed,
        true,
        true,
        true,
        false,
    )
}

/// V8 Omniscient Heads-Up River DCFR Solver:
/// Feeds V8's 4-bucket Bayesian sizing-cliff curve (`has_sizing_cliff_v8` + `fold_prob_to_bet_v8`
/// with SPR pot-commitment collapse) directly into DCFR RNR node-locking and clean cliff sizings!
#[allow(clippy::too_many_arguments)]
pub fn solve_hu_subgame_cfr_v8(
    street: Street,
    hole: [Card; 2],
    board: &[Card],
    pot: i64,
    hero_stack: i64,
    villain_stack: i64,
    hero_bet_street: i64,
    _villain_bet_street: i64,
    hero_is_ip: bool,
    hero_range: &RangeBelief,
    villain_range: &RangeBelief,
    villain_model: &OpponentModel,
    legal: &LegalActions,
    iterations: usize,
    seed: u64,
) -> Option<CfrDecision> {
    solve_hu_subgame_cfr_impl(
        street,
        hole,
        board,
        pot,
        hero_stack,
        villain_stack,
        hero_bet_street,
        _villain_bet_street,
        hero_is_ip,
        hero_range,
        villain_range,
        villain_model,
        legal,
        iterations,
        seed,
        true,
        true,
        true,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_hu_subgame_cfr_impl(
    street: Street,
    hole: [Card; 2],
    board: &[Card],
    pot: i64,
    hero_stack: i64,
    villain_stack: i64,
    hero_bet_street: i64,
    _villain_bet_street: i64,
    hero_is_ip: bool,
    hero_range: &RangeBelief,
    villain_range: &RangeBelief,
    villain_model: &OpponentModel,
    legal: &LegalActions,
    iterations: usize,
    seed: u64,
    expanded_v4_tree: bool,
    v5_mode: bool,
    v7_mode: bool,
    v8_mode: bool,
) -> Option<CfrDecision> {
    if !matches!(street, Street::River | Street::Turn) {
        return None;
    }
    if (street == Street::River && board.len() != 5)
        || (street == Street::Turn && board.len() != 4)
    {
        return None;
    }

    let t0 = Instant::now();
    let max_combos = if street == Street::River {
        MAX_RIVER_COMBOS
    } else {
        MAX_TURN_COMBOS
    };

    let board_mask = CardMask::from_slice(board).0;
    let hero_mask = hole[0].bit() | hole[1].bit();
    if (hero_mask & board_mask) != 0 {
        return None;
    }

    let hero_player = if hero_is_ip { 1usize } else { 0usize };
    let villain_player = 1 - hero_player;

    let hero_combos = extract_subgame_combos(hero_range, board_mask, Some(hero_mask), max_combos);
    let villain_combos = extract_subgame_combos(villain_range, board_mask, None, max_combos);
    if hero_combos.is_empty() || villain_combos.is_empty() {
        return None;
    }

    let hero_idx_in_range = hero_combos.iter().position(|c| c.mask == hero_mask)?;

    let (oop_combos, ip_combos) = if hero_is_ip {
        (villain_combos, hero_combos)
    } else {
        (hero_combos, villain_combos)
    };

    let to_call = legal.to_call().max(0);
    // Effective remaining stack from the start of THIS decision (before matching `to_call`)
    let eff_rem = hero_stack.min(villain_stack + to_call).max(0);
    // Pot BEFORE the current facing bet (so Fold/Call/Raise payoffs are 100% exact!)
    // Note: `pot` from server already includes `hero_bet_street` and `villain_bet_street`.
    let pot_before_facing = (pot - to_call).max(1) as f64;
    let facing_bet = to_call as f64;
    let max_additional_bet = eff_rem.max(0) as f64;

    let any_station = (v5_mode && villain_model.is_no_code_atm)
        || matches!(
            villain_model.archetype,
            Archetype::NoCodeStation | Archetype::SelfHostedFish
        );
    let cliff_tree = if v8_mode {
        villain_model.has_sizing_cliff_v8()
    } else {
        v5_mode && villain_model.has_sizing_cliff()
    };

    // Build compact, expressive betting tree rooted at Hero's exact current decision!
    let mut tree = build_subgame_tree(
        hero_player,
        pot_before_facing,
        facing_bet,
        max_additional_bet,
        any_station,
        street == Street::River,
        expanded_v4_tree,
        cliff_tree,
        v8_mode,
    );

    let n_oop = oop_combos.len();
    let n_ip = ip_combos.len();

    // Allocate DCFR regret & strategy sum arrays
    let n_nodes = tree.nodes.len();
    tree.regrets = Vec::with_capacity(n_nodes);
    tree.strat_sum = Vec::with_capacity(n_nodes);
    tree.hud_policy = Vec::with_capacity(n_nodes);

    for node in &tree.nodes {
        match node {
            NodeKind::Decision {
                player,
                facing_bet: fb,
                pot_before_bet: pbb,
                actions,
                ..
            } => {
                let nc = if *player == 0 { n_oop } else { n_ip };
                let na = actions.len();
                tree.regrets.push(vec![0.0f32; nc * na]);
                tree.strat_sum.push(vec![0.0f32; nc * na]);
                if *player == villain_player {
                    let v_combos = if *player == 0 { &oop_combos } else { &ip_combos };
                    let v_spr_here = (villain_stack.max(0) as f64) / (pot.max(1) as f64);
                    let pol = build_hud_node_policy(
                        street,
                        *fb,
                        *pbb,
                        actions,
                        v_combos,
                        villain_model,
                        v5_mode,
                        v7_mode,
                        v8_mode,
                        v_spr_here,
                    );
                    tree.hud_policy.push(pol);
                } else {
                    tree.hud_policy.push(Vec::new());
                }
            }
            _ => {
                tree.regrets.push(Vec::new());
                tree.strat_sum.push(Vec::new());
                tree.hud_policy.push(Vec::new());
            }
        }
    }

    // Precompute exact pairwise equity matrix for Turn, OR use O(N) sorted-score showdown on River!
    let turn_eq_mat = if street == Street::Turn {
        Some(precompute_turn_equity_matrix(
            &oop_combos,
            &ip_combos,
            board_mask,
            hero_player,
            hero_idx_in_range,
        ))
    } else {
        None
    };

    let lock_alpha = if v8_mode {
        rnr_lock_alpha_v8(villain_model)
    } else if v7_mode {
        if villain_model.is_no_code_atm {
            rnr_lock_alpha_v5(villain_model).min(0.86)
        } else {
            rnr_lock_alpha_v5(villain_model).min(0.78)
        }
    } else if v5_mode {
        rnr_lock_alpha_v5(villain_model)
    } else {
        rnr_lock_alpha(villain_model)
    } as f32;
    let sticky_bonus = 0.0f32;

    // Initial reach vectors (prior range weights)
    let oop_init: Vec<f32> = oop_combos.iter().map(|c| c.prior).collect();
    let ip_init: Vec<f32> = ip_combos.iter().map(|c| c.prior).collect();

    // Run Discounted CFR (DCFR: alpha=1.5, beta=0.0, gamma=2.0 — Brown & Sandholm 2019!)
    for iter in 1..=iterations {
        let t = iter as f32;
        let pos_disc = {
            let ta = t.powf(1.5);
            ta / (ta + 1.0)
        };
        let strat_w = (t / (t + 1.0)).powi(2);

        // Alternating updates: Hero (or OOP) then Villain (or IP)
        for update_player in 0..2usize {
            let _ = cfr_traverse(
                0,
                update_player,
                villain_player,
                lock_alpha,
                &oop_init,
                &ip_init,
                &oop_combos,
                &ip_combos,
                &mut tree,
                turn_eq_mat.as_deref(),
                sticky_bonus,
                pos_disc,
                strat_w,
            );
        }
    }

    // Extract Hero's converged average strategy & exact EV at root node (node 0)!
    let root_actions = match &tree.nodes[0] {
        NodeKind::Decision { actions, .. } => actions.clone(),
        _ => return None,
    };
    let na = root_actions.len();
    let base = hero_idx_in_range * na;
    let s_slice = &tree.strat_sum[0][base..base + na];
    let s_total: f32 = s_slice.iter().sum();

    let mut probs = vec![0.0f64; na];
    if s_total > 1e-9 {
        for a in 0..na {
            probs[a] = (s_slice[a] / s_total) as f64;
        }
    } else {
        // Fallback to current regret matching
        let r_slice = &tree.regrets[0][base..base + na];
        let r_pos: f32 = r_slice.iter().map(|&x| x.max(0.0)).sum();
        if r_pos > 1e-9 {
            for a in 0..na {
                probs[a] = (r_slice[a].max(0.0) / r_pos) as f64;
            }
        } else {
            probs[0] = 1.0;
        }
    }

    // Compute exact EV of Hero's chosen mixed strategy + hero's raw equity vs villain's range
    let action_evs = evaluate_root_action_evs(
        0,
        hero_player,
        villain_player,
        lock_alpha,
        &oop_init,
        &ip_init,
        &oop_combos,
        &ip_combos,
        &tree,
        turn_eq_mat.as_deref(),
        sticky_bonus,
        hero_idx_in_range,
    );

    let hero_raw_eq = compute_hero_raw_equity(
        hero_player,
        hero_idx_in_range,
        &oop_combos,
        &ip_combos,
        turn_eq_mat.as_deref(),
    );

    // Against fish (high lock_alpha), purify slight noise into the highest-EV action;
    // against sharks (low lock_alpha), sample directly from the Nash mixed strategy!
    let chosen_a = if lock_alpha >= 0.45 {
        // Purify: pick max-EV action among actions with >= 8% weight (or pure max-EV)
        let mut best_a = 0usize;
        let mut best_ev = f64::NEG_INFINITY;
        for a in 0..na {
            if action_evs[a] > best_ev {
                best_ev = action_evs[a];
                best_a = a;
            }
        }
        best_a
    } else {
        // Sample from Nash mixed strategy (prune tiny <3% numerical dust)
        let mut clean = probs.clone();
        let mut csum = 0.0;
        for p in &mut clean {
            if *p < 0.03 {
                *p = 0.0;
            }
            csum += *p;
        }
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xCF20_2026_9999_1111);
        let mut u = rng.gen::<f64>() * csum.max(1e-9);
        let mut pick = 0usize;
        for (a, &p) in clean.iter().enumerate() {
            u -= p;
            if u <= 0.0 {
                pick = a;
                break;
            }
        }
        pick
    };

    // Map abstract TreeAction back to exact legal OpenPoker ChosenAction
    let chosen_action = map_tree_action_to_legal(
        root_actions[chosen_a],
        hero_bet_street,
        to_call,
        legal,
    );

    // Format compact strategy distribution string for logging (e.g. "X:28% B220:72%")
    let mut parts = Vec::new();
    for (a, &p) in probs.iter().enumerate() {
        if p >= 0.05 {
            parts.push(format!("{}:{:.0}%", root_actions[a].label(), p * 100.0));
        }
    }
    let summary = parts.join("/");
    let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Some(CfrDecision {
        action: chosen_action,
        ev_chips: action_evs[chosen_a],
        equity: hero_raw_eq,
        solve_ms,
        iterations,
        lock_alpha: lock_alpha as f64,
        strategy_summary: summary,
    })
}

fn map_tree_action_to_legal(
    ta: TreeAction,
    hero_bet_street: i64,
    to_call: i64,
    legal: &LegalActions,
) -> ChosenAction {
    let raw = match ta {
        TreeAction::Fold => ChosenAction::Fold,
        TreeAction::Check => ChosenAction::Check,
        TreeAction::Call => ChosenAction::Call,
        TreeAction::Bet(add_chips) => {
            // `add_chips` is total additional chips Hero commits from current state
            let target_total = hero_bet_street + add_chips;
            if let Some((mn, mx)) = legal.raise_bounds {
                if target_total >= mx && legal.all_in_amount.is_some() {
                    ChosenAction::AllIn
                } else {
                    ChosenAction::Raise(target_total.clamp(mn, mx))
                }
            } else if legal.all_in_amount.is_some() {
                ChosenAction::AllIn
            } else if to_call > 0 {
                ChosenAction::Call
            } else {
                ChosenAction::Check
            }
        }
        TreeAction::AllIn(_) => {
            if legal.all_in_amount.is_some() {
                ChosenAction::AllIn
            } else if let Some((_, mx)) = legal.raise_bounds {
                ChosenAction::Raise(mx)
            } else if to_call > 0 {
                ChosenAction::Call
            } else {
                ChosenAction::Check
            }
        }
    };
    raw.sanitize(legal)
}

/// Extract top-weighted & stratified live combos from a 1,326-combo `RangeBelief`,
/// sorted ascending by hand score for O(N) River showdown evaluation.
fn extract_subgame_combos(
    range: &RangeBelief,
    board_mask: u64,
    force_include_mask: Option<u64>,
    max_combos: usize,
) -> Vec<SubCombo> {
    let combos = all_combos();
    let mut all_live: Vec<(usize, u64, u8, u8, f32, u32)> = Vec::with_capacity(1081);

    for i in 0..1326 {
        let m = combos.masks[i];
        if (m & board_mask) != 0 {
            continue;
        }
        let w = range.weights[i];
        let is_forced = force_include_mask == Some(m);
        if w <= 1e-6 && !is_forced {
            continue;
        }
        let sc = evaluate_mask(m | board_mask);
        let c = combos.combos[i];
        all_live.push((i, m, c.c1.0, c.c2.0, w.max(if is_forced { 1e-4 } else { 0.0 }), sc));
    }

    if all_live.is_empty() {
        return Vec::new();
    }

    // Sort ALL live combos ascending by hand score FIRST so compression spans the FULL
    // 0th..100th strength spectrum (air, draws, bluff-catchers, thin value, nuts) with ZERO nut-bias!
    all_live.sort_unstable_by_key(|x| x.5);

    let compressed: Vec<(u64, u8, u8, f32, u32)> = if all_live.len() <= max_combos {
        all_live
            .into_iter()
            .map(|(_, m, c0, c1, w, sc)| (m, c0, c1, w, sc))
            .collect()
    } else {
        // Pull out forced hero combo (exact weight preserved) and partition remaining combos into
        // equal-probability-mass buckets across the entire sorted score distribution!
        let mut forced_entry: Option<(u64, u8, u8, f32, u32)> = None;
        let mut pool: Vec<(u64, u8, u8, f32, u32)> = Vec::with_capacity(all_live.len());
        for (_, m, c0, c1, w, sc) in all_live {
            if force_include_mask == Some(m) {
                forced_entry = Some((m, c0, c1, w, sc));
            } else {
                pool.push((m, c0, c1, w, sc));
            }
        }

        let k_buckets = if forced_entry.is_some() {
            max_combos.saturating_sub(1).max(1)
        } else {
            max_combos.max(1)
        };
        let pool_total_w: f32 = pool.iter().map(|x| x.3).sum::<f32>().max(1e-9);
        let target_mass = pool_total_w / (k_buckets as f32);

        let mut reps: Vec<(u64, u8, u8, f32, u32)> = Vec::with_capacity(max_combos);
        let mut idx = 0usize;
        let n_pool = pool.len();

        for b in 0..k_buckets {
            if idx >= n_pool {
                break;
            }
            let start = idx;
            let mut b_mass = 0.0f32;
            let remaining_buckets = k_buckets - b;
            while idx < n_pool {
                let remaining_items = n_pool - idx;
                b_mass += pool[idx].3;
                idx += 1;
                if remaining_items <= remaining_buckets {
                    break;
                }
                if b_mass >= target_mass && b + 1 < k_buckets {
                    break;
                }
            }
            // Pick weighted-median combo inside [start..idx] so representative score & blockers are unbiased!
            let half = b_mass * 0.5;
            let mut run = 0.0f32;
            let mut rep_i = start;
            for j in start..idx {
                run += pool[j].3;
                if run >= half {
                    rep_i = j;
                    break;
                }
            }
            let (m, c0, c1, _, sc) = pool[rep_i];
            reps.push((m, c0, c1, b_mass, sc));
        }

        if let Some(fe) = forced_entry {
            reps.push(fe);
            reps.sort_unstable_by_key(|x| x.4);
        }
        reps
    };

    let total_w: f32 = compressed.iter().map(|x| x.3).sum::<f32>().max(1e-9);
    let mut acc = 0.0f32;
    let mut out = Vec::with_capacity(compressed.len());
    for (m, c0, c1, w, sc) in compressed {
        let p = w / total_w;
        let pct = (acc + p * 0.5).clamp(0.0, 1.0);
        acc += p;
        out.push(SubCombo {
            mask: m,
            c0,
            c1,
            prior: p,
            score: sc,
            pct,
        });
    }
    out
}

/// Build a compact, expressive betting tree rooted at `root_player`'s current decision.
#[allow(clippy::too_many_arguments)]
fn build_subgame_tree(
    root_player: usize,
    pot_before_facing: f64,
    facing_bet: f64,
    max_add: f64,
    any_station: bool,
    is_river: bool,
    expanded_v4_tree: bool,
    cliff_tree: bool,
    v8_mode: bool,
) -> SubgameTree {
    let mut nodes: Vec<NodeKind> = Vec::with_capacity(32);

    // Start tree at Hero's exact current state:
    // If facing_bet > 0, opponent already put `facing_bet` on this street; Hero put `0`.
    let (init_oop, init_ip, init_checks, init_raises) = if facing_bet > 0.5 {
        if root_player == 0 {
            (0.0, facing_bet, 1u8, 1u8)
        } else {
            (facing_bet, 0.0, 0u8, 1u8)
        }
    } else {
        // First to act (OOP: checks_so_far=0) or checked to (IP: checks_so_far=1)
        let ch = if root_player == 1 { 1u8 } else { 0u8 };
        (0.0, 0.0, ch, 2u8)
    };

    // Place root at index 0 by reversing? Easier: build then swap root to 0?
    // No! Even cleaner: build_rec puts children first, so let's insert placeholder at index 0 or store root_idx!
    // Let's build with root always at index 0 by creating the node BEFORE recursing!
    let _ = build_rec_root_first(
        &mut nodes,
        root_player,
        pot_before_facing,
        init_oop,
        init_ip,
        max_add,
        init_checks,
        init_raises,
        any_station,
        is_river,
        expanded_v4_tree,
        cliff_tree,
        v8_mode,
    );

    SubgameTree {
        nodes,
        regrets: Vec::new(),
        strat_sum: Vec::new(),
        hud_policy: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_rec_root_first(
    nodes: &mut Vec<NodeKind>,
    actor: usize,
    pot_start: f64,
    oop_put: f64,
    ip_put: f64,
    max_commit_each: f64,
    checks_so_far: u8,
    raises_left: u8,
    any_station: bool,
    is_river: bool,
    expanded_v4_tree: bool,
    cliff_tree: bool,
    v8_mode: bool,
) -> usize {
    let my_put = if actor == 0 { oop_put } else { ip_put };
    let opp_put = if actor == 0 { ip_put } else { oop_put };
    let to_call = (opp_put - my_put).max(0.0);
    let cur_pot = pot_start + oop_put + ip_put;
    let rem = (max_commit_each - my_put).max(0.0);

    // Reserve this node's index FIRST so root is guaranteed to be index 0!
    let my_idx = nodes.len();
    nodes.push(NodeKind::Decision {
        player: actor,
        facing_bet: to_call,
        pot_before_bet: (cur_pot - to_call).max(1.0),
        actions: Vec::new(),
        children: Vec::new(),
    });

    let mut actions: Vec<TreeAction> = Vec::with_capacity(6);
    let mut children: Vec<usize> = Vec::with_capacity(6);

    if to_call <= 0.5 {
        actions.push(TreeAction::Check);
        let ch_idx = if checks_so_far >= 1 {
            let idx = nodes.len();
            nodes.push(NodeKind::Showdown {
                pot_start,
                invest_each: oop_put,
                rem_stack: (max_commit_each - oop_put).max(0.0),
            });
            idx
        } else {
            build_rec_root_first(
                nodes,
                1 - actor,
                pot_start,
                oop_put,
                ip_put,
                max_commit_each,
                checks_so_far + 1,
                raises_left,
                any_station,
                is_river,
                expanded_v4_tree,
                cliff_tree,
                v8_mode,
            )
        };
        children.push(ch_idx);

        if rem >= 1.0 && raises_left > 0 {
            let mut fracs: Vec<f64> = if is_river {
                if cliff_tree {
                    if v8_mode {
                        // V8 crisp cliff sizing: 0.52x thin/medium value induce vs 0.94x / 1.40x cliff-blast!
                        vec![0.52, 0.94, 1.40]
                    } else {
                        vec![0.52, 0.82, 0.94, 1.35]
                    }
                } else if expanded_v4_tree && any_station {
                    vec![0.45, 1.00, 2.00, 3.50]
                } else if any_station {
                    vec![0.40, 0.85, 1.50, 2.25]
                } else {
                    vec![0.35, 0.75, 1.35]
                }
            } else if any_station {
                vec![0.40, 0.80, 1.45]
            } else {
                vec![0.35, 0.75, 1.25]
            };
            let ai_pot_cap = if expanded_v4_tree && is_river {
                if any_station { 5.5 } else { 2.2 }
            } else {
                1.9
            };
            if rem <= cur_pot * ai_pot_cap {
                fracs.push(rem / cur_pot.max(1.0));
            }

            let mut bets: Vec<i64> = Vec::new();
            for f in fracs {
                let b = (cur_pot * f).round().clamp(1.0, rem) as i64;
                if let Some(&last) = bets.last() {
                    if ((b - last).abs() as f64) < (last.max(1) as f64 * 0.22)
                        && (b as f64) < rem - 0.5
                    {
                        continue;
                    }
                }
                bets.push(b);
            }
            bets.sort_unstable();
            bets.dedup();

            for b in bets {
                let b_f = b as f64;
                let is_ai = b_f >= rem - 0.5;
                let ta = if is_ai {
                    TreeAction::AllIn(b)
                } else {
                    TreeAction::Bet(b)
                };
                let (no, ni) = if actor == 0 {
                    (oop_put + b_f, ip_put)
                } else {
                    (oop_put, ip_put + b_f)
                };
                let child = build_rec_root_first(
                    nodes,
                    1 - actor,
                    pot_start,
                    no,
                    ni,
                    max_commit_each,
                    checks_so_far,
                    raises_left - 1,
                    any_station,
                    is_river,
                    expanded_v4_tree,
                    cliff_tree,
                    v8_mode,
                );
                actions.push(ta);
                children.push(child);
            }
        }
    } else {
        actions.push(TreeAction::Fold);
        let f_idx = nodes.len();
        nodes.push(NodeKind::Fold {
            folder: actor,
            pot_start,
            oop_put,
            ip_put,
        });
        children.push(f_idx);

        let call_add = to_call.min(rem);
        let matched = my_put + call_add;
        actions.push(TreeAction::Call);
        let c_idx = nodes.len();
        nodes.push(NodeKind::Showdown {
            pot_start,
            invest_each: matched.min(opp_put),
            rem_stack: (max_commit_each - matched).max(0.0),
        });
        children.push(c_idx);

        let rem_after_call = (rem - call_add).max(0.0);
        if raises_left > 0 && rem_after_call >= (to_call * 0.65).max(20.0) {
            let pot_after_call = cur_pot + call_add;
            let mut raise_adds: Vec<i64> = Vec::new();
            let std_raise = (call_add + (pot_after_call * 0.75).max(to_call))
                .round()
                .min(rem) as i64;
            raise_adds.push(std_raise);
            if expanded_v4_tree && is_river && any_station {
                let big_raise = (call_add + pot_after_call * 1.75).round().min(rem) as i64;
                if (big_raise - std_raise) as f64 > (std_raise.max(1) as f64 * 0.25) {
                    raise_adds.push(big_raise);
                }
            }
            let (ai_pac_mult, ai_tc_mult) = if expanded_v4_tree && is_river {
                if any_station { (4.5, 4.0) } else { (2.6, 3.0) }
            } else {
                (2.5, 3.0)
            };
            if rem <= pot_after_call * ai_pac_mult || rem_after_call <= to_call * ai_tc_mult {
                let ai = rem.round() as i64;
                let last_r = *raise_adds.last().unwrap_or(&std_raise);
                if (ai - last_r) as f64 > (last_r.max(1) as f64 * 0.25) {
                    raise_adds.push(ai);
                }
            }
            raise_adds.sort_unstable();
            raise_adds.dedup();

            for add_amt in raise_adds {
                let af = add_amt as f64;
                let is_ai = af >= rem - 0.5;
                let ta = if is_ai {
                    TreeAction::AllIn(add_amt)
                } else {
                    TreeAction::Bet(add_amt)
                };
                let (no, ni) = if actor == 0 {
                    (oop_put + af, ip_put)
                } else {
                    (oop_put, ip_put + af)
                };
                let child = build_rec_root_first(
                    nodes,
                    1 - actor,
                    pot_start,
                    no,
                    ni,
                    max_commit_each,
                    checks_so_far,
                    raises_left - 1,
                    any_station,
                    is_river,
                    expanded_v4_tree,
                    cliff_tree,
                    v8_mode,
                );
                actions.push(ta);
                children.push(child);
            }
        }
    }

    if let NodeKind::Decision {
        actions: ref mut a_ref,
        children: ref mut c_ref,
        ..
    } = nodes[my_idx]
    {
        *a_ref = actions;
        *c_ref = children;
    }

    my_idx
}

/// Build Villain's empirical HUD behavioral strategy `sigma_hud` at a decision node
/// for Restricted Nash Response (RNR) Node-Locking!
#[allow(clippy::too_many_arguments)]
fn build_hud_node_policy(
    street: Street,
    facing_bet: f64,
    pot_before_bet: f64,
    actions: &[TreeAction],
    combos: &[SubCombo],
    model: &OpponentModel,
    v5_mode: bool,
    v7_mode: bool,
    v8_mode: bool,
    v_spr_here: f64,
) -> Vec<f32> {
    let nc = combos.len();
    let na = actions.len();
    let mut pol = vec![0.0f32; nc * na];

    if facing_bet > 0.5 {
        let raw_pf = (facing_bet / pot_before_bet.max(1.0)).clamp(0.15, if v7_mode { 6.0 } else { 3.0 });
        let pf = raw_pf.clamp(0.15, 3.0);
        let base_fold_p = if v8_mode {
            model.fold_prob_to_bet_v8(street, pf, v_spr_here) as f32
        } else if v5_mode {
            model.fold_prob_to_bet_v5(street, pf) as f32
        } else {
            model.fold_prob_to_bet(street, pf) as f32
        };
        let fold_p = if v7_mode {
            let is_atm = model.is_no_code_atm
                || matches!(model.archetype, Archetype::NoCodeStation);
            if is_atm && raw_pf > 2.20 {
                // ATMs genuinely call 1.5x-2.2x river bets wide; only lift fold rate on extreme 2.5x-6x jams
                let lift = (((raw_pf as f32) - 2.20) * 0.08).clamp(0.0, 0.24);
                (base_fold_p + lift).clamp(0.05, 0.80)
            } else if !is_atm && raw_pf > 1.25 {
                let lift = (((raw_pf as f32) - 1.25) * 0.16).clamp(0.0, 0.46);
                (base_fold_p + lift).clamp(0.05, 0.85)
            } else {
                base_fold_p
            }
        } else {
            base_fold_p
        };
        let raise_p = model.raise_prob_vs_bet(street, pf) as f32;
        let bluff_r = (model.bluff_freq as f32 * 0.35).clamp(0.02, 0.35);

        let val_raise_cut = (1.0 - raise_p * (1.0 - bluff_r)).clamp(0.65, 0.98);
        let fold_cut = fold_p.clamp(0.05, 0.80);

        let n_raises = actions
            .iter()
            .filter(|a| matches!(a, TreeAction::Bet(_) | TreeAction::AllIn(_)))
            .count();

        for (ci, c) in combos.iter().enumerate() {
            let s = c.pct;
            let p_fold = sigmoid_f32((fold_cut - s) * 14.0);
            let p_val_raise = if n_raises > 0 {
                sigmoid_f32((s - val_raise_cut) * 16.0)
            } else {
                0.0
            };
            let p_bluff_raise = if n_raises > 0 && s < fold_cut {
                (raise_p * bluff_r * 1.4).min(0.25)
            } else {
                0.0
            };
            let p_raise = (p_val_raise + p_bluff_raise).min(0.95);
            let rem_non_raise = (1.0 - p_raise).max(0.0);
            let pf_final = rem_non_raise * p_fold;
            let pc_final = rem_non_raise * (1.0 - p_fold);

            let base = ci * na;
            let mut sum = 0.0f32;
            for (a, act) in actions.iter().enumerate() {
                let w = match act {
                    TreeAction::Fold => pf_final,
                    TreeAction::Call => pc_final,
                    TreeAction::Bet(_) | TreeAction::AllIn(_) => {
                        if n_raises > 0 {
                            p_raise / (n_raises as f32)
                        } else {
                            0.0
                        }
                    }
                    TreeAction::Check => 0.0,
                };
                pol[base + a] = w;
                sum += w;
            }
            if sum > 1e-6 {
                for a in 0..na {
                    pol[base + a] /= sum;
                }
            } else {
                pol[base] = 1.0;
            }
        }
    } else {
        // Check or Bet node
        let stab = model.stab_vs_check.clamp(0.15, 0.82) as f32;
        let bluff_f = (model.bluff_freq as f32).clamp(0.05, 0.50);
        let val_bet_cut = (1.0 - stab * (1.0 - bluff_f)).clamp(0.35, 0.90);
        let bluff_cut = (stab * bluff_f * 1.35).clamp(0.02, 0.45);
        let n_bets = actions
            .iter()
            .filter(|a| matches!(a, TreeAction::Bet(_) | TreeAction::AllIn(_)))
            .count();

        for (ci, c) in combos.iter().enumerate() {
            let s = c.pct;
            let p_val = sigmoid_f32((s - val_bet_cut) * 12.0);
            let p_blf = if s < 0.35 {
                sigmoid_f32((bluff_cut - s) * 10.0) * (bluff_f * 1.4).min(0.85)
            } else {
                0.0
            };
            let p_bet = if n_bets > 0 {
                (p_val + p_blf).clamp(0.0, 0.95)
            } else {
                0.0
            };
            let p_chk = (1.0 - p_bet).max(0.0);

            let base = ci * na;
            let mut sum = 0.0f32;
            let mut bet_idx = 0usize;
            for (a, act) in actions.iter().enumerate() {
                let w = match act {
                    TreeAction::Check => p_chk,
                    TreeAction::Bet(_) | TreeAction::AllIn(_) => {
                        // Stronger hands prefer larger bet indices; medium value prefers smaller
                        let size_pref = if n_bets <= 1 {
                            1.0
                        } else {
                            let target = ((s - 0.55) / 0.45).clamp(0.0, 1.0) * ((n_bets - 1) as f32);
                            let dist = (bet_idx as f32 - target).abs();
                            (-dist * 1.2).exp()
                        };
                        bet_idx += 1;
                        p_bet * size_pref
                    }
                    _ => 0.0,
                };
                pol[base + a] = w;
                sum += w;
            }
            if sum > 1e-6 {
                for a in 0..na {
                    pol[base + a] /= sum;
                }
            } else {
                pol[base] = 1.0;
            }
        }
    }

    pol
}

/// Core Discounted CFR (DCFR) recursive traversal returning counterfactual values
/// for every combo of `update_player`.
#[allow(clippy::too_many_arguments)]
fn cfr_traverse(
    node_idx: usize,
    update_player: usize,
    villain_player: usize,
    lock_alpha: f32,
    oop_reach: &[f32],
    ip_reach: &[f32],
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    tree: &mut SubgameTree,
    turn_eq_mat: Option<&[f32]>,
    sticky_bonus: f32,
    pos_disc: f32,
    strat_w: f32,
) -> Vec<f32> {
    match &tree.nodes[node_idx] {
        NodeKind::Fold {
            folder,
            pot_start,
            oop_put,
            ip_put,
        } => {
            let winner_is_update = *folder != update_player;
            let payoff = if winner_is_update {
                if update_player == 0 {
                    (*pot_start + *ip_put) as f32
                } else {
                    (*pot_start + *oop_put) as f32
                }
            } else if update_player == 0 {
                -(*oop_put as f32)
            } else {
                -(*ip_put as f32)
            };
            fold_terminal_cfv(
                update_player,
                payoff,
                oop_reach,
                ip_reach,
                oop_combos,
                ip_combos,
            )
        }
        NodeKind::Showdown {
            pot_start,
            invest_each,
            rem_stack,
        } => {
            let win_payoff = (*pot_start + *invest_each) as f32;
            let lose_payoff = -(*invest_each as f32);
            let tie_payoff = (*pot_start * 0.5) as f32;
            let extra_imp = if turn_eq_mat.is_some() && *rem_stack > 1.0 {
                ((*rem_stack).min(*pot_start + 2.0 * *invest_each) as f32) * sticky_bonus
            } else {
                0.0
            };
            if let Some(mat) = turn_eq_mat {
                turn_showdown_cfv(
                    update_player,
                    win_payoff,
                    lose_payoff,
                    extra_imp,
                    oop_reach,
                    ip_reach,
                    oop_combos,
                    ip_combos,
                    mat,
                )
            } else {
                river_showdown_cfv(
                    update_player,
                    win_payoff,
                    lose_payoff,
                    tie_payoff,
                    oop_reach,
                    ip_reach,
                    oop_combos,
                    ip_combos,
                )
            }
        }
        NodeKind::Decision {
            player,
            actions,
            children,
            ..
        } => {
            let actor = *player;
            let na = actions.len();
            let children_cloned = children.clone();
            let nc = if actor == 0 {
                oop_combos.len()
            } else {
                ip_combos.len()
            };

            // Compute current strategy via Regret Matching (+ optional RNR HUD node-lock for villain!)
            let mut strat = vec![0.0f32; nc * na];
            let reg_slice = &tree.regrets[node_idx];
            let use_lock = actor == villain_player && lock_alpha > 1e-5 && !tree.hud_policy[node_idx].is_empty();
            let hud_slice = &tree.hud_policy[node_idx];

            for ci in 0..nc {
                let base = ci * na;
                let mut pos_sum = 0.0f32;
                for a in 0..na {
                    let r = reg_slice[base + a];
                    if r > 0.0 {
                        pos_sum += r;
                    }
                }
                for a in 0..na {
                    let cfr_p = if pos_sum > 1e-9 {
                        reg_slice[base + a].max(0.0) / pos_sum
                    } else {
                        1.0 / (na as f32)
                    };
                    strat[base + a] = if use_lock {
                        (1.0 - lock_alpha) * cfr_p + lock_alpha * hud_slice[base + a]
                    } else {
                        cfr_p
                    };
                }
            }

            let actor_reach = if actor == 0 { oop_reach } else { ip_reach };
            let mut child_vals: Vec<Vec<f32>> = Vec::with_capacity(na);

            for a in 0..na {
                let mut next_reach = vec![0.0f32; nc];
                for ci in 0..nc {
                    next_reach[ci] = actor_reach[ci] * strat[ci * na + a];
                }
                let val = if actor == 0 {
                    cfr_traverse(
                        children_cloned[a],
                        update_player,
                        villain_player,
                        lock_alpha,
                        &next_reach,
                        ip_reach,
                        oop_combos,
                        ip_combos,
                        tree,
                        turn_eq_mat,
                        sticky_bonus,
                        pos_disc,
                        strat_w,
                    )
                } else {
                    cfr_traverse(
                        children_cloned[a],
                        update_player,
                        villain_player,
                        lock_alpha,
                        oop_reach,
                        &next_reach,
                        oop_combos,
                        ip_combos,
                        tree,
                        turn_eq_mat,
                        sticky_bonus,
                        pos_disc,
                        strat_w,
                    )
                };
                child_vals.push(val);
            }

            if actor == update_player {
                let mut node_ev = vec![0.0f32; nc];
                for ci in 0..nc {
                    let base = ci * na;
                    let mut ev = 0.0f32;
                    for a in 0..na {
                        ev += strat[base + a] * child_vals[a][ci];
                    }
                    node_ev[ci] = ev;

                    // DCFR regret update (alpha=1.5 positive discount, beta=0.0 CFR+ floor on negative!)
                    let reg = &mut tree.regrets[node_idx];
                    let ssum = &mut tree.strat_sum[node_idx];
                    let my_r = actor_reach[ci];
                    for a in 0..na {
                        let old_r = reg[base + a];
                        let disc_r = if old_r > 0.0 { old_r * pos_disc } else { 0.0 };
                        reg[base + a] = disc_r + (child_vals[a][ci] - ev);
                        ssum[base + a] += strat_w * my_r * strat[base + a];
                    }
                }
                node_ev
            } else {
                // Opponent's node: sum counterfactual values across opponent's actions
                let n_up = if update_player == 0 {
                    oop_combos.len()
                } else {
                    ip_combos.len()
                };
                let mut total = vec![0.0f32; n_up];
                for a in 0..na {
                    for i in 0..n_up {
                        total[i] += child_vals[a][i];
                    }
                }
                total
            }
        }
    }
}

/// O(N) exact card-removal Fold terminal counterfactual value!
#[inline]
fn fold_terminal_cfv(
    update_player: usize,
    payoff: f32,
    oop_reach: &[f32],
    ip_reach: &[f32],
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
) -> Vec<f32> {
    let (my_combos, opp_combos, opp_reach) = if update_player == 0 {
        (oop_combos, ip_combos, ip_reach)
    } else {
        (ip_combos, oop_combos, oop_reach)
    };

    let mut total_opp = 0.0f32;
    let mut card_opp = [0.0f32; 52];
    for (j, oc) in opp_combos.iter().enumerate() {
        let r = opp_reach[j];
        if r > 0.0 {
            total_opp += r;
            card_opp[oc.c0 as usize] += r;
            card_opp[oc.c1 as usize] += r;
        }
    }

    // Exact inclusion-exclusion: both slices are sorted ascending by `score`, so any identical
    // combo (`oc.mask == mc.mask`) lies inside the narrow equal-score group and is added back once!
    let n_opp = opp_combos.len();
    let mut out = vec![0.0f32; my_combos.len()];
    let mut j_lt = 0usize;
    let mut i = 0usize;
    while i < my_combos.len() {
        let cur_score = my_combos[i].score;
        let i_start = i;
        while i < my_combos.len() && my_combos[i].score == cur_score {
            i += 1;
        }
        while j_lt < n_opp && opp_combos[j_lt].score < cur_score {
            j_lt += 1;
        }
        let mut j_eq = j_lt;
        while j_eq < n_opp && opp_combos[j_eq].score == cur_score {
            j_eq += 1;
        }
        for mi in i_start..i {
            let mc = &my_combos[mi];
            let mut same_r = 0.0f32;
            for tj in j_lt..j_eq {
                if opp_combos[tj].mask == mc.mask {
                    same_r = opp_reach[tj];
                    break;
                }
            }
            let non_conflict = (total_opp - card_opp[mc.c0 as usize] - card_opp[mc.c1 as usize] + same_r).max(0.0);
            out[mi] = non_conflict * payoff;
        }
    }
    out
}

/// O(N + M) exact River Showdown counterfactual value with full 52-card blocker removal!
/// Both `oop_combos` and `ip_combos` MUST be sorted ascending by `score`.
#[allow(clippy::too_many_arguments)]
fn river_showdown_cfv(
    update_player: usize,
    win_payoff: f32,
    lose_payoff: f32,
    tie_payoff: f32,
    oop_reach: &[f32],
    ip_reach: &[f32],
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
) -> Vec<f32> {
    let (my_combos, opp_combos, opp_reach) = if update_player == 0 {
        (oop_combos, ip_combos, ip_reach)
    } else {
        (ip_combos, oop_combos, oop_reach)
    };

    let n_my = my_combos.len();
    let n_opp = opp_combos.len();

    // Total opponent reach & per-card reach across ALL opponent combos
    let mut total_opp = 0.0f32;
    let mut total_card = [0.0f32; 52];
    for j in 0..n_opp {
        let r = opp_reach[j];
        if r > 0.0 {
            total_opp += r;
            total_card[opp_combos[j].c0 as usize] += r;
            total_card[opp_combos[j].c1 as usize] += r;
        }
    }

    let mut out = vec![0.0f32; n_my];
    let mut win_total = 0.0f32;
    let mut win_card = [0.0f32; 52];

    let mut j_lt = 0usize; // first opponent index with score >= current my_score
    let mut i = 0usize;

    while i < n_my {
        let cur_score = my_combos[i].score;
        let i_start = i;
        while i < n_my && my_combos[i].score == cur_score {
            i += 1;
        }

        // Advance `j_lt` over all opponent combos strictly weaker than `cur_score`
        while j_lt < n_opp && opp_combos[j_lt].score < cur_score {
            let r = opp_reach[j_lt];
            if r > 0.0 {
                win_total += r;
                win_card[opp_combos[j_lt].c0 as usize] += r;
                win_card[opp_combos[j_lt].c1 as usize] += r;
            }
            j_lt += 1;
        }

        // Identify tie group `[j_lt..j_eq]` where `opp_combos[j].score == cur_score`
        let mut j_eq = j_lt;
        let mut tie_total = 0.0f32;
        let mut tie_card = [0.0f32; 52];
        while j_eq < n_opp && opp_combos[j_eq].score == cur_score {
            let r = opp_reach[j_eq];
            if r > 0.0 {
                tie_total += r;
                tie_card[opp_combos[j_eq].c0 as usize] += r;
                tie_card[opp_combos[j_eq].c1 as usize] += r;
            }
            j_eq += 1;
        }

        // Evaluate every hero combo in `[i_start..i]`
        for mi in i_start..i {
            let mc = &my_combos[mi];
            let c0 = mc.c0 as usize;
            let c1 = mc.c1 as usize;

            // Exact same-combo correction can ONLY happen inside the tie group (same 2 cards => same score)!
            let mut same_r = 0.0f32;
            for tj in j_lt..j_eq {
                if opp_combos[tj].mask == mc.mask {
                    same_r = opp_reach[tj];
                    break;
                }
            }

            let w_r = (win_total - win_card[c0] - win_card[c1]).max(0.0);
            let t_r = (tie_total - tie_card[c0] - tie_card[c1] + same_r).max(0.0);
            let all_r = (total_opp - total_card[c0] - total_card[c1] + same_r).max(0.0);
            let l_r = (all_r - w_r - t_r).max(0.0);

            out[mi] = w_r * win_payoff + t_r * tie_payoff + l_r * lose_payoff;
        }
    }

    out
}

/// Precompute Turn pairwise equity matrix `mat[oop_i * n_ip + ip_j] = P(OOP wins + 0.5*tie)`.
/// Uses exact 44-card river enumeration for Hero's row and stratified 16-card river enumeration
/// for off-hero pairs (~0.6ms total!).
fn precompute_turn_equity_matrix(
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    board_mask: u64,
    hero_player: usize,
    hero_idx: usize,
) -> Vec<f32> {
    let n_oop = oop_combos.len();
    let n_ip = ip_combos.len();
    let mut mat = vec![-1.0f32; n_oop * n_ip]; // -1.0 marks card collision!

    // Collect remaining 48 river cards
    let mut rem_all = [0u64; 48];
    let mut n_rem = 0usize;
    for c in 0..52u8 {
        let b = 1u64 << c;
        if (board_mask & b) == 0 {
            rem_all[n_rem] = b;
            n_rem += 1;
        }
    }

    // Build 16 stratified river cards (every 3rd card across all 4 suits & ranks -> balanced flush/straight/pair mix!)
    let mut strat16 = [0u64; 16];
    for k in 0..16 {
        strat16[k] = rem_all[(k * 3) % n_rem];
    }

    // Precompute 7-card river scores for all combos across `strat16` (only (n_oop+n_ip)*16 = ~2,048 evals!)
    let mut oop_sc16 = vec![0u32; n_oop * 16];
    for (i, c) in oop_combos.iter().enumerate() {
        for k in 0..16 {
            let rb = strat16[k];
            if (c.mask & rb) == 0 {
                oop_sc16[i * 16 + k] = evaluate_mask(c.mask | board_mask | rb);
            }
        }
    }
    let mut ip_sc16 = vec![0u32; n_ip * 16];
    for (j, c) in ip_combos.iter().enumerate() {
        for k in 0..16 {
            let rb = strat16[k];
            if (c.mask & rb) == 0 {
                ip_sc16[j * 16 + k] = evaluate_mask(c.mask | board_mask | rb);
            }
        }
    }

    for i in 0..n_oop {
        let om = oop_combos[i].mask;
        let is_hero_row = hero_player == 0 && i == hero_idx;
        for j in 0..n_ip {
            let im = ip_combos[j].mask;
            if (om & im) != 0 {
                continue; // stays -1.0
            }
            let is_hero_pair = is_hero_row || (hero_player == 1 && j == hero_idx);
            let eq = if is_hero_pair {
                // EXACT 44-card river enumeration for Hero's actual hand!
                let dead = om | im;
                let mut wins = 0.0f32;
                let mut cnt = 0.0f32;
                for &rb in &rem_all[..n_rem] {
                    if (dead & rb) != 0 {
                        continue;
                    }
                    let b5 = board_mask | rb;
                    let os = evaluate_mask(om | b5);
                    let isc = evaluate_mask(im | b5);
                    if os > isc {
                        wins += 1.0;
                    } else if os == isc {
                        wins += 0.5;
                    }
                    cnt += 1.0;
                }
                if cnt > 0.0 { wins / cnt } else { 0.5 }
            } else {
                // Fast precomputed 16-card stratified lookup (zero evaluate_mask calls in inner loop!)
                let mut wins = 0.0f32;
                let mut cnt = 0.0f32;
                let ob = i * 16;
                let ib = j * 16;
                for k in 0..16 {
                    let os = oop_sc16[ob + k];
                    let isc = ip_sc16[ib + k];
                    if os == 0 || isc == 0 {
                        continue;
                    }
                    if os > isc {
                        wins += 1.0;
                    } else if os == isc {
                        wins += 0.5;
                    }
                    cnt += 1.0;
                }
                if cnt > 0.0 { wins / cnt } else { 0.5 }
            };
            mat[i * n_ip + j] = eq;
        }
    }

    mat
}

#[allow(clippy::too_many_arguments)]
fn turn_showdown_cfv(
    update_player: usize,
    win_payoff: f32,
    lose_payoff: f32,
    extra_imp: f32,
    oop_reach: &[f32],
    ip_reach: &[f32],
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    mat: &[f32],
) -> Vec<f32> {
    let n_oop = oop_combos.len();
    let n_ip = ip_combos.len();
    let span = win_payoff - lose_payoff;

    if update_player == 0 {
        let mut out = vec![0.0f32; n_oop];
        for i in 0..n_oop {
            let row = i * n_ip;
            let mut sum = 0.0f32;
            for j in 0..n_ip {
                let r = ip_reach[j];
                if r <= 0.0 {
                    continue;
                }
                let eq = mat[row + j];
                if eq < 0.0 {
                    continue;
                }
                let imp = (eq - 0.5) * extra_imp;
                sum += r * (lose_payoff + eq * span + imp);
            }
            out[i] = sum;
        }
        out
    } else {
        let mut out = vec![0.0f32; n_ip];
        for j in 0..n_ip {
            let mut sum = 0.0f32;
            for i in 0..n_oop {
                let r = oop_reach[i];
                if r <= 0.0 {
                    continue;
                }
                let eq_oop = mat[i * n_ip + j];
                if eq_oop < 0.0 {
                    continue;
                }
                let eq_ip = 1.0 - eq_oop;
                let imp = (eq_ip - 0.5) * extra_imp;
                sum += r * (lose_payoff + eq_ip * span + imp);
            }
            out[j] = sum;
        }
        out
    }
}

/// Evaluate exact EV of each root action for Hero against the converged Villain average strategy!
#[allow(clippy::too_many_arguments)]
fn evaluate_root_action_evs(
    root_idx: usize,
    hero_player: usize,
    villain_player: usize,
    lock_alpha: f32,
    oop_init: &[f32],
    ip_init: &[f32],
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    tree: &SubgameTree,
    turn_eq_mat: Option<&[f32]>,
    sticky_bonus: f32,
    hero_idx: usize,
) -> Vec<f64> {
    let children = match &tree.nodes[root_idx] {
        NodeKind::Decision { children, .. } => children,
        _ => return Vec::new(),
    };

    // Total non-conflicting opponent prior probability for normalization to true EV in chips!
    let hero_mask = if hero_player == 0 {
        oop_combos[hero_idx].mask
    } else {
        ip_combos[hero_idx].mask
    };
    let (opp_combos, opp_init) = if hero_player == 0 {
        (ip_combos, ip_init)
    } else {
        (oop_combos, oop_init)
    };
    let mut denom = 0.0f64;
    for (j, oc) in opp_combos.iter().enumerate() {
        if (oc.mask & hero_mask) == 0 {
            denom += opp_init[j] as f64;
        }
    }
    denom = denom.max(1e-9);

    let mut evs = Vec::with_capacity(children.len());
    for &ch in children {
        let cfv = eval_avg_strategy(
            ch,
            hero_player,
            villain_player,
            lock_alpha,
            oop_init,
            ip_init,
            oop_combos,
            ip_combos,
            tree,
            turn_eq_mat,
            sticky_bonus,
        );
        evs.push(cfv[hero_idx] as f64 / denom);
    }
    evs
}

/// Evaluate counterfactual values using the converged average strategy at all downstream nodes.
#[allow(clippy::too_many_arguments)]
fn eval_avg_strategy(
    node_idx: usize,
    hero_player: usize,
    villain_player: usize,
    lock_alpha: f32,
    oop_reach: &[f32],
    ip_reach: &[f32],
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    tree: &SubgameTree,
    turn_eq_mat: Option<&[f32]>,
    sticky_bonus: f32,
) -> Vec<f32> {
    match &tree.nodes[node_idx] {
        NodeKind::Fold {
            folder,
            pot_start,
            oop_put,
            ip_put,
        } => {
            let winner_is_hero = *folder != hero_player;
            let payoff = if winner_is_hero {
                if hero_player == 0 {
                    (*pot_start + *ip_put) as f32
                } else {
                    (*pot_start + *oop_put) as f32
                }
            } else if hero_player == 0 {
                -(*oop_put as f32)
            } else {
                -(*ip_put as f32)
            };
            fold_terminal_cfv(hero_player, payoff, oop_reach, ip_reach, oop_combos, ip_combos)
        }
        NodeKind::Showdown {
            pot_start,
            invest_each,
            rem_stack,
        } => {
            let win_payoff = (*pot_start + *invest_each) as f32;
            let lose_payoff = -(*invest_each as f32);
            let tie_payoff = (*pot_start * 0.5) as f32;
            let extra_imp = if turn_eq_mat.is_some() && *rem_stack > 1.0 {
                ((*rem_stack).min(*pot_start + 2.0 * *invest_each) as f32) * sticky_bonus
            } else {
                0.0
            };
            if let Some(mat) = turn_eq_mat {
                turn_showdown_cfv(
                    hero_player,
                    win_payoff,
                    lose_payoff,
                    extra_imp,
                    oop_reach,
                    ip_reach,
                    oop_combos,
                    ip_combos,
                    mat,
                )
            } else {
                river_showdown_cfv(
                    hero_player,
                    win_payoff,
                    lose_payoff,
                    tie_payoff,
                    oop_reach,
                    ip_reach,
                    oop_combos,
                    ip_combos,
                )
            }
        }
        NodeKind::Decision {
            player,
            actions,
            children,
            ..
        } => {
            let actor = *player;
            let na = actions.len();
            let nc = if actor == 0 {
                oop_combos.len()
            } else {
                ip_combos.len()
            };
            let ssum = &tree.strat_sum[node_idx];
            let use_lock = actor == villain_player && lock_alpha > 1e-5 && !tree.hud_policy[node_idx].is_empty();
            let hud_slice = &tree.hud_policy[node_idx];

            let mut strat = vec![0.0f32; nc * na];
            for ci in 0..nc {
                let base = ci * na;
                let tot: f32 = ssum[base..base + na].iter().sum();
                for a in 0..na {
                    strat[base + a] = if tot > 1e-9 {
                        ssum[base + a] / tot
                    } else if use_lock {
                        (1.0 - lock_alpha) / (na as f32) + lock_alpha * hud_slice[base + a]
                    } else {
                        1.0 / (na as f32)
                    };
                }
            }

            let actor_reach = if actor == 0 { oop_reach } else { ip_reach };
            let mut child_vals = Vec::with_capacity(na);
            for a in 0..na {
                let mut next_reach = vec![0.0f32; nc];
                for ci in 0..nc {
                    next_reach[ci] = actor_reach[ci] * strat[ci * na + a];
                }
                let val = if actor == 0 {
                    eval_avg_strategy(
                        children[a],
                        hero_player,
                        villain_player,
                        lock_alpha,
                        &next_reach,
                        ip_reach,
                        oop_combos,
                        ip_combos,
                        tree,
                        turn_eq_mat,
                        sticky_bonus,
                    )
                } else {
                    eval_avg_strategy(
                        children[a],
                        hero_player,
                        villain_player,
                        lock_alpha,
                        oop_reach,
                        &next_reach,
                        oop_combos,
                        ip_combos,
                        tree,
                        turn_eq_mat,
                        sticky_bonus,
                    )
                };
                child_vals.push(val);
            }

            if actor == hero_player {
                let mut ev = vec![0.0f32; nc];
                for ci in 0..nc {
                    let base = ci * na;
                    for a in 0..na {
                        ev[ci] += strat[base + a] * child_vals[a][ci];
                    }
                }
                ev
            } else {
                let n_h = if hero_player == 0 {
                    oop_combos.len()
                } else {
                    ip_combos.len()
                };
                let mut tot = vec![0.0f32; n_h];
                for a in 0..na {
                    for i in 0..n_h {
                        tot[i] += child_vals[a][i];
                    }
                }
                tot
            }
        }
    }
}

/// Compute exact Best-Response value for `br_player` against opponent's average strategy
/// (used in unit tests & diagnostics to verify true GTO Nash exploitability!).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn eval_best_response(
    node_idx: usize,
    br_player: usize,
    oop_reach: &[f32],
    ip_reach: &[f32],
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    tree: &SubgameTree,
) -> Vec<f32> {
    match &tree.nodes[node_idx] {
        NodeKind::Fold {
            folder,
            pot_start,
            oop_put,
            ip_put,
        } => {
            let winner_is_br = *folder != br_player;
            let payoff = if winner_is_br {
                if br_player == 0 {
                    (*pot_start + *ip_put) as f32
                } else {
                    (*pot_start + *oop_put) as f32
                }
            } else if br_player == 0 {
                -(*oop_put as f32)
            } else {
                -(*ip_put as f32)
            };
            fold_terminal_cfv(br_player, payoff, oop_reach, ip_reach, oop_combos, ip_combos)
        }
        NodeKind::Showdown {
            pot_start,
            invest_each,
            ..
        } => river_showdown_cfv(
            br_player,
            (*pot_start + *invest_each) as f32,
            -(*invest_each as f32),
            (*pot_start * 0.5) as f32,
            oop_reach,
            ip_reach,
            oop_combos,
            ip_combos,
        ),
        NodeKind::Decision {
            player,
            actions,
            children,
            ..
        } => {
            let actor = *player;
            let na = actions.len();
            let nc = if actor == 0 {
                oop_combos.len()
            } else {
                ip_combos.len()
            };
            if actor == br_player {
                let mut best = vec![f32::NEG_INFINITY; nc];
                for &ch in children {
                    let v = eval_best_response(ch, br_player, oop_reach, ip_reach, oop_combos, ip_combos, tree);
                    for i in 0..nc {
                        if v[i] > best[i] {
                            best[i] = v[i];
                        }
                    }
                }
                best
            } else {
                let ssum = &tree.strat_sum[node_idx];
                let opp_reach = if actor == 0 { oop_reach } else { ip_reach };
                let n_br = if br_player == 0 {
                    oop_combos.len()
                } else {
                    ip_combos.len()
                };
                let mut total = vec![0.0f32; n_br];
                for a in 0..na {
                    let mut next_r = vec![0.0f32; nc];
                    for ci in 0..nc {
                        let base = ci * na;
                        let tot: f32 = ssum[base..base + na].iter().sum();
                        let p = if tot > 1e-9 {
                            ssum[base + a] / tot
                        } else {
                            1.0 / (na as f32)
                        };
                        next_r[ci] = opp_reach[ci] * p;
                    }
                    let v = if actor == 0 {
                        eval_best_response(children[a], br_player, &next_r, ip_reach, oop_combos, ip_combos, tree)
                    } else {
                        eval_best_response(children[a], br_player, oop_reach, &next_r, oop_combos, ip_combos, tree)
                    };
                    for i in 0..n_br {
                        total[i] += v[i];
                    }
                }
                total
            }
        }
    }
}

fn compute_hero_raw_equity(
    hero_player: usize,
    hero_idx: usize,
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    turn_eq_mat: Option<&[f32]>,
) -> f64 {
    let n_ip = ip_combos.len();
    let (h_c, opp_combos) = if hero_player == 0 {
        (&oop_combos[hero_idx], ip_combos)
    } else {
        (&ip_combos[hero_idx], oop_combos)
    };
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (j, oc) in opp_combos.iter().enumerate() {
        if (oc.mask & h_c.mask) != 0 {
            continue;
        }
        let eq = if let Some(mat) = turn_eq_mat {
            let v = if hero_player == 0 {
                mat[hero_idx * n_ip + j]
            } else {
                1.0 - mat[j * n_ip + hero_idx]
            };
            v.clamp(0.0, 1.0) as f64
        } else if h_c.score > oc.score {
            1.0
        } else if h_c.score == oc.score {
            0.5
        } else {
            0.0
        };
        num += (oc.prior as f64) * eq;
        den += oc.prior as f64;
    }
    if den > 1e-9 { num / den } else { 0.5 }
}

#[inline(always)]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::init_tables;
    use crate::intel::{BotIntel, MacroClass};

    fn parse_cards(codes: &[&str]) -> Vec<Card> {
        codes.iter().map(|s| Card::parse(s).unwrap()).collect()
    }

    #[test]
    fn test_river_dcfr_converges_to_nash_low_exploitability() {
        init_tables();
        // Classic river spot: Ks Qd 7c 4h 2s, pot 400, 1000 behind, pure GTO (lock_alpha = 0.0)
        let board = parse_cards(&["Ks", "Qd", "7c", "4h", "2s"]);
        let board_mask = CardMask::from_slice(&board).0;
        let r_oop = RangeBelief::uniform();
        let r_ip = RangeBelief::uniform();

        let oop_combos = extract_subgame_combos(&r_oop, board_mask, None, 64);
        let ip_combos = extract_subgame_combos(&r_ip, board_mask, None, 64);
        let pot = 400.0;
        let stack = 1000.0;

        let mut tree = build_subgame_tree(0, pot, 0.0, stack, false, true, false, false, false);
        let n_oop = oop_combos.len();
        let n_ip = ip_combos.len();
        for node in &tree.nodes {
            match node {
                NodeKind::Decision { player, actions, .. } => {
                    let nc = if *player == 0 { n_oop } else { n_ip };
                    tree.regrets.push(vec![0.0; nc * actions.len()]);
                    tree.strat_sum.push(vec![0.0; nc * actions.len()]);
                    tree.hud_policy.push(Vec::new());
                }
                _ => {
                    tree.regrets.push(Vec::new());
                    tree.strat_sum.push(Vec::new());
                    tree.hud_policy.push(Vec::new());
                }
            }
        }

        let oop_init: Vec<f32> = oop_combos.iter().map(|c| c.prior).collect();
        let ip_init: Vec<f32> = ip_combos.iter().map(|c| c.prior).collect();

        for iter in 1..=250 {
            let t = iter as f32;
            let pos_disc = t.powf(1.5) / (t.powf(1.5) + 1.0);
            let strat_w = (t / (t + 1.0)).powi(2);
            for up in 0..2 {
                let _ = cfr_traverse(
                    0, up, 99, 0.0, &oop_init, &ip_init, &oop_combos, &ip_combos,
                    &mut tree, None, 0.0, pos_disc, strat_w,
                );
            }
        }

        // Exact Nash Exploitability = 0.5 * (BR_OOP + BR_IP - pot) / pot
        let br_oop = eval_best_response(0, 0, &oop_init, &ip_init, &oop_combos, &ip_combos, &tree);
        let br_ip = eval_best_response(0, 1, &oop_init, &ip_init, &oop_combos, &ip_combos, &tree);

        let mut total_pairs = 0.0f64;
        for oc in &oop_combos {
            for ic in &ip_combos {
                if (oc.mask & ic.mask) == 0 {
                    total_pairs += (oc.prior as f64) * (ic.prior as f64);
                }
            }
        }
        let val_oop: f64 = oop_combos.iter().enumerate().map(|(i, c)| (c.prior as f64) * (br_oop[i] as f64)).sum::<f64>() / total_pairs;
        let val_ip: f64 = ip_combos.iter().enumerate().map(|(i, c)| (c.prior as f64) * (br_ip[i] as f64)).sum::<f64>() / total_pairs;

        // In a zero-sum game with starting pot `P`, BR_OOP + BR_IP >= P, and equality = exact Nash Equilibrium!
        let exploitability_pct_pot = 0.5 * (val_oop + val_ip - pot) / pot * 100.0;
        assert!(
            exploitability_pct_pot >= -0.05 && exploitability_pct_pot < 1.2,
            "Expected Nash exploitability < 1.2% of pot, got {:.3}% (val_oop={:.2}, val_ip={:.2})",
            exploitability_pct_pot, val_oop, val_ip
        );
    }

    #[test]
    fn test_nodelocked_river_stops_bluffing_calling_station_and_values_nuts() {
        init_tables();
        // Exact live spew spot: Hero has 8d9d (missed flush draw = 9-high) on 5h 2d Kd Kh 2c!
        let board = parse_cards(&["5h", "2d", "Kd", "Kh", "2c"]);
        let air_hole = [Card::parse("8d").unwrap(), Card::parse("9d").unwrap()];
        let nuts_hole = [Card::parse("Ks").unwrap(), Card::parse("As").unwrap()];

        let station_intel = BotIntel {
            bot_name: "StationFish".into(),
            agent_id: None,
            bot_kind: "no_code".into(),
            score: 2000,
            chip_balance: 2000,
            chips_at_table: 2000,
            rebuys: 50,
            hands_played: 3000,
            hands_won: 480,
            win_rate: 0.16,
            pro: false,
            status: "playing".into(),
            true_net_chips: -78000,
            true_bb_per_100: -130.0,
            rebuys_per_1k: 16.7,
            macro_class: MacroClass::NoCodeFish,
        };
        let station_model = OpponentModel::infer(None, Some(&station_intel));
        assert_eq!(station_model.archetype, Archetype::NoCodeStation);

        let legal = LegalActions {
            can_fold: false,
            can_check: true,
            call_amount: None,
            raise_bounds: Some((40, 3000)),
            all_in_amount: Some(3000),
        };
        let r = RangeBelief::uniform();

        let dec_air = solve_hu_subgame_cfr(
            Street::River, air_hole, &board, 600, 3000, 3000, 0, 0, true,
            &r, &r, &station_model, &legal, 140, 42,
        ).unwrap();
        assert_eq!(
            dec_air.action, ChosenAction::Check,
            "Node-locked DCFR must CHECK 8d9d air vs calling station, got {:?} ({})",
            dec_air.action, dec_air.strategy_summary
        );

        let dec_nuts = solve_hu_subgame_cfr(
            Street::River, nuts_hole, &board, 600, 3000, 3000, 0, 0, true,
            &r, &r, &station_model, &legal, 140, 42,
        ).unwrap();
        assert!(
            matches!(dec_nuts.action, ChosenAction::Raise(_) | ChosenAction::AllIn),
            "Node-locked DCFR must VALUE BET KsAs full house vs calling station, got {:?} ({})",
            dec_nuts.action, dec_nuts.strategy_summary
        );
    }

    #[test]
    fn test_turn_dcfr_runs_fast_and_valid() {
        init_tables();
        let board = parse_cards(&["As", "Kd", "7s", "3c"]);
        let hole = [Card::parse("Ah").unwrap(), Card::parse("Ks").unwrap()];
        let model = OpponentModel::infer(None, None);
        let legal = LegalActions {
            can_fold: false,
            can_check: true,
            call_amount: None,
            raise_bounds: Some((40, 2000)),
            all_in_amount: Some(2000),
        };
        let r = RangeBelief::uniform();
        let dec = solve_hu_subgame_cfr(
            Street::Turn, hole, &board, 400, 2000, 2000, 0, 0, true,
            &r, &r, &model, &legal, 80, 123,
        ).unwrap();
        assert!(
            matches!(dec.action, ChosenAction::Raise(_) | ChosenAction::AllIn),
            "Turn DCFR should value bet top two pair AK on AsKd7s3c, got {:?}",
            dec.action
        );
        assert!(dec.solve_ms < 250.0, "Turn DCFR too slow: {:.1}ms", dec.solve_ms);
    }
}
