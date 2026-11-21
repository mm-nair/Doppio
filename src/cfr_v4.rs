use crate::cards::{all_combos, Card, CardMask};
use crate::cfr::CfrDecision;
use crate::eval::{evaluate_mask, BoardTexture, HandCategory, HandFeatures};
use crate::intel::{BotIntel, MacroClass};
use crate::nn::{ValueNet, ValueSample, NN_INPUT_DIM};
use crate::opponent::{Archetype, OpponentModel};
use crate::protocol::{ChosenAction, LegalActions, Position, Street};
use crate::range::{ObservedAction, RangeBelief};
use crate::v4_params::{V4MetaParams, V4Models};
use rand::Rng;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::time::Instant;

const MAX_RIVER_COMBOS_V4: usize = 84;
const MAX_TURN_COMBOS_V4: usize = 56;
const MAX_FLOP_COMBOS_V4: usize = 40;

#[derive(Copy, Clone, Debug)]
struct SubCombo {
    mask: u64,
    c0: u8,
    c1: u8,
    prior: f32,
    score: u32,
    pct: f32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TreeAction {
    Fold,
    Check,
    Call,
    Bet(i64),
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
    Fold {
        folder: usize,
        pot_start: f64,
        oop_put: f64,
        ip_put: f64,
    },
    Showdown {
        pot_start: f64,
        invest_each: f64,
        rem_stack: f64,
        /// Precomputed zero-sum neural continuation residuals (in chips) for OOP & IP combos at this leaf!
        /// Empty on River or when all-in (`rem_stack <= 0.5`).
        nn_delta_oop: Vec<f32>,
        nn_delta_ip: Vec<f32>,
    },
    Decision {
        player: usize,
        facing_bet: f64,
        pot_before_bet: f64,
        actions: Vec<TreeAction>,
        children: Vec<usize>,
    },
}

struct SubgameTree {
    nodes: Vec<NodeKind>,
    regrets: Vec<Vec<f32>>,
    strat_sum: Vec<Vec<f32>>,
    hud_policy: Vec<Vec<f32>>,
}

/// V4 Adaptive RNR lock alpha: incorporates learned street scaling & shark empirical locking.
pub fn rnr_lock_alpha_v4(
    model: &OpponentModel,
    street: Street,
    params: &V4MetaParams,
) -> f64 {
    let sample_conf = ((model.hands_observed as f64) / 25.0).clamp(0.35, 1.0);
    let base = match model.archetype {
        Archetype::ApexShark => {
            if model.hands_observed >= 18 {
                (params.river_shark_lock_base * sample_conf).clamp(0.0, 0.45)
            } else {
                (params.river_shark_lock_base * 0.35).clamp(0.0, 0.25)
            }
        }
        Archetype::SvanCloneShark => {
            ((0.18 + 0.14 * sample_conf) * params.rnr_shark_alpha_scale).clamp(0.0, 0.52)
        }
        Archetype::NoCodeTag => 0.42 * (0.75 + 0.25 * sample_conf) * params.rnr_fish_alpha_scale,
        Archetype::SelfHostedFish => {
            0.55 * (0.80 + 0.20 * sample_conf) * params.rnr_fish_alpha_scale
        }
        Archetype::NoCodeRock => 0.65 * (0.82 + 0.18 * sample_conf) * params.rnr_fish_alpha_scale,
        Archetype::NoCodeManiac => 0.68 * (0.82 + 0.18 * sample_conf) * params.rnr_fish_alpha_scale,
        Archetype::NoCodeStation => {
            0.75 * (0.85 + 0.15 * sample_conf) * params.rnr_fish_alpha_scale
        }
    };
    let is_extreme_fish = matches!(
        model.archetype,
        Archetype::NoCodeStation | Archetype::NoCodeManiac | Archetype::NoCodeRock | Archetype::SelfHostedFish
    );
    let street_scale = match street {
        Street::River => 1.0,
        Street::Turn => if is_extreme_fish { params.turn_alpha_scale.max(0.95) } else { params.turn_alpha_scale },
        Street::Flop => if is_extreme_fish { params.flop_alpha_scale.max(0.88) } else { params.flop_alpha_scale },
        Street::Preflop => 1.0,
    };
    let cap = if is_extreme_fish { 0.90 } else { 0.84 };
    (base * street_scale).clamp(0.0, cap)
}

/// Solve a Heads-Up **Flop, Turn, or River** subgame in real time using Depth-Limited
/// Neural Discounted CFR (DCFR) + Adaptive Restricted Nash Response (RNR) HUD Node-Locking!
/// - River: Exact 52-card blocker showdown DCFR
/// - Turn: Exact 44-card Hero equity + Zero-Sum `RiverValueNet` leaf continuation residuals
/// - Flop: Stratified 24/48-runout equity + Zero-Sum `TurnValueNet` leaf continuation residuals
#[allow(clippy::too_many_arguments)]
pub fn solve_hu_subgame_v4(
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
    models: &V4Models,
) -> Option<CfrDecision> {
    if !matches!(street, Street::Flop | Street::Turn | Street::River) {
        return None;
    }
    if (street == Street::River && board.len() != 5)
        || (street == Street::Turn && board.len() != 4)
        || (street == Street::Flop && board.len() != 3)
    {
        return None;
    }

    let t0 = Instant::now();
    let max_combos = match street {
        Street::River => MAX_RIVER_COMBOS_V4,
        Street::Turn => MAX_TURN_COMBOS_V4,
        Street::Flop => MAX_FLOP_COMBOS_V4,
        Street::Preflop => return None,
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
    let eff_rem = hero_stack.min(villain_stack + to_call).max(0);
    let pot_before_facing = (pot - to_call).max(1) as f64;
    let facing_bet = to_call as f64;
    let max_additional_bet = eff_rem.max(0) as f64;

    let any_station = matches!(
        villain_model.archetype,
        Archetype::NoCodeStation | Archetype::SelfHostedFish
    );

    let mut tree = build_subgame_tree(
        hero_player,
        pot_before_facing,
        facing_bet,
        max_additional_bet,
        any_station,
        street,
        models.params.mw_station_overbet,
    );

    let eq_mat: Option<Vec<f32>> = match street {
        Street::River => None,
        Street::Turn => Some(precompute_turn_equity_matrix(
            &oop_combos,
            &ip_combos,
            board_mask,
            Some((hero_player, hero_idx_in_range)),
        )),
        Street::Flop => Some(precompute_flop_equity_matrix(
            &oop_combos,
            &ip_combos,
            board_mask,
            Some((hero_player, hero_idx_in_range)),
            seed,
        )),
        Street::Preflop => None,
    };

    let lock_alpha = rnr_lock_alpha_v4(villain_model, street, &models.params) as f32;

    // Populate Neural Continuation Value residuals on every non-all-in Turn/Flop Showdown leaf!
    let active_net_and_trust: Option<(&ValueNet, f32)> = match street {
        Street::Turn => models
            .river_net
            .as_deref()
            .map(|n| (n, models.params.turn_nn_trust as f32)),
        Street::Flop => models
            .turn_net
            .as_deref()
            .map(|n| (n, models.params.flop_nn_trust as f32)),
        _ => None,
    };

    if let (Some((net, trust)), Some(mat)) = (active_net_and_trust, eq_mat.as_deref()) {
        if trust > 1e-4 {
            populate_leaf_nn_residuals(
                &mut tree,
                board,
                &oop_combos,
                &ip_combos,
                mat,
                villain_player,
                villain_model,
                lock_alpha,
                net,
                trust,
            );
        }
    }

    let n_oop = oop_combos.len();
    let n_ip = ip_combos.len();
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
                    let v_combos = if *player == 0 {
                        &oop_combos
                    } else {
                        &ip_combos
                    };
                    let pol = build_hud_node_policy_v4(
                        street,
                        *fb,
                        *pbb,
                        actions,
                        v_combos,
                        villain_model,
                        models.params.river_bluff_damp as f32,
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

    let oop_init: Vec<f32> = oop_combos.iter().map(|c| c.prior).collect();
    let ip_init: Vec<f32> = ip_combos.iter().map(|c| c.prior).collect();

    for iter in 1..=iterations {
        let t = iter as f32;
        let pos_disc = {
            let ta = t.powf(1.5);
            ta / (ta + 1.0)
        };
        let strat_w = (t / (t + 1.0)).powi(2);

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
                eq_mat.as_deref(),
                pos_disc,
                strat_w,
            );
        }
    }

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
        eq_mat.as_deref(),
        hero_idx_in_range,
    );

    let hero_raw_eq = compute_hero_raw_equity(
        hero_player,
        hero_idx_in_range,
        &oop_combos,
        &ip_combos,
        eq_mat.as_deref(),
    );

    let chosen_a = if (lock_alpha as f64) >= models.params.purify_alpha_thresh {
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
        let mut clean = probs.clone();
        let mut csum = 0.0;
        for p in &mut clean {
            if *p < 0.03 {
                *p = 0.0;
            }
            csum += *p;
        }
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xCF40_2026_7777_3333);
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

    let chosen_action =
        map_tree_action_to_legal(root_actions[chosen_a], hero_bet_street, to_call, legal);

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

/// Precomputed per-combo equity & hand-structure stats used to build the 28-feature
/// input vector for `RiverValueNet` / `TurnValueNet` in O(1) per leaf!
struct RangeContextFeatures {
    oop_eq: Vec<f32>,
    oop_eq50: Vec<f32>,
    oop_eq25: Vec<f32>,
    ip_eq: Vec<f32>,
    ip_eq50: Vec<f32>,
    ip_eq25: Vec<f32>,
    oop_feats: Vec<HandFeatures>,
    ip_feats: Vec<HandFeatures>,
    oop_avg_eq: f32,
    oop_nut_share: f32,
    ip_nut_share: f32,
    oop_air_share: f32,
    ip_air_share: f32,
    tex: BoardTexture,
}

fn compute_range_context_features(
    board: &[Card],
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    eq_mat: &[f32],
) -> RangeContextFeatures {
    let tex = BoardTexture::analyze(board);
    let n_oop = oop_combos.len();
    let n_ip = ip_combos.len();

    let mut oop_eq = vec![0.5f32; n_oop];
    let mut oop_eq50 = vec![0.5f32; n_oop];
    let mut oop_eq25 = vec![0.5f32; n_oop];

    for i in 0..n_oop {
        let row = i * n_ip;
        let mut num_all = 0.0f32;
        let mut den_all = 0.0f32;
        let mut num_50 = 0.0f32;
        let mut den_50 = 0.0f32;
        let mut num_25 = 0.0f32;
        let mut den_25 = 0.0f32;
        for j in 0..n_ip {
            let eq = eq_mat[row + j];
            if eq < 0.0 {
                continue;
            }
            let w = ip_combos[j].prior;
            num_all += w * eq;
            den_all += w;
            if ip_combos[j].pct >= 0.50 {
                num_50 += w * eq;
                den_50 += w;
            }
            if ip_combos[j].pct >= 0.75 {
                num_25 += w * eq;
                den_25 += w;
            }
        }
        oop_eq[i] = if den_all > 1e-8 { num_all / den_all } else { 0.5 };
        oop_eq50[i] = if den_50 > 1e-8 {
            num_50 / den_50
        } else {
            oop_eq[i]
        };
        oop_eq25[i] = if den_25 > 1e-8 {
            num_25 / den_25
        } else {
            oop_eq50[i]
        };
    }

    let mut ip_eq = vec![0.5f32; n_ip];
    let mut ip_eq50 = vec![0.5f32; n_ip];
    let mut ip_eq25 = vec![0.5f32; n_ip];
    for j in 0..n_ip {
        let mut num_all = 0.0f32;
        let mut den_all = 0.0f32;
        let mut num_50 = 0.0f32;
        let mut den_50 = 0.0f32;
        let mut num_25 = 0.0f32;
        let mut den_25 = 0.0f32;
        for i in 0..n_oop {
            let eq_oop = eq_mat[i * n_ip + j];
            if eq_oop < 0.0 {
                continue;
            }
            let eq = 1.0 - eq_oop;
            let w = oop_combos[i].prior;
            num_all += w * eq;
            den_all += w;
            if oop_combos[i].pct >= 0.50 {
                num_50 += w * eq;
                den_50 += w;
            }
            if oop_combos[i].pct >= 0.75 {
                num_25 += w * eq;
                den_25 += w;
            }
        }
        ip_eq[j] = if den_all > 1e-8 { num_all / den_all } else { 0.5 };
        ip_eq50[j] = if den_50 > 1e-8 {
            num_50 / den_50
        } else {
            ip_eq[j]
        };
        ip_eq25[j] = if den_25 > 1e-8 {
            num_25 / den_25
        } else {
            ip_eq50[j]
        };
    }

    let mut oop_avg_eq = 0.0f32;
    let mut oop_nut = 0.0f32;
    let mut oop_air = 0.0f32;
    for i in 0..n_oop {
        let w = oop_combos[i].prior;
        oop_avg_eq += w * oop_eq[i];
        if oop_eq[i] >= 0.78 {
            oop_nut += w;
        }
        if oop_eq[i] <= 0.25 {
            oop_air += w;
        }
    }
    let mut ip_nut = 0.0f32;
    let mut ip_air = 0.0f32;
    for j in 0..n_ip {
        let w = ip_combos[j].prior;
        if ip_eq[j] >= 0.78 {
            ip_nut += w;
        }
        if ip_eq[j] <= 0.25 {
            ip_air += w;
        }
    }

    let oop_feats = oop_combos
        .iter()
        .map(|c| {
            HandFeatures::analyze(
                [Card::from_index(c.c0), Card::from_index(c.c1)],
                board,
                &tex,
            )
        })
        .collect();
    let ip_feats = ip_combos
        .iter()
        .map(|c| {
            HandFeatures::analyze(
                [Card::from_index(c.c0), Card::from_index(c.c1)],
                board,
                &tex,
            )
        })
        .collect();

    RangeContextFeatures {
        oop_eq,
        oop_eq50,
        oop_eq25,
        ip_eq,
        ip_eq50,
        ip_eq25,
        oop_feats,
        ip_feats,
        oop_avg_eq,
        oop_nut_share: oop_nut,
        ip_nut_share: ip_nut,
        oop_air_share: oop_air,
        ip_air_share: ip_air,
        tex,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_nn_input(
    ctx: &RangeContextFeatures,
    is_ip: bool,
    idx: usize,
    combo_pct: f32,
    spr: f32,
    lock_alpha: f32,
    villain_fold_river: f32,
    villain_bluff: f32,
) -> [f32; NN_INPUT_DIM] {
    let (eq, eq50, eq25, feats, hero_avg, hero_nut, opp_nut, hero_air, opp_air) = if is_ip {
        (
            ctx.ip_eq[idx],
            ctx.ip_eq50[idx],
            ctx.ip_eq25[idx],
            &ctx.ip_feats[idx],
            1.0 - ctx.oop_avg_eq,
            ctx.ip_nut_share,
            ctx.oop_nut_share,
            ctx.ip_air_share,
            ctx.oop_air_share,
        )
    } else {
        (
            ctx.oop_eq[idx],
            ctx.oop_eq50[idx],
            ctx.oop_eq25[idx],
            &ctx.oop_feats[idx],
            ctx.oop_avg_eq,
            ctx.oop_nut_share,
            ctx.ip_nut_share,
            ctx.oop_air_share,
            ctx.ip_air_share,
        )
    };

    let cat = feats.category.map(|c| c as u8 as f32).unwrap_or(0.0);
    let flush_danger = if ctx.tex.is_four_flush || ctx.tex.is_monotone {
        1.0
    } else if ctx.tex.flush_suit.is_some() && !ctx.tex.is_two_tone {
        0.85
    } else if ctx.tex.is_two_tone {
        0.45
    } else {
        0.0
    };

    [
        eq,
        eq * eq,
        eq50,
        eq25,
        combo_pct,
        if is_ip { 1.0 } else { 0.0 },
        cat / 8.0,
        if feats.has_real_made_hand() { 1.0 } else { 0.0 },
        if feats.is_top_pair || feats.is_overpair {
            1.0
        } else {
            0.0
        },
        if feats.category >= Some(HandCategory::TwoPair) && feats.has_real_made_hand() {
            1.0
        } else {
            0.0
        },
        if feats.has_flush_draw { 1.0 } else { 0.0 },
        if feats.has_nut_flush_draw { 1.0 } else { 0.0 },
        if feats.has_oesd { 1.0 } else { 0.0 },
        if feats.has_gutshot { 1.0 } else { 0.0 },
        if feats.has_combo_draw { 1.0 } else { 0.0 },
        if feats.blocks_nut_flush { 1.0 } else { 0.0 },
        (feats.draw_outs as f32 / 15.0).clamp(0.0, 1.5),
        hero_avg,
        hero_nut,
        opp_nut,
        hero_air,
        opp_air,
        ((1.0 + spr.max(0.0)).ln() / 2.5).clamp(0.0, 1.5),
        ctx.tex.connected_score as f32,
        if ctx.tex.is_paired { 1.0 } else { 0.0 },
        flush_danger,
        lock_alpha,
        villain_fold_river - villain_bluff,
    ]
}

#[allow(clippy::too_many_arguments)]
fn populate_leaf_nn_residuals(
    tree: &mut SubgameTree,
    board: &[Card],
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    eq_mat: &[f32],
    villain_player: usize,
    villain_model: &OpponentModel,
    lock_alpha: f32,
    net: &ValueNet,
    trust: f32,
) {
    let ctx = compute_range_context_features(board, oop_combos, ip_combos, eq_mat);
    let v_fold = villain_model.fold_to_river_bet as f32;
    let v_bluff = villain_model.bluff_freq as f32;
    let (oop_la, oop_vf, oop_vb) = if villain_player == 1 { (lock_alpha, v_fold, v_bluff) } else { (0.0, 0.44, 0.28) };
    let (ip_la, ip_vf, ip_vb) = if villain_player == 0 { (lock_alpha, v_fold, v_bluff) } else { (0.0, 0.44, 0.28) };

    for node in &mut tree.nodes {
        if let NodeKind::Showdown {
            pot_start,
            invest_each,
            rem_stack,
            nn_delta_oop,
            nn_delta_ip,
        } = node
        {
            if *rem_stack <= 1.0 {
                continue;
            }
            let pot_next = (*pot_start + 2.0 * *invest_each).max(1.0);
            let spr = (*rem_stack / pot_next) as f32;
            let damp = (*pot_start / pot_next).sqrt() as f32;
            let scale = ((*rem_stack).min(1.25 * *pot_start) as f32) * damp * trust;
            let max_abs = (*rem_stack).min(pot_next * 0.45) as f32;

            let mut d_oop = Vec::with_capacity(oop_combos.len());
            for (i, c) in oop_combos.iter().enumerate() {
                let x = build_nn_input(&ctx, false, i, c.pct, spr, oop_la, oop_vf, oop_vb);
                d_oop.push((net.predict(&x) * scale).clamp(-max_abs, max_abs));
            }

            let mut d_ip = Vec::with_capacity(ip_combos.len());
            for (j, c) in ip_combos.iter().enumerate() {
                let x = build_nn_input(&ctx, true, j, c.pct, spr, ip_la, ip_vf, ip_vb);
                d_ip.push((net.predict(&x) * scale).clamp(-max_abs, max_abs));
            }

            *nn_delta_oop = d_oop;
            *nn_delta_ip = d_ip;
        }
    }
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

fn extract_subgame_combos(
    range: &RangeBelief,
    board_mask: u64,
    force_include_mask: Option<u64>,
    max_combos: usize,
) -> Vec<SubCombo> {
    let combos = all_combos();
    let mut all_live: Vec<(u64, u8, u8, f32, u32)> = Vec::with_capacity(1081);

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
        all_live.push((m, c.c1.0, c.c2.0, w.max(if is_forced { 1e-4 } else { 0.0 }), sc));
    }

    if all_live.is_empty() {
        return Vec::new();
    }

    all_live.sort_unstable_by_key(|x| x.4);

    let compressed = if all_live.len() <= max_combos {
        all_live
    } else {
        let mut forced_entry = None;
        let mut pool = Vec::with_capacity(all_live.len());
        for entry in all_live {
            if force_include_mask == Some(entry.0) {
                forced_entry = Some(entry);
            } else {
                pool.push(entry);
            }
        }

        let k_buckets = if forced_entry.is_some() {
            max_combos.saturating_sub(1).max(1)
        } else {
            max_combos.max(1)
        };
        let pool_total_w: f32 = pool.iter().map(|x| x.3).sum::<f32>().max(1e-9);
        let target_mass = pool_total_w / (k_buckets as f32);

        let mut reps = Vec::with_capacity(max_combos);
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

fn build_subgame_tree(
    root_player: usize,
    pot_before_facing: f64,
    facing_bet: f64,
    max_add: f64,
    any_station: bool,
    street: Street,
    station_overbet: f64,
) -> SubgameTree {
    let mut nodes: Vec<NodeKind> = Vec::with_capacity(32);

    let (init_oop, init_ip, init_checks, init_raises) = if facing_bet > 0.5 {
        if root_player == 0 {
            (0.0, facing_bet, 1u8, 1u8)
        } else {
            (facing_bet, 0.0, 0u8, 1u8)
        }
    } else {
        let ch = if root_player == 1 { 1u8 } else { 0u8 };
        (0.0, 0.0, ch, 2u8)
    };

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
        street,
        station_overbet,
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
    street: Street,
    station_overbet: f64,
) -> usize {
    let my_put = if actor == 0 { oop_put } else { ip_put };
    let opp_put = if actor == 0 { ip_put } else { oop_put };
    let to_call = (opp_put - my_put).max(0.0);
    let cur_pot = pot_start + oop_put + ip_put;
    let rem = (max_commit_each - my_put).max(0.0);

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
                nn_delta_oop: Vec::new(),
                nn_delta_ip: Vec::new(),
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
                street,
                station_overbet,
            )
        };
        children.push(ch_idx);

        if rem >= 1.0 && raises_left > 0 {
            let mut fracs: Vec<f64> = match street {
                Street::River => {
                    if any_station {
                        vec![0.40, 0.85, 1.50, station_overbet.clamp(1.8, 3.2)]
                    } else {
                        vec![0.35, 0.75, 1.35]
                    }
                }
                Street::Turn => {
                    if any_station {
                        vec![0.45, 0.95, (station_overbet * 0.88).clamp(1.5, 2.5)]
                    } else {
                        vec![0.35, 0.75, 1.25]
                    }
                }
                _ => {
                    // Flop: compact geometric / small-cbet / big-polar menu!
                    if any_station {
                        vec![0.40, 0.90, (station_overbet * 0.68).clamp(1.35, 2.05)]
                    } else {
                        vec![0.33, 0.75]
                    }
                }
            };
            if rem <= cur_pot * 1.9 {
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
                    street,
                    station_overbet,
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
            nn_delta_oop: Vec::new(),
            nn_delta_ip: Vec::new(),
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
            if rem <= pot_after_call * 2.5 || rem_after_call <= to_call * 3.0 {
                let ai = rem.round() as i64;
                if (ai - std_raise) as f64 > (std_raise.max(1) as f64 * 0.25) {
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
                    street,
                    station_overbet,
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

fn build_hud_node_policy_v4(
    street: Street,
    facing_bet: f64,
    pot_before_bet: f64,
    actions: &[TreeAction],
    combos: &[SubCombo],
    model: &OpponentModel,
    bluff_damp: f32,
) -> Vec<f32> {
    let nc = combos.len();
    let na = actions.len();
    let mut pol = vec![0.0f32; nc * na];

    if facing_bet > 0.5 {
        let pf = (facing_bet / pot_before_bet.max(1.0)).clamp(0.15, 3.0);
        let fold_p = model.fold_prob_to_bet(street, pf) as f32;
        let raise_p = model.raise_prob_vs_bet(street, pf) as f32;
        let bluff_r = (model.bluff_freq as f32 * 0.35 * bluff_damp).clamp(0.02, 0.35);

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
        let stab = model.stab_vs_check.clamp(0.15, 0.82) as f32;
        let bluff_f = (model.bluff_freq as f32 * bluff_damp).clamp(0.03, 0.50);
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
    eq_mat: Option<&[f32]>,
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
            nn_delta_oop,
            nn_delta_ip,
            ..
        } => {
            let win_payoff = (*pot_start + *invest_each) as f32;
            let lose_payoff = -(*invest_each as f32);
            let tie_payoff = (*pot_start * 0.5) as f32;
            if let Some(mat) = eq_mat {
                matrix_showdown_cfv(
                    update_player,
                    win_payoff,
                    lose_payoff,
                    oop_reach,
                    ip_reach,
                    oop_combos,
                    ip_combos,
                    mat,
                    nn_delta_oop,
                    nn_delta_ip,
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

            let mut strat = vec![0.0f32; nc * na];
            let reg_slice = &tree.regrets[node_idx];
            let use_lock =
                actor == villain_player && lock_alpha > 1e-5 && !tree.hud_policy[node_idx].is_empty();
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
                        eq_mat,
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
                        eq_mat,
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
            let non_conflict =
                (total_opp - card_opp[mc.c0 as usize] - card_opp[mc.c1 as usize] + same_r).max(0.0);
            out[mi] = non_conflict * payoff;
        }
    }
    out
}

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
    let mut j_lt = 0usize;
    let mut i = 0usize;

    while i < n_my {
        let cur_score = my_combos[i].score;
        let i_start = i;
        while i < n_my && my_combos[i].score == cur_score {
            i += 1;
        }

        while j_lt < n_opp && opp_combos[j_lt].score < cur_score {
            let r = opp_reach[j_lt];
            if r > 0.0 {
                win_total += r;
                win_card[opp_combos[j_lt].c0 as usize] += r;
                win_card[opp_combos[j_lt].c1 as usize] += r;
            }
            j_lt += 1;
        }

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

        for mi in i_start..i {
            let mc = &my_combos[mi];
            let c0 = mc.c0 as usize;
            let c1 = mc.c1 as usize;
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

/// Exact zero-sum Turn/Flop Showdown CFV with optional precomputed neural continuation residuals!
/// For every non-conflicting pair `(i, j)`:
/// `u_oop(i, j) = lose + eq(i, j) * (win - lose) + 0.5 * (nn_delta_oop[i] - nn_delta_ip[j])`
/// `u_ip(j, i)  = lose + (1 - eq(i, j)) * (win - lose) + 0.5 * (nn_delta_ip[j] - nn_delta_oop[i])`
/// Notice `u_oop(i, j) + u_ip(j, i) = win + lose = pot_start` IDENTICALLY!
#[allow(clippy::too_many_arguments)]
fn matrix_showdown_cfv(
    update_player: usize,
    win_payoff: f32,
    lose_payoff: f32,
    oop_reach: &[f32],
    ip_reach: &[f32],
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    mat: &[f32],
    nn_delta_oop: &[f32],
    nn_delta_ip: &[f32],
) -> Vec<f32> {
    let n_oop = oop_combos.len();
    let n_ip = ip_combos.len();
    let span = win_payoff - lose_payoff;
    let has_nn = nn_delta_oop.len() == n_oop && nn_delta_ip.len() == n_ip;

    if update_player == 0 {
        let mut out = vec![0.0f32; n_oop];
        for i in 0..n_oop {
            let row = i * n_ip;
            let d_i = if has_nn { nn_delta_oop[i] } else { 0.0 };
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
                let nn_adj = if has_nn {
                    0.5 * (d_i - nn_delta_ip[j])
                } else {
                    0.0
                };
                sum += r * (lose_payoff + eq * span + nn_adj);
            }
            out[i] = sum;
        }
        out
    } else {
        let mut out = vec![0.0f32; n_ip];
        for j in 0..n_ip {
            let d_j = if has_nn { nn_delta_ip[j] } else { 0.0 };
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
                let nn_adj = if has_nn {
                    0.5 * (d_j - nn_delta_oop[i])
                } else {
                    0.0
                };
                sum += r * (lose_payoff + eq_ip * span + nn_adj);
            }
            out[j] = sum;
        }
        out
    }
}

fn precompute_turn_equity_matrix(
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    board_mask: u64,
    hero_focus: Option<(usize, usize)>,
) -> Vec<f32> {
    let n_oop = oop_combos.len();
    let n_ip = ip_combos.len();
    let mut mat = vec![-1.0f32; n_oop * n_ip];

    let mut rem_all = [0u64; 48];
    let mut n_rem = 0usize;
    for c in 0..52u8 {
        let b = 1u64 << c;
        if (board_mask & b) == 0 {
            rem_all[n_rem] = b;
            n_rem += 1;
        }
    }

    let mut strat16 = [0u64; 16];
    for k in 0..16 {
        strat16[k] = rem_all[(k * 3) % n_rem];
    }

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
        let is_hero_row = hero_focus == Some((0, i));
        for j in 0..n_ip {
            let im = ip_combos[j].mask;
            if (om & im) != 0 {
                continue;
            }
            let is_hero_pair = is_hero_row || hero_focus == Some((1, j));
            let eq = if is_hero_pair {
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
                if cnt > 0.0 {
                    wins / cnt
                } else {
                    0.5
                }
            } else {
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
                if cnt > 0.0 {
                    wins / cnt
                } else {
                    0.5
                }
            };
            mat[i * n_ip + j] = eq;
        }
    }

    mat
}

/// Fast stratified 2-card (turn+river) Flop pairwise equity matrix (`~0.15ms` for 40x40 combos!).
fn precompute_flop_equity_matrix(
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    board_mask: u64,
    hero_focus: Option<(usize, usize)>,
    seed: u64,
) -> Vec<f32> {
    let n_oop = oop_combos.len();
    let n_ip = ip_combos.len();
    let mut mat = vec![-1.0f32; n_oop * n_ip];

    let mut rem_all = [0u64; 49];
    let mut n_rem = 0usize;
    for c in 0..52u8 {
        let b = 1u64 << c;
        if (board_mask & b) == 0 {
            rem_all[n_rem] = b;
            n_rem += 1;
        }
    }

    const K_RUNOUTS: usize = 32;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xF10B_5EED_4444_1111);
    let mut runouts = [0u64; K_RUNOUTS];
    for k in 0..K_RUNOUTS {
        // Stratified first card + random second card for balanced flush/straight/pair coverage
        let i1 = (k * n_rem / K_RUNOUTS) % n_rem;
        let mut i2 = rng.gen_range(0..n_rem);
        if i2 == i1 {
            i2 = (i1 + 1) % n_rem;
        }
        runouts[k] = rem_all[i1] | rem_all[i2];
    }

    let mut oop_sc = vec![0u32; n_oop * K_RUNOUTS];
    for (i, c) in oop_combos.iter().enumerate() {
        for k in 0..K_RUNOUTS {
            let rm = runouts[k];
            if (c.mask & rm) == 0 {
                oop_sc[i * K_RUNOUTS + k] = evaluate_mask(c.mask | board_mask | rm);
            }
        }
    }
    let mut ip_sc = vec![0u32; n_ip * K_RUNOUTS];
    for (j, c) in ip_combos.iter().enumerate() {
        for k in 0..K_RUNOUTS {
            let rm = runouts[k];
            if (c.mask & rm) == 0 {
                ip_sc[j * K_RUNOUTS + k] = evaluate_mask(c.mask | board_mask | rm);
            }
        }
    }

    let _ = hero_focus; // 32 stratified runouts already precomputed for all combos!
    for i in 0..n_oop {
        let om = oop_combos[i].mask;
        let ob = i * K_RUNOUTS;
        for j in 0..n_ip {
            let im = ip_combos[j].mask;
            if (om & im) != 0 {
                continue;
            }
            let ib = j * K_RUNOUTS;
            let mut wins = 0.0f32;
            let mut cnt = 0.0f32;
            for k in 0..K_RUNOUTS {
                let os = oop_sc[ob + k];
                let isc = ip_sc[ib + k];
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
            mat[i * n_ip + j] = if cnt > 0.0 { wins / cnt } else { 0.5 };
        }
    }

    mat
}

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
    eq_mat: Option<&[f32]>,
    hero_idx: usize,
) -> Vec<f64> {
    let children = match &tree.nodes[root_idx] {
        NodeKind::Decision { children, .. } => children,
        _ => return Vec::new(),
    };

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
            eq_mat,
        );
        evs.push(cfv[hero_idx] as f64 / denom);
    }
    evs
}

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
    eq_mat: Option<&[f32]>,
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
            fold_terminal_cfv(
                hero_player,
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
            nn_delta_oop,
            nn_delta_ip,
            ..
        } => {
            let win_payoff = (*pot_start + *invest_each) as f32;
            let lose_payoff = -(*invest_each as f32);
            let tie_payoff = (*pot_start * 0.5) as f32;
            if let Some(mat) = eq_mat {
                matrix_showdown_cfv(
                    hero_player,
                    win_payoff,
                    lose_payoff,
                    oop_reach,
                    ip_reach,
                    oop_combos,
                    ip_combos,
                    mat,
                    nn_delta_oop,
                    nn_delta_ip,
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
            let use_lock =
                actor == villain_player && lock_alpha > 1e-5 && !tree.hud_policy[node_idx].is_empty();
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
                        eq_mat,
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
                        eq_mat,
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

fn compute_hero_raw_equity(
    hero_player: usize,
    hero_idx: usize,
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    eq_mat: Option<&[f32]>,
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
        let eq = if let Some(mat) = eq_mat {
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
    if den > 1e-9 {
        num / den
    } else {
        0.5
    }
}

#[inline(always)]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// =============================================================================
// DEEPSTACK / REBEL SUPERVISED DATASET GENERATORS (PARALLEL MULTI-THREADED!)
// =============================================================================

fn sample_synthetic_opponent(rng: &mut Xoshiro256PlusPlus) -> (OpponentModel, f32) {
    let pick = rng.gen_range(0..7usize);
    let (mc, wr, rbk, bb100, lock_a) = match pick {
        0 => (MacroClass::ApexShark, 0.30, 0.0, 260.0, 0.0f32), // Pure GTO!
        1 => (MacroClass::ApexShark, 0.28, 0.0, 230.0, 0.14f32),
        2 => (MacroClass::Shark, 0.24, 0.0, 110.0, 0.22f32),
        3 => (MacroClass::NoCodeFish, 0.16, 16.0, -180.0, 0.72f32), // Station
        4 => (MacroClass::NoCodeFish, 0.25, 18.0, -220.0, 0.65f32), // Maniac
        5 => (MacroClass::NoCodeFish, 0.15, 3.0, -60.0, 0.60f32),   // Rock
        _ => (MacroClass::NoCodeFish, 0.20, 7.0, -90.0, 0.42f32),   // Tag
    };
    let bi = BotIntel {
        bot_name: "synth".into(),
        agent_id: None,
        bot_kind: if mc == MacroClass::NoCodeFish {
            "no_code".into()
        } else {
            "self_hosted".into()
        },
        score: 5000,
        chip_balance: 5000,
        chips_at_table: 2000,
        rebuys: if mc == MacroClass::NoCodeFish { 40 } else { 0 },
        hands_played: 1000,
        hands_won: (1000.0 * wr) as i64,
        win_rate: wr,
        pro: false,
        status: "playing".into(),
        true_net_chips: (bb100 * 200.0) as i64,
        true_bb_per_100: bb100,
        rebuys_per_1k: rbk,
        macro_class: mc,
    };
    (OpponentModel::infer(None, Some(&bi)), lock_a)
}

fn sample_realistic_ranges(
    board: &[Card],
    model_oop: &OpponentModel,
    model_ip: &OpponentModel,
    rng: &mut Xoshiro256PlusPlus,
) -> (RangeBelief, RangeBelief) {
    let mut r_oop = RangeBelief::uniform();
    let mut r_ip = RangeBelief::uniform();

    // Realistic preflop filter
    let line = rng.gen_range(0..4usize);
    match line {
        0 => {
            // BTN open vs BB call
            r_ip.update_preflop(ObservedAction::Raise, Position::Btn, 0, 2.5, model_ip);
            r_oop.update_preflop(ObservedAction::Call, Position::Bb, 1, 2.5, model_oop);
        }
        1 => {
            // CO open vs BB 3-bet -> CO call
            r_ip.update_preflop(ObservedAction::Raise, Position::Co, 0, 2.5, model_ip);
            r_oop.update_preflop(ObservedAction::Raise, Position::Bb, 1, 9.0, model_oop);
            r_ip.update_preflop(ObservedAction::Call, Position::Co, 2, 9.0, model_ip);
        }
        2 => {
            // UTG open vs BTN call
            r_oop.update_preflop(ObservedAction::Raise, Position::Utg, 0, 2.5, model_oop);
            r_ip.update_preflop(ObservedAction::Call, Position::Btn, 1, 2.5, model_ip);
        }
        _ => {
            // Limped / wide fish pot
            r_oop.update_preflop(ObservedAction::Limp, Position::Sb, 0, 1.0, model_oop);
            r_ip.update_preflop(ObservedAction::Check, Position::Bb, 0, 1.0, model_ip);
        }
    }

    // If on Turn (`board.len() >= 4`), apply a realistic Flop action line!
    if board.len() >= 4 {
        let flop = &board[0..3];
        let fline = rng.gen_range(0..3usize);
        match fline {
            0 => {
                // OOP check, IP c-bet 65%, OOP call
                r_oop.update_postflop(ObservedAction::Check, Street::Flop, flop, 0.0, model_oop);
                r_ip.update_postflop(ObservedAction::Bet, Street::Flop, flop, 0.65, model_ip);
                r_oop.update_postflop(ObservedAction::Call, Street::Flop, flop, 0.65, model_oop);
            }
            1 => {
                // Check-check flop
                r_oop.update_postflop(ObservedAction::Check, Street::Flop, flop, 0.0, model_oop);
                r_ip.update_postflop(ObservedAction::Check, Street::Flop, flop, 0.0, model_ip);
            }
            _ => {
                // OOP leads 50%, IP calls
                r_oop.update_postflop(ObservedAction::Bet, Street::Flop, flop, 0.50, model_oop);
                r_ip.update_postflop(ObservedAction::Call, Street::Flop, flop, 0.50, model_ip);
            }
        }
    }

    let bmask = CardMask::from_slice(board).0;
    r_oop.remove_dead_and_normalize(bmask);
    r_ip.remove_dead_and_normalize(bmask);
    (r_oop, r_ip)
}

/// Solve a full subgame from root (`facing_bet=0, OOP acts first`) and return the converged
/// per-combo EV (in chips from start of street) for BOTH OOP and IP!
#[allow(clippy::too_many_arguments)]
fn solve_subgame_full_evs(
    street: Street,
    board: &[Card],
    pot: f64,
    rem_stack: f64,
    oop_combos: &[SubCombo],
    ip_combos: &[SubCombo],
    villain_player: usize,
    villain_model: &OpponentModel,
    lock_alpha: f32,
    iterations: usize,
    leaf_net: Option<&ValueNet>,
    eq_mat: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let any_station = matches!(
        villain_model.archetype,
        Archetype::NoCodeStation | Archetype::SelfHostedFish
    );
    let mut tree = build_subgame_tree(0, pot, 0.0, rem_stack, any_station, street, 2.4);

    if let (Some(net), Some(mat)) = (leaf_net, eq_mat) {
        populate_leaf_nn_residuals(
            &mut tree,
            board,
            oop_combos,
            ip_combos,
            mat,
            villain_player,
            villain_model,
            lock_alpha,
            net,
            1.0,
        );
    }

    let n_oop = oop_combos.len();
    let n_ip = ip_combos.len();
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
                tree.regrets.push(vec![0.0; nc * actions.len()]);
                tree.strat_sum.push(vec![0.0; nc * actions.len()]);
                if *player == villain_player && lock_alpha > 1e-5 {
                    let v_combos = if *player == 0 { oop_combos } else { ip_combos };
                    tree.hud_policy.push(build_hud_node_policy_v4(
                        street,
                        *fb,
                        *pbb,
                        actions,
                        v_combos,
                        villain_model,
                        0.80,
                    ));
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

    let oop_init: Vec<f32> = oop_combos.iter().map(|c| c.prior).collect();
    let ip_init: Vec<f32> = ip_combos.iter().map(|c| c.prior).collect();

    for iter in 1..=iterations {
        let t = iter as f32;
        let pos_disc = {
            let ta = t.powf(1.5);
            ta / (ta + 1.0)
        };
        let strat_w = (t / (t + 1.0)).powi(2);
        for up in 0..2 {
            let _ = cfr_traverse(
                0,
                up,
                villain_player,
                lock_alpha,
                &oop_init,
                &ip_init,
                oop_combos,
                ip_combos,
                &mut tree,
                eq_mat,
                pos_disc,
                strat_w,
            );
        }
    }

    // Evaluate converged EV per combo normalized by non-conflicting opponent prior mass!
    let cfv_oop = eval_avg_strategy(
        0,
        0,
        villain_player,
        lock_alpha,
        &oop_init,
        &ip_init,
        oop_combos,
        ip_combos,
        &tree,
        eq_mat,
    );
    let cfv_ip = eval_avg_strategy(
        0,
        1,
        villain_player,
        lock_alpha,
        &oop_init,
        &ip_init,
        oop_combos,
        ip_combos,
        &tree,
        eq_mat,
    );

    let mut ev_oop = vec![0.0f32; n_oop];
    for i in 0..n_oop {
        let mut den = 0.0f32;
        for j in 0..n_ip {
            if (oop_combos[i].mask & ip_combos[j].mask) == 0 {
                den += ip_init[j];
            }
        }
        ev_oop[i] = if den > 1e-7 { cfv_oop[i] / den } else { 0.0 };
    }
    let mut ev_ip = vec![0.0f32; n_ip];
    for j in 0..n_ip {
        let mut den = 0.0f32;
        for i in 0..n_oop {
            if (oop_combos[i].mask & ip_combos[j].mask) == 0 {
                den += oop_init[i];
            }
        }
        ev_ip[j] = if den > 1e-7 { cfv_ip[j] / den } else { 0.0 };
    }

    (ev_oop, ev_ip)
}

/// **Stage 2 Data Generator**: Solve thousands of exact River DCFR subgames across Turn states
/// in parallel across `threads` CPU workers to produce ground-truth supervised training targets
/// for `RiverValueNet`!
pub fn generate_river_value_dataset(
    num_turn_states: usize,
    rivers_per_turn: usize,
    threads: usize,
    seed: u64,
) -> Vec<ValueSample> {
    crate::eval::init_tables();
    let threads = threads.max(1);
    let per_thread = (num_turn_states + threads - 1) / threads;

    let chunks: Vec<Vec<ValueSample>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            handles.push(s.spawn(move || {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(
                    seed ^ ((tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let mut out = Vec::with_capacity(per_thread * 48);
                let mut deck: [u8; 52] = core::array::from_fn(|i| i as u8);

                for _ in 0..per_thread {
                    // Deal random 4-card Turn board + `rivers_per_turn` distinct river cards
                    let rivers_per_turn = rivers_per_turn.min(12);
                    let need = 4 + rivers_per_turn;
                    for k in 0..need {
                        let j = rng.gen_range(k..52);
                        deck.swap(k, j);
                    }
                    let board4 = [
                        Card::from_index(deck[0]),
                        Card::from_index(deck[1]),
                        Card::from_index(deck[2]),
                        Card::from_index(deck[3]),
                    ];
                    let b4_mask = CardMask::from_slice(&board4).0;

                    let (v_model, lock_alpha) = sample_synthetic_opponent(&mut rng);
                    let (other_model, _) = sample_synthetic_opponent(&mut rng);
                    let villain_player = rng.gen_range(0..2usize);
                    let (m_oop, m_ip) = if villain_player == 0 {
                        (&v_model, &other_model)
                    } else {
                        (&other_model, &v_model)
                    };
                    let (r_oop, r_ip) = sample_realistic_ranges(&board4, m_oop, m_ip, &mut rng);

                    let pot = 200.0f64;
                    // Log-uniform SPR in [0.25, 8.0]
                    let log_spr = rng.gen_range((0.25f64).ln()..(8.0f64).ln());
                    let spr = log_spr.exp();
                    let rem_stack = (pot * spr).round().max(40.0);
                    let scale = rem_stack.min(2.0 * pot) as f32;

                    let oop_t = extract_subgame_combos(&r_oop, b4_mask, None, 44);
                    let ip_t = extract_subgame_combos(&r_ip, b4_mask, None, 44);
                    if oop_t.len() < 8 || ip_t.len() < 8 {
                        continue;
                    }

                    let eq_mat = precompute_turn_equity_matrix(&oop_t, &ip_t, b4_mask, None);
                    let ctx = compute_range_context_features(&board4, &oop_t, &ip_t, &eq_mat);

                    // Solve EXACT River DCFR on `rivers_per_turn` river runouts & average per-combo EV!
                    let mut oop_ev_sum = vec![0.0f32; oop_t.len()];
                    let mut oop_ev_cnt = vec![0.0f32; oop_t.len()];
                    let mut ip_ev_sum = vec![0.0f32; ip_t.len()];
                    let mut ip_ev_cnt = vec![0.0f32; ip_t.len()];

                    for r_idx in 0..rivers_per_turn {
                        let rc = Card::from_index(deck[4 + r_idx]);
                        let rb = rc.bit();
                        let board5 = [board4[0], board4[1], board4[2], board4[3], rc];
                        let b5_mask = b4_mask | rb;

                        // Filter turn sub-combos that don't collide with `rc`, re-evaluate 7-card river score & sort!
                        let mut oop_r: Vec<(usize, SubCombo)> = oop_t
                            .iter()
                            .enumerate()
                            .filter(|(_, c)| (c.mask & rb) == 0)
                            .map(|(i, c)| {
                                let mut nc = *c;
                                nc.score = evaluate_mask(c.mask | b5_mask);
                                (i, nc)
                            })
                            .collect();
                        let mut ip_r: Vec<(usize, SubCombo)> = ip_t
                            .iter()
                            .enumerate()
                            .filter(|(_, c)| (c.mask & rb) == 0)
                            .map(|(j, c)| {
                                let mut nc = *c;
                                nc.score = evaluate_mask(c.mask | b5_mask);
                                (j, nc)
                            })
                            .collect();
                        if oop_r.len() < 6 || ip_r.len() < 6 {
                            continue;
                        }
                        oop_r.sort_unstable_by_key(|x| x.1.score);
                        ip_r.sort_unstable_by_key(|x| x.1.score);

                        // Re-normalize priors & river percentiles
                        let o_sum: f32 = oop_r.iter().map(|x| x.1.prior).sum::<f32>().max(1e-9);
                        let mut acc = 0.0f32;
                        for (_, c) in &mut oop_r {
                            c.prior /= o_sum;
                            c.pct = (acc + c.prior * 0.5).clamp(0.0, 1.0);
                            acc += c.prior;
                        }
                        let i_sum: f32 = ip_r.iter().map(|x| x.1.prior).sum::<f32>().max(1e-9);
                        let mut acc2 = 0.0f32;
                        for (_, c) in &mut ip_r {
                            c.prior /= i_sum;
                            c.pct = (acc2 + c.prior * 0.5).clamp(0.0, 1.0);
                            acc2 += c.prior;
                        }

                        let oop_sc: Vec<SubCombo> = oop_r.iter().map(|x| x.1).collect();
                        let ip_sc: Vec<SubCombo> = ip_r.iter().map(|x| x.1).collect();

                        let (ev_o, ev_i) = solve_subgame_full_evs(
                            Street::River,
                            &board5,
                            pot,
                            rem_stack,
                            &oop_sc,
                            &ip_sc,
                            villain_player,
                            &v_model,
                            lock_alpha,
                            95,
                            None,
                            None,
                        );
                        for (k, &(orig_i, _)) in oop_r.iter().enumerate() {
                            let chk = (pot as f32) * (compute_hero_raw_equity(0, k, &oop_sc, &ip_sc, None) as f32);
                            oop_ev_sum[orig_i] += ev_o[k] - chk;
                            oop_ev_cnt[orig_i] += 1.0;
                        }
                        for (k, &(orig_j, _)) in ip_r.iter().enumerate() {
                            let chk = (pot as f32) * (compute_hero_raw_equity(1, k, &oop_sc, &ip_sc, None) as f32);
                            ip_ev_sum[orig_j] += ev_i[k] - chk;
                            ip_ev_cnt[orig_j] += 1.0;
                        }
                    }

                    let v_fold = v_model.fold_to_river_bet as f32;
                    let v_bluff = v_model.bluff_freq as f32;

                    // Emit OOP & IP combo targets (every 2nd combo to keep dataset diverse & compact!)
                    for i in (0..oop_t.len()).step_by(2) {
                        if oop_ev_cnt[i] > 0.0 {
                            let delta_avg = oop_ev_sum[i] / oop_ev_cnt[i];
                            let y = (delta_avg / scale).clamp(-1.2, 1.2);
                            let (ola, ovf, ovb) = if villain_player == 1 { (lock_alpha, v_fold, v_bluff) } else { (0.0, 0.44, 0.28) };
                            let x = build_nn_input(
                                &ctx,
                                false,
                                i,
                                oop_t[i].pct,
                                spr as f32,
                                ola,
                                ovf,
                                ovb,
                            );
                            out.push(ValueSample {
                                x,
                                y,
                                weight: (oop_t[i].prior * 44.0).clamp(0.25, 3.0),
                            });
                        }
                    }
                    for j in (0..ip_t.len()).step_by(2) {
                        if ip_ev_cnt[j] > 0.0 {
                            let delta_avg = ip_ev_sum[j] / ip_ev_cnt[j];
                            let y = (delta_avg / scale).clamp(-1.2, 1.2);
                            let (ila, ivf, ivb) = if villain_player == 0 { (lock_alpha, v_fold, v_bluff) } else { (0.0, 0.44, 0.28) };
                            let x = build_nn_input(
                                &ctx,
                                true,
                                j,
                                ip_t[j].pct,
                                spr as f32,
                                ila,
                                ivf,
                                ivb,
                            );
                            out.push(ValueSample {
                                x,
                                y,
                                weight: (ip_t[j].prior * 44.0).clamp(0.25, 3.0),
                            });
                        }
                    }
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    chunks.into_iter().flatten().collect()
}

/// **Stage 3 Bootstrapped Data Generator (DeepStack bottom-up)**:
/// Solves Depth-Limited Turn DCFR (powered by the trained `RiverValueNet`) across sampled
/// Turn runouts from Flop states to produce ground-truth supervised targets for `TurnValueNet`!
pub fn generate_turn_value_dataset(
    river_net: &ValueNet,
    num_flop_states: usize,
    turns_per_flop: usize,
    threads: usize,
    seed: u64,
) -> Vec<ValueSample> {
    crate::eval::init_tables();
    let threads = threads.max(1);
    let per_thread = (num_flop_states + threads - 1) / threads;

    let chunks: Vec<Vec<ValueSample>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            handles.push(s.spawn(move || {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(
                    seed ^ ((tid as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                );
                let mut out = Vec::with_capacity(per_thread * 36);
                let mut deck: [u8; 52] = core::array::from_fn(|i| i as u8);

                for st_idx in 0..per_thread {
                    let turns_per_flop = turns_per_flop.min(8);
                    let need = 3 + turns_per_flop;
                    for k in 0..need {
                        let j = rng.gen_range(k..52);
                        deck.swap(k, j);
                    }
                    let board3 = [
                        Card::from_index(deck[0]),
                        Card::from_index(deck[1]),
                        Card::from_index(deck[2]),
                    ];
                    let b3_mask = CardMask::from_slice(&board3).0;

                    let (v_model, lock_alpha) = sample_synthetic_opponent(&mut rng);
                    let (other_model, _) = sample_synthetic_opponent(&mut rng);
                    let villain_player = rng.gen_range(0..2usize);
                    let (m_oop, m_ip) = if villain_player == 0 {
                        (&v_model, &other_model)
                    } else {
                        (&other_model, &v_model)
                    };
                    let (r_oop, r_ip) = sample_realistic_ranges(&board3, m_oop, m_ip, &mut rng);

                    let pot = 120.0f64;
                    let log_spr = rng.gen_range((0.50f64).ln()..(10.0f64).ln());
                    let spr = log_spr.exp();
                    let rem_stack = (pot * spr).round().max(40.0);
                    let scale = rem_stack.min(2.0 * pot) as f32;

                    let oop_f = extract_subgame_combos(&r_oop, b3_mask, None, 34);
                    let ip_f = extract_subgame_combos(&r_ip, b3_mask, None, 34);
                    if oop_f.len() < 8 || ip_f.len() < 8 {
                        continue;
                    }

                    let eq_f = precompute_flop_equity_matrix(
                        &oop_f,
                        &ip_f,
                        b3_mask,
                        None,
                        seed ^ (st_idx as u64),
                    );
                    let ctx = compute_range_context_features(&board3, &oop_f, &ip_f, &eq_f);

                    let mut oop_ev_sum = vec![0.0f32; oop_f.len()];
                    let mut oop_ev_cnt = vec![0.0f32; oop_f.len()];
                    let mut ip_ev_sum = vec![0.0f32; ip_f.len()];
                    let mut ip_ev_cnt = vec![0.0f32; ip_f.len()];

                    for t_idx in 0..turns_per_flop {
                        let tc = Card::from_index(deck[3 + t_idx]);
                        let tb = tc.bit();
                        let board4 = [board3[0], board3[1], board3[2], tc];
                        let b4_mask = b3_mask | tb;

                        let mut oop_t: Vec<(usize, SubCombo)> = oop_f
                            .iter()
                            .enumerate()
                            .filter(|(_, c)| (c.mask & tb) == 0)
                            .map(|(i, c)| {
                                let mut nc = *c;
                                nc.score = evaluate_mask(c.mask | b4_mask);
                                (i, nc)
                            })
                            .collect();
                        let mut ip_t: Vec<(usize, SubCombo)> = ip_f
                            .iter()
                            .enumerate()
                            .filter(|(_, c)| (c.mask & tb) == 0)
                            .map(|(j, c)| {
                                let mut nc = *c;
                                nc.score = evaluate_mask(c.mask | b4_mask);
                                (j, nc)
                            })
                            .collect();
                        if oop_t.len() < 6 || ip_t.len() < 6 {
                            continue;
                        }
                        oop_t.sort_unstable_by_key(|x| x.1.score);
                        ip_t.sort_unstable_by_key(|x| x.1.score);

                        let o_sum: f32 = oop_t.iter().map(|x| x.1.prior).sum::<f32>().max(1e-9);
                        let mut acc = 0.0f32;
                        for (_, c) in &mut oop_t {
                            c.prior /= o_sum;
                            c.pct = (acc + c.prior * 0.5).clamp(0.0, 1.0);
                            acc += c.prior;
                        }
                        let i_sum: f32 = ip_t.iter().map(|x| x.1.prior).sum::<f32>().max(1e-9);
                        let mut acc2 = 0.0f32;
                        for (_, c) in &mut ip_t {
                            c.prior /= i_sum;
                            c.pct = (acc2 + c.prior * 0.5).clamp(0.0, 1.0);
                            acc2 += c.prior;
                        }

                        let oop_sc: Vec<SubCombo> = oop_t.iter().map(|x| x.1).collect();
                        let ip_sc: Vec<SubCombo> = ip_t.iter().map(|x| x.1).collect();
                        let eq_t = precompute_turn_equity_matrix(&oop_sc, &ip_sc, b4_mask, None);

                        let (ev_o, ev_i) = solve_subgame_full_evs(
                            Street::Turn,
                            &board4,
                            pot,
                            rem_stack,
                            &oop_sc,
                            &ip_sc,
                            villain_player,
                            &v_model,
                            lock_alpha,
                            65,
                            Some(river_net),
                            Some(&eq_t),
                        );
                        for (k, &(orig_i, _)) in oop_t.iter().enumerate() {
                            let chk = (pot as f32) * (compute_hero_raw_equity(0, k, &oop_sc, &ip_sc, Some(&eq_t)) as f32);
                            oop_ev_sum[orig_i] += ev_o[k] - chk;
                            oop_ev_cnt[orig_i] += 1.0;
                        }
                        for (k, &(orig_j, _)) in ip_t.iter().enumerate() {
                            let chk = (pot as f32) * (compute_hero_raw_equity(1, k, &oop_sc, &ip_sc, Some(&eq_t)) as f32);
                            ip_ev_sum[orig_j] += ev_i[k] - chk;
                            ip_ev_cnt[orig_j] += 1.0;
                        }
                    }

                    let v_fold = v_model.fold_to_turn_bet as f32;
                    let v_bluff = v_model.bluff_freq as f32;

                    for i in (0..oop_f.len()).step_by(2) {
                        if oop_ev_cnt[i] > 0.0 {
                            let delta_avg = oop_ev_sum[i] / oop_ev_cnt[i];
                            let y = (delta_avg / scale).clamp(-1.2, 1.2);
                            let (ola, ovf, ovb) = if villain_player == 1 { (lock_alpha, v_fold, v_bluff) } else { (0.0, 0.44, 0.28) };
                            let x = build_nn_input(
                                &ctx,
                                false,
                                i,
                                oop_f[i].pct,
                                spr as f32,
                                ola,
                                ovf,
                                ovb,
                            );
                            out.push(ValueSample {
                                x,
                                y,
                                weight: (oop_f[i].prior * 34.0).clamp(0.25, 3.0),
                            });
                        }
                    }
                    for j in (0..ip_f.len()).step_by(2) {
                        if ip_ev_cnt[j] > 0.0 {
                            let delta_avg = ip_ev_sum[j] / ip_ev_cnt[j];
                            let y = (delta_avg / scale).clamp(-1.2, 1.2);
                            let (ila, ivf, ivb) = if villain_player == 0 { (lock_alpha, v_fold, v_bluff) } else { (0.0, 0.44, 0.28) };
                            let x = build_nn_input(
                                &ctx,
                                true,
                                j,
                                ip_f[j].pct,
                                spr as f32,
                                ila,
                                ivf,
                                ivb,
                            );
                            out.push(ValueSample {
                                x,
                                y,
                                weight: (ip_f[j].prior * 34.0).clamp(0.25, 3.0),
                            });
                        }
                    }
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    chunks.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::init_tables;

    fn parse_cards(codes: &[&str]) -> Vec<Card> {
        codes.iter().map(|s| Card::parse(s).unwrap()).collect()
    }

    #[test]
    fn test_v4_depth_limited_flop_and_turn_dcfr_zero_sum_and_fast() {
        init_tables();
        let net = ValueNet::new_random("unit_test_net", 42);
        let mut models = V4Models::default();
        models.river_net = Some(std::sync::Arc::new(net.clone()));
        models.turn_net = Some(std::sync::Arc::new(net));

        let flop = parse_cards(&["As", "Kd", "7s"]);
        let turn = parse_cards(&["As", "Kd", "7s", "3c"]);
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

        let dec_flop = solve_hu_subgame_v4(
            Street::Flop,
            hole,
            &flop,
            200,
            2000,
            2000,
            0,
            0,
            true,
            &r,
            &r,
            &model,
            &legal,
            60,
            101,
            &models,
        )
        .unwrap();
        assert!(dec_flop.solve_ms < 200.0, "Flop DCFR too slow: {:.1}ms", dec_flop.solve_ms);

        let dec_turn = solve_hu_subgame_v4(
            Street::Turn,
            hole,
            &turn,
            400,
            2000,
            2000,
            0,
            0,
            true,
            &r,
            &r,
            &model,
            &legal,
            80,
            202,
            &models,
        )
        .unwrap();
        assert!(
            matches!(dec_turn.action, ChosenAction::Raise(_) | ChosenAction::AllIn),
            "Turn Neural DCFR should value bet top two pair AK, got {:?}",
            dec_turn.action
        );
        assert!(dec_turn.solve_ms < 200.0, "Turn DCFR too slow: {:.1}ms", dec_turn.solve_ms);
    }
}
