//! Doppio V7 ("Apex") Solver:
//!
//! Built directly on V6's exact eligible-pot normalization and V5's Jekyll & Hyde dual-regime
//! foundation, fixing all 6 structural leaks identified in our 14,690-hand Season 17 forensic audit:
//! 1. Exact `HandStrengthTier` taxonomy separating `NutValue`/`Monster` (true TwoPair+, Sets, Trips,
//!    Straights, Flushes, FH+) from `StrongOnePair` (AA/KK/TPTK) and fixing paired-board underpairs
//!    (`77` on `8-4-4`, `88` on `A-A-4-2`). Overbets (>=1.5x) & deep jams are strictly `NutValue+`!
//! 2. `street_raises` multi-raise fold-equity collapse & anti-spew guard: stops 5-bet flush-draw
//!    spew (`Kd8d`), 7-bet 331BB `AKo` preflop shoves, and 1-pair multi-raise stack-offs at deep SPR.
//! 3. Postflop raise discipline: blocks raising bets (`to_call > 0`) with medium/underpairs
//!    (`TT on A65`, `JJ on K87`, `KT on T82`), stopping the `-69k` postflop fold bleed.
//! 4. Stack-weighted multiway station detection (`atm_stack_weight >= 0.55`) & flop jam SPR cap
//!    (`<= 3.2` / `<= 4.2` Monster HU vs ATM) — stops 10x flop shoves into deep sharks!
//! 5. River DCFR V7 (`solve_hu_subgame_cfr_v7`) with overbet fold-curve scaling & non-nut overbet
//!    safety guard — stops `Qd6c` 5.5x pot river open-shoves!
//! 6. 0%-rake deep-stack preflop implied-odds expansion (`A2s-A9s`, `K/Qxs`, suited connectors,
//!    small pocket pairs) + sharper high-F3B shark 3-betting (`F3B >= 62%`).

use crate::cards::{Card, Combo};
use crate::equity::{compute_equity, EquityReport};
use crate::eval::{BoardTexture, HandCategory, HandFeatures};
use crate::opponent::Archetype;
use crate::protocol::{ChosenAction, Position, Street};
use crate::range::{hole_preflop_percentile, RangeBelief};
use crate::solver::{DecisionContext, DecisionOutput};
use crate::v4_params::{global_v4_models, V4Models};
use crate::blueprint::PreflopSpot;
use rand::Rng;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Debug)]
pub enum HandStrengthTier {
    BoardOnly = 0,
    Air = 1,
    WeakOnePair = 2,
    MediumOnePair = 3,
    StrongOnePair = 4,
    NutValue = 5,
    Monster = 6,
}

impl HandStrengthTier {
    pub fn is_nut_value(self) -> bool {
        self >= HandStrengthTier::NutValue
    }

    pub fn is_strong_one_pair(self) -> bool {
        self == HandStrengthTier::StrongOnePair
    }

    pub fn is_medium_or_weak_pair(self) -> bool {
        matches!(self, HandStrengthTier::WeakOnePair | HandStrengthTier::MediumOnePair)
    }
}

/// Exact V7 hand-strength taxonomy fixing both:
/// - One-pair overbetting (`AJ`, `KJ`, `AA` are `StrongOnePair`, NEVER `NutValue`)
/// - Paired-board underpairs (`77` on `8-4-4`, `88` on `A-A-4-2` are `MediumOnePair`, NEVER `TwoPair`!)
pub fn classify_hand_strength_v7(
    hole: [Card; 2],
    board: &[Card],
    feats: &HandFeatures,
    tex: &BoardTexture,
) -> HandStrengthTier {
    let Some(cat) = feats.category else {
        return HandStrengthTier::Air;
    };
    let r0 = hole[0].rank();
    let r1 = hole[1].rank();
    let pocket_pair = r0 == r1;
    let hi_hole = r0.max(r1);
    let lo_hole = r0.min(r1);

    let mut rank_counts = [0u8; 13];
    let mut suit_counts = [0u8; 4];
    let mut top_board = 0u8;
    for &c in board {
        rank_counts[c.rank() as usize] += 1;
        suit_counts[c.suit() as usize] += 1;
        if c.rank() > top_board {
            top_board = c.rank();
        }
    }

    // Check whether hero actually improves the 5-card board (on river)
    let board_only_5 = if board.len() == 5 {
        let board_mask = crate::cards::CardMask::from_slice(board).0;
        let board_score = crate::eval::evaluate_mask(board_mask);
        feats.score <= board_score
    } else {
        false
    };
    if board_only_5 {
        return HandStrengthTier::BoardOnly;
    }

    match cat {
        HandCategory::StraightFlush | HandCategory::Quads => HandStrengthTier::Monster,
        HandCategory::FullHouse => {
            // If board has trips and hero holds a low pocket pair or weak pair, still strong Monster/NutValue
            if tex.is_trips && !pocket_pair && rank_counts[r0 as usize] == 0 && rank_counts[r1 as usize] == 0 {
                HandStrengthTier::BoardOnly
            } else {
                HandStrengthTier::Monster
            }
        }
        HandCategory::Flush => {
            if let Some(fs) = tex.flush_suit {
                let b_cnt = suit_counts[fs as usize];
                let h_flush_ranks: Vec<u8> = hole
                    .iter()
                    .filter(|c| c.suit() == fs)
                    .map(|c| c.rank())
                    .collect();
                if h_flush_ranks.is_empty() {
                    return HandStrengthTier::BoardOnly;
                }
                let best_h_flush = *h_flush_ranks.iter().max().unwrap_or(&0);
                if b_cnt >= 4 {
                    // 4-flush board: only A/K/Q flush is NutValue; small single-card flush is Strong/Medium!
                    if best_h_flush >= 11 {
                        HandStrengthTier::Monster
                    } else if best_h_flush >= 9 {
                        HandStrengthTier::NutValue
                    } else if best_h_flush >= 6 {
                        HandStrengthTier::StrongOnePair
                    } else {
                        HandStrengthTier::MediumOnePair
                    }
                } else if best_h_flush >= 11 {
                    HandStrengthTier::Monster
                } else {
                    HandStrengthTier::NutValue
                }
            } else {
                HandStrengthTier::NutValue
            }
        }
        HandCategory::Straight => {
            if tex.is_four_flush {
                HandStrengthTier::StrongOnePair
            } else if tex.is_paired || tex.flush_suit.map(|fs| suit_counts[fs as usize] >= 3).unwrap_or(false) {
                HandStrengthTier::NutValue
            } else {
                HandStrengthTier::Monster
            }
        }
        HandCategory::Trips => {
            if feats.is_board_trips_only {
                return HandStrengthTier::BoardOnly;
            }
            if feats.is_set {
                if tex.is_four_flush || tex.four_straight {
                    HandStrengthTier::NutValue
                } else {
                    HandStrengthTier::Monster
                }
            } else {
                // Paired-board trips (hero holds 1 matching card)
                let kicker = if rank_counts[r0 as usize] >= 2 { r1 } else { r0 };
                if tex.is_four_flush {
                    HandStrengthTier::StrongOnePair
                } else if kicker >= 8 {
                    HandStrengthTier::NutValue
                } else {
                    HandStrengthTier::StrongOnePair
                }
            }
        }
        HandCategory::TwoPair => {
            if feats.is_board_two_pair_only {
                return HandStrengthTier::BoardOnly;
            }
            if feats.is_two_pair_using_both && !tex.is_paired {
                // TRUE two pair on an unpaired board!
                if tex.is_four_flush || tex.four_straight {
                    HandStrengthTier::StrongOnePair
                } else {
                    HandStrengthTier::NutValue
                }
            } else if tex.is_double_paired {
                // Double-paired board: hero only beats board if holding pocket pair > lower board pair
                if pocket_pair && r0 > top_board {
                    HandStrengthTier::StrongOnePair
                } else {
                    HandStrengthTier::MediumOnePair
                }
            } else if tex.is_paired {
                // Single-paired board (e.g. 8-4-4 or A-A-4-2):
                // Functionally a ONE-PAIR hand (overpair, top pair, or underpair)!
                if pocket_pair {
                    if r0 > top_board && !tex.is_four_flush && !tex.four_straight {
                        HandStrengthTier::StrongOnePair
                    } else {
                        // Underpair on paired board (e.g. 77 on 8-4-4, 88 on A-A-4-2) -> MediumOnePair!
                        HandStrengthTier::MediumOnePair
                    }
                } else {
                    let hit0 = rank_counts[r0 as usize] == 1;
                    let hit1 = rank_counts[r1 as usize] == 1;
                    let paired_rank = if hit0 && hit1 {
                        hi_hole
                    } else if hit0 {
                        r0
                    } else {
                        r1
                    };
                    let kicker = if paired_rank == r0 { r1 } else { r0 };
                    // Find highest unpaired rank on board
                    let highest_unpaired = board
                        .iter()
                        .filter(|c| rank_counts[c.rank() as usize] == 1)
                        .map(|c| c.rank())
                        .max()
                        .unwrap_or(0);
                    if paired_rank == highest_unpaired
                        && paired_rank >= top_board
                        && kicker >= 8
                        && !tex.is_four_flush
                        && !tex.four_straight
                    {
                        HandStrengthTier::StrongOnePair
                    } else {
                        HandStrengthTier::MediumOnePair
                    }
                }
            } else {
                HandStrengthTier::NutValue
            }
        }
        HandCategory::OnePair => {
            if feats.is_board_pair_only {
                return HandStrengthTier::Air;
            }
            if !tex.is_four_flush
                && !tex.four_straight
                && (feats.is_overpair || feats.is_top_pair_good_kicker)
            {
                HandStrengthTier::StrongOnePair
            } else if feats.is_top_pair || feats.is_overpair || feats.is_second_pair {
                HandStrengthTier::MediumOnePair
            } else {
                let _ = lo_hole;
                HandStrengthTier::WeakOnePair
            }
        }
        HandCategory::HighCard => HandStrengthTier::Air,
    }
}

pub fn decide_v7(ctx: &DecisionContext<'_>) -> DecisionOutput {
    decide_v7_with_models(ctx, &global_v4_models())
}

pub fn decide_v7_with_models(ctx: &DecisionContext<'_>, models: &V4Models) -> DecisionOutput {
    // 1. Exact V6 eligible-pot normalization (prevents unmatched mega-shove pot-odds illusion!)
    let mut eligible_context = ctx.clone();
    let hero_maximum_bet = ctx.hero_bet_street + ctx.hero_stack;
    let inaccessible_chips: i64 = ctx
        .villains
        .iter()
        .map(|villain| villain.bet_street)
        .chain(ctx.folded_bets.iter().copied())
        .map(|bet_street| (bet_street - hero_maximum_bet).max(0))
        .sum();
    eligible_context.pot = (ctx.pot - inaccessible_chips).max(0);
    for villain in &mut eligible_context.villains {
        villain.bet_street = villain.bet_street.min(hero_maximum_bet);
    }
    if let Some(call_amount) = &mut eligible_context.legal.call_amount {
        *call_amount = (*call_amount).min(ctx.hero_stack);
    }

    let to_call = eligible_context.legal.to_call();
    let betting_closed = !ctx.villains.is_empty()
        && ctx.villains.iter().all(|villain| villain.stack == 0);
    if ctx.street != Street::Preflop
        && ctx.villains.len() == 1
        && (betting_closed || to_call >= ctx.hero_stack)
    {
        let ranges: Vec<_> = ctx.villains.iter().map(|villain| villain.range).collect();
        let report = compute_equity(ctx.hole, ctx.board, &ranges, ctx.seed);
        let ev_chips = report.equity_vs_range * (eligible_context.pot + to_call) as f64
            - to_call as f64;
        let action = if to_call == 0 {
            ChosenAction::Check
        } else if ev_chips > 0.0 {
            ChosenAction::Call
        } else {
            ChosenAction::Fold
        };
        return DecisionOutput {
            action: action.sanitize(&ctx.legal),
            ev_chips: ev_chips.max(0.0),
            equity: report.equity_vs_range,
            reason: format!(
                "v7_showdown(pot={},excluded={},call={},ev={:.0})",
                eligible_context.pot, inaccessible_chips, to_call, ev_chips
            ),
        };
    }

    let out = match eligible_context.street {
        Street::Preflop => decide_preflop_v7(&eligible_context, models),
        Street::Flop | Street::Turn | Street::River => decide_postflop_v7(&eligible_context, models),
    };
    DecisionOutput {
        action: out.action.sanitize(&ctx.legal),
        ev_chips: out.ev_chips,
        equity: out.equity,
        reason: out.reason,
    }
}

fn pos_to_pf_idx(pos: Position) -> usize {
    match pos {
        Position::Utg => 0,
        Position::Hj => 1,
        Position::Co => 2,
        Position::Btn => 3,
        Position::Sb => 4,
        Position::Bb => 5,
    }
}

fn decide_preflop_v7(ctx: &DecisionContext<'_>, models: &V4Models) -> DecisionOutput {
    let p = &models.params;
    let combo = Combo::new(ctx.hole[0], ctx.hole[1]);
    let c169 = combo.class169();
    let pct = hole_preflop_percentile(ctx.hole) as f64;
    let pct_bp_top = if let Some(ref bp) = models.preflop {
        let bp_pct = bp.hand_strength(c169) as f64;
        if pct >= 0.72 && bp_pct >= 0.72 {
            0.55 * bp_pct + 0.45 * pct
        } else {
            pct
        }
    } else {
        pct
    };

    let (hi, lo) = combo.high_low_ranks();
    let is_pair = combo.is_pair();
    let is_suited = combo.is_suited();
    let bb = ctx.big_blind.max(1) as f64;
    let to_call = ctx.legal.to_call();
    let to_call_bb = to_call as f64 / bb;
    let pot = ctx.pot.max(1) as f64;
    let current_bet = (ctx.hero_bet_street + to_call).max(ctx.big_blind);

    let max_v_stack = ctx
        .villains
        .iter()
        .map(|v| v.stack + v.bet_street)
        .max()
        .unwrap_or(ctx.hero_stack);
    let eff_stack = (ctx.hero_stack + ctx.hero_bet_street).min(max_v_stack) as f64;
    let eff_bb = (eff_stack / bb).max(1.0);
    let short_stack = eff_bb <= 55.0;

    let primary_v = ctx.villains.first();
    let aggressor = ctx.villains.iter().find(|v| v.is_aggressor).or(primary_v);

    let any_station = ctx.villains.iter().any(|v| {
        v.model.is_no_code_atm
            || matches!(
                v.model.archetype,
                Archetype::NoCodeStation | Archetype::SelfHostedFish
            )
    });
    let any_maniac = ctx
        .villains
        .iter()
        .any(|v| v.model.archetype == Archetype::NoCodeManiac);
    let all_sharks = !ctx.villains.is_empty()
        && ctx.villains.iter().all(|v| v.model.archetype.is_shark());
    let max_shark_temp = ctx
        .villains
        .iter()
        .map(|v| v.model.quantal_temp)
        .fold(0.0f64, f64::max);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(ctx.seed ^ 0x7777_CAFE_BEEF_2026);

    // =========================================================================
    // CASE 1: UNOPENED POT — Min-Steal Vampire + 0%-Rake Deep-Stack Suited Equity
    // =========================================================================
    if ctx.preflop_raises == 0 && ctx.preflop_limpers == 0 && to_call <= ctx.big_blind {
        if ctx.legal.can_check && ctx.hero_pos == Position::Bb {
            return DecisionOutput {
                action: ChosenAction::Check,
                ev_chips: pot * 0.5,
                equity: pct,
                reason: "v7_pf_bb_walk".into(),
            };
        }

        let behind_vs: Vec<_> = ctx
            .villains
            .iter()
            .filter(|v| v.pos.preflop_lateness() > ctx.hero_pos.preflop_lateness())
            .collect();
        let active_behind = if behind_vs.is_empty() {
            ctx.villains.iter().collect::<Vec<_>>()
        } else {
            behind_vs
        };

        let mut fstl_wsum = 0.0f64;
        let mut fstl_w = 0.0f64;
        for v in &active_behind {
            let w = if matches!(v.pos, Position::Sb | Position::Bb) {
                1.5
            } else {
                1.0
            };
            fstl_wsum += v.model.fold_to_steal * w;
            fstl_w += w;
        }
        let behind_fold_steal = if fstl_w > 0.0 {
            fstl_wsum / fstl_w
        } else {
            0.50
        };
        let any_maniac_behind = active_behind
            .iter()
            .any(|v| v.model.archetype == Archetype::NoCodeManiac);
        let behind_all_atm = !active_behind.is_empty()
            && active_behind.iter().all(|v| {
                v.model.is_no_code_atm
                    || matches!(v.model.archetype, Archetype::NoCodeRock | Archetype::NoCodeTag)
                        && v.model.fold_to_steal >= 0.64
            });
        let behind_loose_station = active_behind
            .iter()
            .any(|v| v.model.archetype == Archetype::NoCodeStation && v.model.fold_to_steal < 0.45);

        let mut open_top = match ctx.hero_pos {
            Position::Utg => 0.22,
            Position::Hj => 0.30,
            Position::Co => 0.42,
            Position::Btn => 0.60,
            Position::Sb => {
                if active_behind.len() <= 1 {
                    0.78
                } else {
                    0.58
                }
            }
            Position::Bb => 0.58,
        };

        if !any_maniac_behind {
            match ctx.hero_pos {
                Position::Sb => {
                    let steal_adj = (behind_fold_steal - 0.50) * 0.80;
                    open_top = (open_top + steal_adj).clamp(0.44, 0.92);
                }
                Position::Btn => {
                    let steal_adj = (behind_fold_steal - 0.50) * 0.95;
                    open_top = (open_top + steal_adj).clamp(0.38, 0.88);
                }
                Position::Co => {
                    let steal_adj = (behind_fold_steal - 0.50) * 0.78;
                    open_top = (open_top + steal_adj).clamp(0.30, 0.68);
                }
                Position::Hj => {
                    if behind_fold_steal >= 0.60 {
                        open_top = (open_top + (behind_fold_steal - 0.52) * 0.68).clamp(0.28, 0.50);
                    }
                }
                Position::Utg => {
                    if behind_all_atm && behind_fold_steal >= 0.66 {
                        open_top = (open_top + (behind_fold_steal - 0.58) * 0.55).clamp(0.22, 0.36);
                    }
                }
                _ => {}
            }
        } else if ctx.players_behind_to_act >= 1 {
            open_top = (open_top - 0.05).max(0.16);
        }

        // 0%-rake deep-stack suited implied-odds boost (live DB: A2-A9s +942 BB/100, SC +432 BB/100!)
        let deep_implied_open = eff_bb >= 80.0
            && !any_maniac_behind
            && ((is_suited && hi == 12) // all Axs
                || (is_suited && hi - lo <= 2 && lo >= 3 && matches!(ctx.hero_pos, Position::Hj | Position::Co | Position::Btn | Position::Sb))
                || (is_pair && matches!(ctx.hero_pos, Position::Hj | Position::Co | Position::Btn | Position::Sb)));

        let cutoff = 1.0 - open_top;
        let jitter = if max_shark_temp > 0.05 && !behind_all_atm {
            (rng.gen::<f64>() - 0.5) * 0.035
        } else {
            0.0
        };

        if pct + jitter >= cutoff || deep_implied_open {
            let open_mult = if behind_loose_station && pct >= 0.72 {
                3.4
            } else if behind_loose_station {
                2.8
            } else if behind_all_atm && pct >= 0.88 {
                2.8
            } else if behind_fold_steal >= 0.62 && matches!(ctx.hero_pos, Position::Co | Position::Btn) {
                2.0
            } else if behind_fold_steal >= 0.62 && ctx.hero_pos == Position::Sb {
                2.1
            } else if behind_fold_steal >= 0.56 {
                2.2
            } else if ctx.hero_pos == Position::Sb {
                2.7
            } else {
                2.3
            };
            let raise_to = (open_mult * bb).round() as i64;
            return DecisionOutput {
                action: ChosenAction::Raise(raise_to),
                ev_chips: bb * if behind_fold_steal >= 0.65 { 1.45 } else { 1.15 },
                equity: pct,
                reason: format!(
                    "v7_pf_rfi(pos={:?},pct={:.2},cut={:.2},fstl={:.2},sz={})",
                    ctx.hero_pos, pct, cutoff, behind_fold_steal, raise_to
                ),
            };
        }

        if ctx.hero_pos == Position::Sb
            && to_call <= ctx.big_blind / 2
            && !any_maniac
            && (pct >= 0.30 || (is_suited && eff_bb >= 60.0))
        {
            return DecisionOutput {
                action: ChosenAction::Call,
                ev_chips: bb * 0.18,
                equity: pct,
                reason: format!("v7_pf_sb_complete(pct={:.2})", pct),
            };
        }

        return DecisionOutput {
            action: if ctx.legal.can_check {
                ChosenAction::Check
            } else {
                ChosenAction::Fold
            },
            ev_chips: 0.0,
            equity: pct,
            reason: format!(
                "v7_pf_rfi_fold(pos={:?},pct={:.2}<{:.2})",
                ctx.hero_pos, pct, cutoff
            ),
        };
    }

    // =========================================================================
    // CASE 2: LIMPED POT — Punish Limpers + 0%-Rake Deep-Stack Overlimp Implied Odds!
    // =========================================================================
    if ctx.preflop_raises == 0 && ctx.preflop_limpers >= 1 {
        let in_pos = matches!(ctx.hero_pos, Position::Btn | Position::Co | Position::Hj);
        let limpers = ctx.preflop_limpers as f64;
        let wide_shark_limp = ctx
            .villains
            .iter()
            .any(|v| v.model.archetype.is_shark() && v.model.vpip >= 0.50);

        let iso_top = if in_pos {
            if any_station || wide_shark_limp {
                0.48
            } else {
                0.42
            }
        } else if ctx.hero_pos == Position::Bb {
            0.28
        } else {
            0.30
        };
        let iso_cut = 1.0 - iso_top;

        if pct >= iso_cut {
            let oop_extra = if in_pos { 0.0 } else { 1.0 };
            let station_extra = if any_station && pct >= 0.78 { 1.0 } else { 0.0 };
            let iso_bb = 3.5 + limpers * 1.15 + oop_extra + station_extra;
            let raise_to = (iso_bb * bb).round() as i64;
            return DecisionOutput {
                action: ChosenAction::Raise(raise_to),
                ev_chips: bb * (1.5 + limpers * 0.7),
                equity: pct,
                reason: format!(
                    "v7_pf_iso(limp={},pct={:.2},sz={})",
                    ctx.preflop_limpers, pct, raise_to
                ),
            };
        }

        if ctx.legal.can_check {
            return DecisionOutput {
                action: ChosenAction::Check,
                ev_chips: pot * 0.25,
                equity: pct,
                reason: format!("v7_pf_bb_check_limp(pct={:.2})", pct),
            };
        }

        // 0%-rake deep-stack speculative overlimp: all pairs, all Axs, Kxs/Q6s+ IP, suited connectors/1-2-gappers!
        let speculative = is_pair
            || (is_suited && (hi == 12 || (hi - lo <= 2 && lo >= 3)))
            || (eff_bb >= 110.0 && in_pos && is_suited && (hi >= 10 && lo >= 5));
        if to_call <= ctx.big_blind && (pct >= 0.36 || (in_pos && speculative && pct >= 0.22)) {
            return DecisionOutput {
                action: ChosenAction::Call,
                ev_chips: bb * 0.35,
                equity: pct,
                reason: format!("v7_pf_overlimp(pct={:.2},spec={})", pct, speculative),
            };
        }

        return DecisionOutput {
            action: ChosenAction::Fold,
            ev_chips: 0.0,
            equity: pct,
            reason: format!("v7_pf_limp_fold(pct={:.2})", pct),
        };
    }

    // =========================================================================
    // CASE 3: FACING SINGLE OPEN RAISE — High-F3B Shark 3-Bet + Deep Implied-Odds Calling
    // =========================================================================
    if ctx.preflop_raises == 1 && to_call_bb <= 12.0 {
        let v_model = aggressor.map(|v| &v.model);
        let v_arch = v_model.map(|m| m.archetype).unwrap_or(Archetype::NoCodeTag);
        let v_f3b = v_model.map(|m| m.fold_to_3bet).unwrap_or(0.48);
        let v_pfr = v_model.map(|m| m.pfr).unwrap_or(0.20);
        let v_vpip = v_model.map(|m| m.vpip).unwrap_or(0.28);
        let v_is_atm = v_model.map(|m| m.is_no_code_atm).unwrap_or(false);
        let v_wide_shark = v_arch.is_shark() && (v_vpip >= 0.42 || v_pfr >= 0.25 || v_f3b >= 0.52);

        let in_pos = aggressor
            .map(|v| ctx.hero_pos.postflop_order() > v.pos.postflop_order())
            .unwrap_or(false);
        let op_idx = aggressor.map(|v| pos_to_pf_idx(v.pos)).unwrap_or(0);
        let callers_already = ctx
            .villains
            .iter()
            .filter(|v| !v.is_aggressor && v.bet_street >= (current_bet / 2).max(ctx.big_blind))
            .count();

        let val_3bet_top = match v_arch {
            Archetype::NoCodeManiac => 0.22,
            Archetype::NoCodeStation | Archetype::SelfHostedFish => {
                if v_is_atm && v_pfr < 0.20 {
                    0.125
                } else {
                    0.165
                }
            }
            Archetype::NoCodeRock => 0.045,
            Archetype::ApexShark | Archetype::SvanCloneShark => {
                let f3b_boost = ((v_f3b - 0.50) * 0.22).clamp(0.0, 0.055);
                let base = match op_idx {
                    0 => if in_pos { 0.095 } else { 0.085 },
                    1 => if in_pos { 0.105 } else { 0.090 },
                    2 => if in_pos { 0.125 } else { 0.105 },
                    _ => if in_pos { 0.140 } else { 0.120 },
                };
                base + f3b_boost
            }
            Archetype::NoCodeTag => 0.095,
        };

        // Polar IP/BB 3-betting vs high-F3B sharks (Top #4-#35 fold 62-95% to 3-bets!)
        let is_suited_3bet_bluff = is_suited
            && ((hi == 12 && lo <= 4)
                || (hi >= 8 && hi - lo <= 2)
                || (v_f3b >= 0.64 && in_pos && hi >= 5 && hi - lo <= 1));
        let bluff_ok = v_f3b >= 0.52
            && !matches!(v_arch, Archetype::NoCodeManiac)
            && !(v_arch == Archetype::NoCodeStation && !v_is_atm)
            && !(callers_already >= 1 && (any_station || any_maniac))
            && is_suited_3bet_bluff
            && pct >= if v_f3b >= 0.64 && in_pos { 0.50 } else { 0.58 }
            && pct < (1.0 - val_3bet_top);

        let bluff_prob = if v_f3b >= 0.64 && in_pos {
            ((v_f3b - 0.44) * 1.55).clamp(0.18, 0.65)
        } else {
            ((v_f3b - 0.45) * 1.45).clamp(0.12, 0.52)
        };
        let want_exploit_bluff = bluff_ok && rng.gen::<f64>() < bluff_prob;

        if pct >= (1.0 - val_3bet_top) || want_exploit_bluff {
            let mult = if matches!(v_arch, Archetype::NoCodeStation) && !want_exploit_bluff {
                3.5
            } else if callers_already >= 1 {
                if in_pos { 3.9 } else { 4.4 }
            } else if in_pos {
                3.0
            } else {
                3.7
            };
            let raise_to = ((current_bet as f64) * mult).round() as i64;
            return DecisionOutput {
                action: ChosenAction::Raise(raise_to),
                ev_chips: pot * 0.48,
                equity: pct,
                reason: format!(
                    "v7_pf_3bet(v={},pct={:.2},bluff={},wide={},sz={})",
                    v_arch.label(),
                    pct,
                    want_exploit_bluff,
                    v_wide_shark,
                    raise_to
                ),
            };
        }

        let pot_odds = (to_call as f64) / (pot + to_call as f64);
        let mut call_top = match v_arch {
            Archetype::NoCodeRock => 0.15,
            Archetype::NoCodeManiac => 0.48,
            Archetype::NoCodeStation => {
                if v_is_atm {
                    0.36
                } else {
                    0.42
                }
            }
            _ => (v_pfr * 1.52).clamp(0.22, 0.46),
        };
        if ctx.hero_pos == Position::Bb && to_call_bb <= 4.0 {
            call_top += 0.22;
        } else if in_pos && to_call_bb <= 4.2 {
            call_top += 0.13;
        }
        if to_call_bb > 4.5 && v_arch != Archetype::NoCodeManiac {
            call_top *= (4.0 / to_call_bb).clamp(0.40, 1.0);
        }

        // 0%-rake deep-stack implied-odds calling:
        // Only widen K/Qxs & SC beyond V5 when genuinely deep (>=120 BB) AND vs non-tight opener / multiway!
        let implied_mult = if v_is_atm || any_station { 10.0 } else { 12.0 };
        let set_mine_ok =
            is_pair && eff_stack >= (to_call as f64) * implied_mult && to_call_bb <= 7.0;
        let base_suited_implied = in_pos
            && is_suited
            && to_call_bb <= 4.5
            && (hi == 12 || (hi - lo <= 2 && lo >= 2))
            && eff_stack >= (to_call as f64) * (implied_mult + 1.5);
        let deep_suited_implied = eff_bb >= 120.0
            && is_suited
            && to_call_bb <= 3.5
            && (v_pfr >= 0.19 || callers_already >= 1 || to_call_bb <= 2.3)
            && (in_pos || ctx.hero_pos == Position::Bb)
            && (hi == 12
                || (hi == 11 && in_pos && lo >= 5)
                || (hi == 10 && in_pos && lo >= 6)
                || (hi - lo <= 2 && lo >= 3));
        let suited_implied_ok = base_suited_implied || deep_suited_implied;

        if pct >= (1.0 - call_top.clamp(0.06, 0.72)) || set_mine_ok || suited_implied_ok {
            return DecisionOutput {
                action: ChosenAction::Call,
                ev_chips: pot * (0.5 - pot_odds).max(0.05),
                equity: pct,
                reason: format!(
                    "v7_pf_call_open(v={},pct={:.2},top={:.2},setm={},simp={})",
                    v_arch.label(),
                    pct,
                    call_top,
                    set_mine_ok,
                    suited_implied_ok
                ),
            };
        }

        return DecisionOutput {
            action: ChosenAction::Fold,
            ev_chips: 0.0,
            equity: pct,
            reason: format!("v7_pf_fold_open(v={},pct={:.2})", v_arch.label(), pct),
        };
    }

    // =========================================================================
    // CASE 4: FACING 3-BET / 4-BET / 5-BET+ — Deep-Stack Multi-Raise Discipline!
    // =========================================================================
    let commit_thresh = (current_bet / 2).max(ctx.big_blind);
    let mut committed_refs: Vec<&RangeBelief> = ctx
        .villains
        .iter()
        .filter(|v| v.is_aggressor || v.bet_street >= commit_thresh)
        .map(|v| v.range)
        .collect();
    if committed_refs.is_empty() {
        if let Some(a) = aggressor {
            committed_refs.push(a.range);
        }
    }

    let eq_rep = compute_equity(ctx.hole, &[], &committed_refs, ctx.seed);
    let eq = eq_rep.equity_vs_range;
    let pot_odds = (to_call as f64) / (pot + to_call as f64);

    let v_arch = aggressor
        .map(|v| v.model.archetype)
        .unwrap_or(Archetype::NoCodeTag);
    let in_pos = aggressor
        .map(|v| ctx.hero_pos.postflop_order() > v.pos.postflop_order())
        .unwrap_or(false);
    let is_aa_kk = is_pair && hi >= 11; // AA or KK

    let is_all_in_call = to_call >= ctx.hero_stack
        || aggressor.map(|v| v.stack <= ctx.big_blind).unwrap_or(false);
    let real = if is_all_in_call {
        if to_call_bb >= 80.0 && v_arch != Archetype::NoCodeManiac {
            0.88
        } else if to_call_bb >= 50.0 && v_arch != Archetype::NoCodeManiac {
            0.93
        } else {
            1.0
        }
    } else if in_pos {
        1.00
    } else {
        0.90
    };

    let bp_call_bonus = if let Some(ref bp) = models.preflop {
        let spot = if ctx.preflop_raises <= 2 {
            PreflopSpot::Vs3Bet {
                in_pos,
                short_stack,
            }
        } else {
            PreflopSpot::Vs4Bet { short_stack }
        };
        let pr = bp.lookup(spot, c169);
        let cont = (pr[1] + pr[2] + pr[3]) as f64;
        if all_sharks && !is_all_in_call {
            ((cont - 0.5) * 0.10 * p.pf_blueprint_weight) * (to_call as f64)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let mut implied_pf = 0.0f64;
    if !is_all_in_call && to_call_bb <= 12.0 && eff_bb >= 40.0 {
        if matches!(v_arch, Archetype::NoCodeManiac | Archetype::NoCodeStation) && pct >= 0.72 {
            implied_pf = (to_call as f64) * 0.22;
        } else if is_pair && eff_stack >= (to_call as f64) * 14.0 {
            implied_pf = (to_call as f64) * 0.20;
        }
    }

    let ev_call = (eq * real) * (pot + to_call as f64) - (to_call as f64) + implied_pf + bp_call_bonus;

    // Hard sanity guard: never call a 90+ BB cold shove from non-maniac without true top-tier equity
    let deep_jam_block = is_all_in_call
        && to_call_bb >= 90.0
        && v_arch != Archetype::NoCodeManiac
        && pot_odds > 0.36
        && pct_bp_top < 0.945;

    let mut best_action = ChosenAction::Fold;
    let mut best_ev = 0.0f64;
    let mut best_reason = format!("v7_pf_big_fold(eq={:.2},po={:.2})", eq, pot_odds);

    if ev_call > best_ev && !deep_jam_block {
        best_ev = ev_call;
        best_action = ChosenAction::Call;
        best_reason = format!("v7_pf_big_call(eq={:.2},po={:.2},ev={:.0})", eq, pot_odds, ev_call);
    }

    // FIX `866ec5cc` (AKo 7-bet shove for 331 BB!):
    // When facing a 4-bet+ (`preflop_raises >= 3`) deep (>110 BB) vs non-maniac, ONLY AA/KK may jam/5-bet+!
    let deep_5bet_plus_cap =
        ctx.preflop_raises >= 3 && eff_bb > 110.0 && v_arch != Archetype::NoCodeManiac;
    let is_premium_value = if deep_5bet_plus_cap {
        is_aa_kk
    } else {
        pct_bp_top >= 0.962
            || (v_arch == Archetype::NoCodeManiac && pct >= 0.87)
            || (eff_bb <= 45.0 && pct >= 0.91)
    };

    let agg_3bets_wide = aggressor
        .map(|v| v.model.three_bet >= 0.115 || v.model.fold_to_3bet >= 0.56)
        .unwrap_or(false);
    let bp_4bet_bluff = if let Some(ref bp) = models.preflop {
        ctx.preflop_raises == 2
            && !is_all_in_call
            && eff_bb >= 70.0
            && all_sharks
            && agg_3bets_wide
            && is_suited
            && hi == 12
            && lo <= 4
            && bp.lookup(
                PreflopSpot::Vs3Bet {
                    in_pos,
                    short_stack,
                },
                c169,
            )[2] >= 0.22
            && rng.gen::<f64>() < 0.35
    } else {
        false
    };

    if is_premium_value || bp_4bet_bluff {
        if let Some((mn, mx)) = ctx.legal.raise_bounds {
            // Collapse estimated fold equity sharply with preflop raise depth!
            let raise_depth_scale = match ctx.preflop_raises {
                0..=2 => 0.65,
                3 => 0.25,
                _ => 0.08,
            };
            let v_f4b = aggressor
                .map(|v| (v.model.fold_to_3bet * raise_depth_scale).clamp(0.03, 0.58))
                .unwrap_or(0.28 * raise_depth_scale / 0.65);
            let four_bet_to = ((current_bet as f64) * 2.35).round() as i64;
            // Don't auto-jam non-AA/KK at >150 BB when a clean 2.35x 4-bet is available
            let allow_jam = is_aa_kk || eff_bb <= 125.0 || v_arch == Archetype::NoCodeManiac;
            let target = if !bp_4bet_bluff
                && allow_jam
                && (four_bet_to >= (mx as f64 * 0.65) as i64 || eff_bb <= 55.0)
            {
                mx
            } else {
                four_bet_to.clamp(mn, mx)
            };
            let invest = (target - ctx.hero_bet_street).max(1) as f64;
            let eq_called = eq_rep.equity_when_called(v_f4b);
            let ev_raise = v_f4b * pot
                + (1.0 - v_f4b)
                    * (eq_called * (pot + invest + (target - current_bet).max(0) as f64) - invest);
            if ev_raise > best_ev || bp_4bet_bluff {
                best_ev = ev_raise;
                best_action = if target >= mx && ctx.legal.all_in_amount.is_some() {
                    ChosenAction::AllIn
                } else {
                    ChosenAction::Raise(target)
                };
                best_reason = format!(
                    "v7_pf_4bet(r={},eq={:.2},bluff={},to={})",
                    ctx.preflop_raises, eq, bp_4bet_bluff, target
                );
            }
        } else if ctx.legal.all_in_amount.is_some() && eq >= 0.55 && (!deep_5bet_plus_cap || is_aa_kk) {
            best_action = ChosenAction::AllIn;
            best_ev = ev_call + pot * 0.15;
            best_reason = format!("v7_pf_allin(eq={:.2})", eq);
        }
    }

    DecisionOutput {
        action: best_action,
        ev_chips: best_ev,
        equity: eq,
        reason: best_reason,
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum PostflopRegime {
    AtmSledgehammer,
    SharkSizingCliff,
    Standard,
}

fn detect_regime_v7(ctx: &DecisionContext<'_>) -> PostflopRegime {
    if ctx.villains.is_empty() {
        return PostflopRegime::Standard;
    }
    let all_atm = ctx.villains.iter().all(|v| {
        v.model.is_no_code_atm
            || (matches!(
                v.model.archetype,
                Archetype::NoCodeStation | Archetype::SelfHostedFish
            ) && v.model.fold_to_river_bet <= 0.18)
    });
    if all_atm {
        return PostflopRegime::AtmSledgehammer;
    }
    if ctx.villains.len() == 1 && ctx.villains[0].model.has_sizing_cliff() {
        return PostflopRegime::SharkSizingCliff;
    }
    PostflopRegime::Standard
}

fn decide_postflop_v7(ctx: &DecisionContext<'_>, _models: &V4Models) -> DecisionOutput {
    let regime = detect_regime_v7(ctx);
    let tex = BoardTexture::analyze(ctx.board);
    let feats = HandFeatures::analyze(ctx.hole, ctx.board, &tex);
    let tier = classify_hand_strength_v7(ctx.hole, ctx.board, &feats, &tex);

    // V7 Heads-Up River DCFR Solver with ATM overbet fold-curve scaling + non-nut overbet guard!
    if ctx.cfr_iters > 0 && ctx.villains.len() == 1 && ctx.street == Street::River {
        let v = &ctx.villains[0];
        let hero_is_ip = ctx.hero_pos.postflop_order() > v.pos.postflop_order();
        let fallback_hr = RangeBelief::uniform();
        let hr = ctx.hero_range.unwrap_or(&fallback_hr);
        if let Some(cfr_dec) = crate::cfr::solve_hu_subgame_cfr_v7(
            ctx.street,
            ctx.hole,
            ctx.board,
            ctx.pot,
            ctx.hero_stack,
            v.stack,
            ctx.hero_bet_street,
            v.bet_street,
            hero_is_ip,
            hr,
            v.range,
            &v.model,
            &ctx.legal,
            ctx.cfr_iters,
            ctx.seed,
        ) {
            let pot = ctx.pot.max(1) as f64;
            let eff_rem = ctx.hero_stack.min(v.stack + ctx.legal.to_call()).max(0) as f64;
            let eff_spr = eff_rem / pot;
            let proposed_invest = match cfr_dec.action {
                ChosenAction::AllIn => ctx.hero_stack as f64,
                ChosenAction::Raise(t) => (t - ctx.hero_bet_street).max(0) as f64,
                _ => 0.0,
            };
            // Guard against `Qd6c` 5.5x pot river open-shoves with medium/weak pairs or deep non-ATM 1-pair!
            let is_short_atm_tptk = tier.is_strong_one_pair()
                && regime == PostflopRegime::AtmSledgehammer
                && eff_rem <= (ctx.big_blind.max(1) as f64) * 150.0
                && proposed_invest <= pot * 2.55;
            let spewy_non_nut_overbet = !tier.is_nut_value()
                && !is_short_atm_tptk
                && eff_spr > 1.6
                && proposed_invest > pot * 1.35
                && matches!(cfr_dec.action, ChosenAction::AllIn | ChosenAction::Raise(_));
            // Also block DCFR hero-calling massive river raises/jams with medium/weak pairs or air vs non-maniac!
            let spewy_river_call = matches!(cfr_dec.action, ChosenAction::Call)
                && ctx.street_raises >= 2
                && !tier.is_nut_value()
                && !tier.is_strong_one_pair()
                && ctx.legal.to_call() as f64 > pot * 0.70
                && v.model.archetype != Archetype::NoCodeManiac;

            if !spewy_non_nut_overbet && !spewy_river_call {
                return DecisionOutput {
                    action: cfr_dec.action,
                    ev_chips: cfr_dec.ev_chips,
                    equity: cfr_dec.equity,
                    reason: format!(
                        "v7_cfr_r(a={:.2},{},{:.1}ms)",
                        cfr_dec.lock_alpha, cfr_dec.strategy_summary, cfr_dec.solve_ms
                    ),
                };
            }
        }
    }

    decide_postflop_v7_ev(ctx, regime, &tex, &feats, tier)
}

fn decide_postflop_v7_ev(
    ctx: &DecisionContext<'_>,
    regime: PostflopRegime,
    tex: &BoardTexture,
    feats: &HandFeatures,
    tier: HandStrengthTier,
) -> DecisionOutput {
    let v_refs: Vec<&RangeBelief> = ctx.villains.iter().map(|v| v.range).collect();
    let report = compute_equity(ctx.hole, ctx.board, &v_refs, ctx.seed);

    let pot = ctx.pot.max(1) as f64;
    let to_call = ctx.legal.to_call();
    let to_call_f = to_call as f64;
    let bb = ctx.big_blind.max(1) as f64;
    let n_villains = ctx.villains.len().max(1);

    let max_v_rem = ctx
        .villains
        .iter()
        .map(|v| v.stack)
        .max()
        .unwrap_or(ctx.hero_stack);
    let eff_rem = ctx.hero_stack.min(max_v_rem).max(0) as f64;
    let spr = eff_rem / pot;

    let hero_ip = ctx
        .villains
        .iter()
        .all(|v| ctx.hero_pos.postflop_order() > v.pos.postflop_order());
    let streets_left: f64 = match ctx.street {
        Street::Flop => 3.0,
        Street::Turn => 2.0,
        Street::River => 1.0,
        Street::Preflop => 4.0,
    };

    // FIX `0bd959ff`: Stack-weighted station detection!
    // Never treat a pot with a 5,000-chip shark + 900-chip fish as a calling-station farm!
    let mut total_v_eff = 0.0f64;
    let mut atm_v_eff = 0.0f64;
    let mut any_station = false;
    let mut all_stations = !ctx.villains.is_empty();
    let mut any_loose_fish = false;
    let mut any_maniac = false;
    let mut all_rocks = !ctx.villains.is_empty();

    for v in &ctx.villains {
        let v_eff = (v.stack.min(ctx.hero_stack).max(1)) as f64;
        total_v_eff += v_eff;
        let is_st = v.model.is_no_code_atm
            || matches!(
                v.model.archetype,
                Archetype::NoCodeStation | Archetype::SelfHostedFish
            );
        if is_st {
            any_station = true;
            atm_v_eff += v_eff;
        } else {
            all_stations = false;
        }
        if matches!(
            v.model.archetype,
            Archetype::NoCodeStation | Archetype::SelfHostedFish
        ) && v.model.vpip >= 0.44
        {
            any_loose_fish = true;
        }
        if v.model.archetype == Archetype::NoCodeManiac {
            any_maniac = true;
        }
        if v.model.archetype != Archetype::NoCodeRock {
            all_rocks = false;
        }
    }
    let atm_stack_weight = if total_v_eff > 0.0 {
        atm_v_eff / total_v_eff
    } else {
        0.0
    };
    let effective_station =
        all_stations || (n_villains == 1 && any_station) || atm_stack_weight >= 0.55;

    let max_quantal_temp = if regime == PostflopRegime::AtmSledgehammer {
        0.0
    } else {
        ctx.villains
            .iter()
            .map(|v| v.model.quantal_temp)
            .fold(0.0f64, f64::max)
    };

    let is_nut_value = tier.is_nut_value();
    let is_strong_one_pair = tier.is_strong_one_pair();
    let is_strong_made = is_nut_value || is_strong_one_pair;
    let is_weak_or_med_pair = tier.is_medium_or_weak_pair();
    // Against <=150 BB no_code ATMs/stations on non-paired clean boards, TPTK/Overpairs print massive fat value!
    // Against sharks OR deep >150 BB stacks (240-500 BB), StrongOnePair stays strictly capped <=0.90x!
    let atm_one_pair_fat_ok = is_strong_one_pair
        && (effective_station || any_maniac)
        && eff_rem <= bb * 150.0
        && !tex.is_paired;
    let can_overbet_value = is_nut_value || atm_one_pair_fat_ok;

    let has_real_draw = ctx.street != Street::River
        && (feats.has_flush_draw || feats.has_oesd || feats.has_combo_draw);
    let is_pure_air = tier <= HandStrengthTier::Air && !has_real_draw && report.equity_vs_range < 0.34;

    let mut candidates: Vec<(ChosenAction, f64, String)> = Vec::with_capacity(14);

    if to_call > 0 && ctx.legal.can_fold {
        candidates.push((ChosenAction::Fold, 0.0, "v7_fold".into()));
    }

    if ctx.legal.can_check {
        let ev_check = evaluate_check_ev_v7(
            ctx,
            tex,
            feats,
            &report,
            pot,
            eff_rem,
            hero_ip,
            any_maniac,
            regime,
        );
        candidates.push((
            ChosenAction::Check,
            ev_check,
            format!("v7_check(ev={:.0},eq={:.2})", ev_check, report.equity_vs_range),
        ));
    }

    if to_call > 0 && ctx.legal.call_amount.is_some() {
        let ev_call = evaluate_call_ev_v7(
            ctx,
            tex,
            feats,
            tier,
            &report,
            pot,
            to_call_f,
            eff_rem,
            hero_ip,
            any_maniac,
        );
        candidates.push((
            ChosenAction::Call,
            ev_call,
            format!("v7_call(ev={:.0},eq={:.2})", ev_call, report.equity_vs_range),
        ));
    }

    let forbid_atm_bluff = regime == PostflopRegime::AtmSledgehammer
        && is_pure_air
        && (ctx.street != Street::Flop
            || ctx.villains.iter().all(|v| v.model.fold_to_cbet < 0.34));

    // FIX `08d50dcd` & `-69k` postflop fold bleed:
    // Gate raising when facing a bet (`to_call > 0`) strictly on hand tier + `street_raises`!
    let allow_raise_facing_bet = if to_call == 0 {
        true
    } else if ctx.street_raises >= 2 {
        // Facing a postflop raise/3-bet/4-bet: ONLY true `NutValue+` (or pot-committed StrongOnePair / vs Maniac) may re-raise!
        is_nut_value
            || (is_strong_one_pair && (spr <= 1.8 || any_maniac) && report.equity_vs_top_half >= 0.70)
    } else {
        // Facing first bet on street (`street_raises <= 1`):
        // Never value-raise medium/underpairs (`TT on A65`, `JJ on K87`, `KT on T82`, `77 on 8-4-4`) vs non-maniacs!
        if is_nut_value {
            true
        } else if is_strong_one_pair {
            report.equity_vs_top_half >= 0.68 || (any_maniac && report.equity_vs_range >= 0.65)
        } else if is_weak_or_med_pair || tier == HandStrengthTier::BoardOnly {
            (any_maniac && report.equity_vs_range >= 0.68)
                || (has_real_draw && !effective_station && ctx.street != Street::River && feats.draw_outs >= 8)
        } else {
            has_real_draw && !effective_station && ctx.street != Street::River && feats.draw_outs >= 8
        }
    };

    if !forbid_atm_bluff && allow_raise_facing_bet {
        if let Some((min_to, max_to)) = ctx.legal.raise_bounds {
            let mut target_totals: Vec<i64> = Vec::with_capacity(12);

            if to_call == 0 {
                let mut fracs: Vec<f64> = match regime {
                    PostflopRegime::SharkSizingCliff => {
                        let mut v = vec![0.52, 0.82, 0.93];
                        if is_nut_value && report.equity_vs_top_half >= 0.76 {
                            v.push(1.40);
                            if report.equity_vs_top_quarter >= 0.82 {
                                v.push(2.00);
                            }
                        }
                        v
                    }
                    PostflopRegime::AtmSledgehammer => {
                        if is_nut_value {
                            // TRUE NutValue (TwoPair+/Sets/Trips/Straights/Flushes/FH) full sledgehammer vs ATMs!
                            let mut v = vec![0.65, 1.10, 1.65, 2.40];
                            if report.equity_vs_top_half >= 0.80 {
                                v.push(3.25);
                            }
                            if report.equity_vs_top_quarter >= 0.84 {
                                v.push(4.25);
                            }
                            v
                        } else if atm_one_pair_fat_ok {
                            // <=150 BB ATM Overpair/TPTK: print fat value against 0%-fold 100BB calling stations!
                            let mut v = vec![0.65, 1.10, 1.65, 2.40];
                            if report.equity_vs_top_half >= 0.82 {
                                v.push(3.25);
                            }
                            v
                        } else if is_strong_one_pair {
                            // Deep (>150 BB) or paired-board StrongOnePair: disciplined <=0.90x (fixes 2cd6aa9e/8fc9de4b!)
                            if ctx.street == Street::River {
                                vec![0.45, 0.68, 0.85]
                            } else {
                                vec![0.50, 0.72, 0.90]
                            }
                        } else if is_weak_or_med_pair {
                            // Thin disciplined value only (never overbets/jams, full 0.80x pot value!)
                            vec![0.35, 0.55, 0.80]
                        } else {
                            vec![0.33, 0.55, 0.80]
                        }
                    }
                    PostflopRegime::Standard => {
                        let mut v = if is_strong_one_pair {
                            // Strong one-pair capped cleanly at <=1.05x pot (no deep 1.5x-4x 1-pair overbet spew!)
                            vec![0.33, 0.55, 0.78, 1.05]
                        } else if is_weak_or_med_pair {
                            vec![0.30, 0.55, 0.80]
                        } else {
                            vec![0.30, 0.50, 0.75, 1.05]
                        };
                        if ctx.street == Street::Flop
                            && !effective_station
                            && n_villains == 1
                            && ctx.hero_was_aggressor_prev_street
                            && tex.connected_score <= 0.25
                        {
                            v.push(0.25);
                        }
                        // Massive overbets (>=1.50x) unlocked by TRUE `is_nut_value`, or <=150 BB station/maniac TPTK!
                        if can_overbet_value
                            && (any_station
                                || report.equity_vs_top_half >= 0.78
                                || (any_maniac && report.equity_vs_top_half >= 0.72))
                        {
                            v.push(1.50);
                            if any_station || report.equity_vs_top_half >= 0.80 {
                                v.push(2.20);
                            }
                            if (effective_station || any_maniac)
                                && report.equity_vs_top_half >= 0.82
                                && (is_nut_value || ctx.street != Street::Flop)
                            {
                                v.push(3.00);
                            }
                            if all_stations
                                && is_nut_value
                                && report.equity_vs_top_quarter >= 0.85
                            {
                                v.push(4.00);
                            }
                        }
                        v
                    }
                };

                // Geometric sizing gated on `can_overbet_value` (or low SPR <= 2.0 with StrongOnePair)
                if (can_overbet_value || (is_strong_one_pair && spr <= 2.0))
                    && spr > 0.4
                    && spr < 6.0
                    && (regime != PostflopRegime::SharkSizingCliff || is_nut_value)
                {
                    let geom = ((1.0 + 2.0 * spr).powf(1.0 / streets_left) - 1.0) / 2.0;
                    let geom_cap = if can_overbet_value { 2.5 } else { 0.95 };
                    if geom >= 0.28 && geom <= geom_cap {
                        fracs.push(geom);
                    }
                }

                for f in fracs {
                    let amt = (ctx.hero_bet_street as f64 + f * pot).round() as i64;
                    target_totals.push(amt.clamp(min_to, max_to));
                }

                // Jam eligibility:
                // - Flop jams capped at SPR <= 3.2 (or <= 5.0 against pure 100BB ATMs) — stops 10x flop shoves into sharks!
                // - Deep (>150 BB) & shark jams require TRUE `is_nut_value`!
                let flop_jam_cap = if all_stations && eff_rem <= bb * 150.0 {
                    5.0
                } else if tier == HandStrengthTier::Monster && n_villains == 1 && all_stations {
                    4.2
                } else {
                    3.2
                };
                let max_jam_spr = if ctx.street == Street::Flop {
                    flop_jam_cap
                } else {
                    6.8
                };
                let station_jam_ok = can_overbet_value
                    && spr <= max_jam_spr
                    && (((effective_station || any_maniac)
                        && report.equity_vs_top_quarter >= 0.83
                        && spr <= 4.8)
                        || (all_stations
                            && ((ctx.street != Street::Flop && report.equity_vs_top_quarter >= 0.84)
                                || report.equity_vs_top_quarter >= 0.88)));
                let normal_jam_ok = (can_overbet_value && spr <= 2.4)
                    || (is_strong_one_pair && spr <= 1.35 && report.equity_vs_range >= 0.68)
                    || (any_loose_fish && !is_weak_or_med_pair && eff_rem <= bb * 150.0 && spr <= 2.2 && report.equity_vs_range >= 0.64)
                    || (has_real_draw && !effective_station && spr <= 1.6 && report.equity_vs_range >= 0.55);
                if normal_jam_ok || station_jam_ok {
                    target_totals.push(max_to);
                }
            } else {
                // Raising a bet (`to_call > 0`): already filtered by `allow_raise_facing_bet`!
                let cur_bet = (ctx.hero_bet_street + to_call) as f64;
                let pot_after_call = pot + to_call_f;
                target_totals.push(((cur_bet * 2.4).round() as i64).clamp(min_to, max_to));
                target_totals.push(((cur_bet + pot_after_call * 0.70).round() as i64).clamp(min_to, max_to));
                if can_overbet_value && (report.equity_vs_top_half >= 0.74 || effective_station || any_maniac) {
                    target_totals
                        .push(((cur_bet + pot_after_call * 1.25).round() as i64).clamp(min_to, max_to));
                }
                if can_overbet_value
                    && (all_stations || (effective_station && any_maniac))
                    && report.equity_vs_top_half >= 0.80
                {
                    target_totals
                        .push(((cur_bet + pot_after_call * 2.10).round() as i64).clamp(min_to, max_to));
                }
                let flop_raise_jam_cap = if all_stations && eff_rem <= bb * 150.0 {
                    5.0
                } else if tier == HandStrengthTier::Monster && all_stations {
                    4.0
                } else {
                    3.0
                };
                let raise_jam_ok = (can_overbet_value
                    && (spr <= 2.6
                        || (report.equity_vs_top_quarter >= 0.80
                            && (ctx.street != Street::Flop || spr <= flop_raise_jam_cap))))
                    || (is_strong_one_pair && spr <= 1.5 && report.equity_vs_top_half >= 0.72);
                if raise_jam_ok {
                    target_totals.push(max_to);
                }
            }

            target_totals.sort_unstable();
            let mut dedup: Vec<i64> = Vec::with_capacity(target_totals.len());
            for t in target_totals {
                if let Some(&last) = dedup.last() {
                    if (t - last) as f64 <= (last.max(1) as f64 * 0.12).max(bb) && t != max_to {
                        continue;
                    }
                }
                dedup.push(t);
            }

            for target in dedup {
                let invest = (target - ctx.hero_bet_street).max(1) as f64;
                let ev_bet = evaluate_bet_raise_ev_v7(
                    ctx,
                    tex,
                    feats,
                    tier,
                    &report,
                    pot,
                    to_call_f,
                    invest,
                    eff_rem,
                    hero_ip,
                    n_villains,
                    all_rocks,
                    any_maniac,
                    effective_station,
                    regime,
                    any_loose_fish,
                );
                let act = if target >= max_to && ctx.legal.all_in_amount.is_some() {
                    ChosenAction::AllIn
                } else {
                    ChosenAction::Raise(target)
                };
                let pf = invest / pot;
                let tag = match regime {
                    PostflopRegime::AtmSledgehammer => "atm",
                    PostflopRegime::SharkSizingCliff => "clf",
                    PostflopRegime::Standard => "std",
                };
                candidates.push((
                    act,
                    ev_bet,
                    format!("v7_{}_{:.2}p(to={},ev={:.0})", tag, pf, target, ev_bet),
                ));
            }
        } else if let Some(ai_amt) = ctx.legal.all_in_amount {
            let allow_ai_only = is_nut_value || (is_strong_made && spr <= 1.8) || to_call == 0;
            if allow_ai_only {
                let invest = (ai_amt - ctx.hero_bet_street).max(ctx.hero_stack).max(1) as f64;
                let ev_ai = evaluate_bet_raise_ev_v7(
                    ctx,
                    tex,
                    feats,
                    tier,
                    &report,
                    pot,
                    to_call_f,
                    invest,
                    eff_rem,
                    hero_ip,
                    n_villains,
                    all_rocks,
                    any_maniac,
                    effective_station,
                    regime,
                    any_loose_fish,
                );
                candidates.push((ChosenAction::AllIn, ev_ai, format!("v7_ai(ev={:.0})", ev_ai)));
            }
        }
    }

    if candidates.is_empty() {
        return DecisionOutput {
            action: if ctx.legal.can_check {
                ChosenAction::Check
            } else {
                ChosenAction::Fold
            },
            ev_chips: 0.0,
            equity: report.equity_vs_range,
            reason: "v7_fallback".into(),
        };
    }

    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let best_ev = candidates[0].1;

    if max_quantal_temp <= 0.04 || candidates.len() == 1 {
        let (act, ev, reason) = candidates[0].clone();
        return DecisionOutput {
            action: act,
            ev_chips: ev,
            equity: report.equity_vs_range,
            reason,
        };
    }

    let tau = (max_quantal_temp * pot * 0.24).max(bb * 0.5);
    let max_gap = pot * 0.06;
    let eligible: Vec<&(ChosenAction, f64, String)> = candidates
        .iter()
        .filter(|c| best_ev - c.1 <= max_gap && (best_ev < 0.0 || c.1 >= 0.0))
        .take(3)
        .collect();

    if eligible.len() <= 1 {
        let (act, ev, reason) = candidates[0].clone();
        return DecisionOutput {
            action: act,
            ev_chips: ev,
            equity: report.equity_vs_range,
            reason,
        };
    }

    let mut weights = Vec::with_capacity(eligible.len());
    let mut w_sum = 0.0f64;
    for c in &eligible {
        let w = ((c.1 - best_ev) / tau).exp();
        weights.push(w);
        w_sum += w;
    }

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(ctx.seed ^ 0xDEAD_7777_1234_5678);
    let mut u = rng.gen::<f64>() * w_sum;
    for (i, c) in eligible.iter().enumerate() {
        u -= weights[i];
        if u <= 0.0 {
            return DecisionOutput {
                action: c.0.clone(),
                ev_chips: c.1,
                equity: report.equity_vs_range,
                reason: format!("v7_qr:{}", c.2),
            };
        }
    }

    let (act, ev, reason) = candidates[0].clone();
    DecisionOutput {
        action: act,
        ev_chips: ev,
        equity: report.equity_vs_range,
        reason,
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_check_ev_v7(
    ctx: &DecisionContext<'_>,
    tex: &BoardTexture,
    feats: &HandFeatures,
    report: &EquityReport,
    pot: f64,
    eff_rem: f64,
    hero_ip: bool,
    any_maniac: bool,
    regime: PostflopRegime,
) -> f64 {
    let eq = report.equity_vs_range;
    if hero_ip {
        let real = match ctx.street {
            Street::River => 1.0,
            Street::Turn => 0.96,
            _ => {
                if tex.connected_score > 0.45 && feats.category == Some(HandCategory::OnePair) {
                    0.89
                } else {
                    0.96
                }
            }
        };
        return eq * pot * real;
    }

    let mut p_all_check = 1.0f64;
    let mut weighted_bluff = 0.0f64;
    let mut stab_sum = 0.0f64;
    for v in &ctx.villains {
        let s = v.model.stab_vs_check.clamp(0.10, 0.85);
        p_all_check *= 1.0 - s;
        weighted_bluff += s * v.model.bluff_freq;
        stab_sum += s;
    }
    let p_stab = (1.0 - p_all_check).clamp(0.05, 0.88);
    let avg_stab_bluff = if stab_sum > 1e-6 {
        weighted_bluff / stab_sum
    } else {
        0.25
    };

    let free_card_pen = if ctx.street != Street::River
        && tex.connected_score > 0.40
        && feats.category == Some(HandCategory::OnePair)
    {
        0.90
    } else {
        0.97
    };
    let ev_checked_through = eq * pot * free_card_pen;

    let stab_sz = (pot * 0.65).min(eff_rem);
    if stab_sz < 1.0 {
        return eq * pot;
    }

    let eq_vs_stab = (avg_stab_bluff * eq.max(0.74)
        + (1.0 - avg_stab_bluff) * report.equity_vs_top_half)
        .clamp(0.02, 0.98);
    let ev_xc = (eq_vs_stab * (pot + 2.0 * stab_sz) - stab_sz).max(0.0);

    let mut ev_xr = 0.0f64;
    let xr_mult = if any_maniac {
        3.3
    } else if regime == PostflopRegime::SharkSizingCliff {
        2.3
    } else {
        2.6
    };
    let xr_invest = (stab_sz * xr_mult).min(eff_rem);
    if xr_invest > stab_sz * 1.3 && (report.equity_vs_top_half >= 0.74 || feats.has_combo_draw) {
        let p_v_fold_xr = (avg_stab_bluff * 0.75 + 0.14).clamp(0.12, 0.62);
        let eq_vs_xr_call = if any_maniac {
            0.65 * report.equity_vs_top_quarter + 0.35 * report.equity_vs_top_half
        } else {
            report.equity_vs_top_quarter
        };
        ev_xr = p_v_fold_xr * (pot + stab_sz)
            + (1.0 - p_v_fold_xr) * (eq_vs_xr_call * (pot + 2.0 * xr_invest) - xr_invest);
    }

    let ev_when_stabbed = ev_xc.max(ev_xr).max(0.0);
    (1.0 - p_stab) * ev_checked_through + p_stab * ev_when_stabbed
}

#[allow(clippy::too_many_arguments)]
fn evaluate_call_ev_v7(
    ctx: &DecisionContext<'_>,
    tex: &BoardTexture,
    feats: &HandFeatures,
    tier: HandStrengthTier,
    report: &EquityReport,
    pot: f64,
    to_call: f64,
    eff_rem: f64,
    hero_ip: bool,
    any_maniac: bool,
) -> f64 {
    let mut eq = report.equity_vs_range;
    let rem_after_call = (eff_rem - to_call).max(0.0);
    let pot_before = (pot - to_call).max(ctx.big_blind as f64);
    let faced_pf = to_call / pot_before;

    // Honest condensed-value equity haircut facing Turn/River raises (`street_raises >= 2`) or huge overbets
    // with <= StrongOnePair against non-maniacs!
    if !any_maniac && !tier.is_nut_value() {
        if ctx.street == Street::River && ctx.street_raises >= 2 {
            eq = (0.50 * eq + 0.50 * report.equity_vs_top_quarter).min(eq);
        } else if ctx.street == Street::Turn && ctx.street_raises >= 2 && faced_pf >= 0.75 {
            eq = (0.65 * eq + 0.35 * report.equity_vs_top_quarter).min(eq);
        } else if ctx.street == Street::River && faced_pf >= 1.50 && !tier.is_strong_one_pair() {
            eq = (0.68 * eq + 0.32 * report.equity_vs_top_quarter).min(eq);
        }
    }

    let is_all_in = rem_after_call <= (ctx.big_blind as f64);
    let real = if ctx.street == Street::River || is_all_in {
        1.0
    } else if hero_ip {
        1.02
    } else if eq < 0.45 {
        0.90
    } else {
        0.95
    };

    let mut ev = (eq * real).clamp(0.0, 0.99) * (pot + to_call) - to_call;

    if ctx.street != Street::River && rem_after_call > pot * 0.35 {
        let sticky_factor = ctx
            .villains
            .iter()
            .map(|v| (1.0 - v.model.fold_to_turn_bet).clamp(0.25, 0.92))
            .fold(0.0f64, f64::max);

        let turn_draw_scale = if ctx.street == Street::Turn { 0.48 } else { 1.0 };
        let paired_fd_scale = if tex.is_paired && !feats.has_nut_flush_draw {
            0.25
        } else {
            1.0
        };
        let draw_implied = if feats.has_nut_flush_draw || feats.has_combo_draw {
            0.20 * turn_draw_scale * sticky_factor * rem_after_call.min(pot * 1.6)
        } else if feats.has_flush_draw {
            0.12 * turn_draw_scale * paired_fd_scale * sticky_factor * rem_after_call.min(pot * 1.3)
        } else if feats.has_oesd {
            0.11 * turn_draw_scale * sticky_factor * rem_after_call.min(pot * 1.2)
        } else if tier.is_nut_value() {
            0.16 * sticky_factor * rem_after_call.min(pot * 1.4)
        } else {
            0.0
        };
        ev += draw_implied;

        if tier <= HandStrengthTier::Air
            && !feats.has_flush_draw
            && !feats.has_oesd
            && !feats.has_combo_draw
            && to_call > pot * 0.55
        {
            ev -= 0.14 * to_call;
        } else if tier.is_medium_or_weak_pair()
            && (tex.is_four_flush
                || tex.four_straight
                || to_call > pot * 0.65
                || (!feats.is_top_pair && to_call > pot * 0.50))
        {
            let oop_m = if hero_ip { 0.08 } else { 0.13 };
            ev -= oop_m * to_call;
        }
    }

    if ctx.street == Street::River && feats.blocks_nut_flush && eq >= 0.22 && ctx.street_raises <= 1 {
        let max_bluff = ctx
            .villains
            .iter()
            .map(|v| v.model.bluff_freq)
            .fold(0.0f64, f64::max);
        if max_bluff >= 0.30 {
            ev += 0.04 * (pot + to_call);
        }
    }

    ev
}

#[allow(clippy::too_many_arguments)]
fn evaluate_bet_raise_ev_v7(
    ctx: &DecisionContext<'_>,
    tex: &BoardTexture,
    feats: &HandFeatures,
    tier: HandStrengthTier,
    report: &EquityReport,
    pot: f64,
    to_call: f64,
    invest: f64,
    eff_rem: f64,
    hero_ip: bool,
    n_villains: usize,
    all_rocks: bool,
    any_maniac: bool,
    effective_station: bool,
    regime: PostflopRegime,
    any_loose_fish: bool,
) -> f64 {
    let is_nut_value = tier.is_nut_value();
    let is_strong_one_pair = tier.is_strong_one_pair();
    let is_weak_or_med_pair = tier.is_medium_or_weak_pair();
    let atm_one_pair_fat_ok = is_strong_one_pair
        && (effective_station || any_maniac)
        && eff_rem <= (ctx.big_blind.max(1) as f64) * 150.0
        && !tex.is_paired;
    let can_overbet_value = is_nut_value || atm_one_pair_fat_ok;

    let pot_frac = if to_call > 0.0 {
        ((invest - to_call).max(1.0) / (pot + to_call)).max(0.20)
    } else {
        (invest / pot).max(0.15)
    };

    let mut fe_shift = 0.0f64;
    if feats.blocks_nut_flush {
        fe_shift += 0.05;
    }
    if ctx.hero_was_aggressor_prev_street && to_call == 0.0 {
        fe_shift += 0.04;
    }
    if tex.connected_score <= 0.15 {
        fe_shift += 0.03;
    } else if tex.connected_score >= 0.65 {
        fe_shift -= 0.04;
    }
    if to_call > 0.0 {
        fe_shift -= match ctx.street {
            Street::Flop => 0.10,
            Street::Turn => 0.16,
            Street::River => 0.22,
            Street::Preflop => 0.08,
        };
    } else if pot >= (ctx.big_blind as f64) * 8.0 && regime != PostflopRegime::SharkSizingCliff {
        match ctx.street {
            Street::Turn => fe_shift -= 0.04,
            Street::River => fe_shift -= 0.07,
            _ => {}
        }
    }

    // FIX `08d50dcd`: Collapse fold equity sharply when re-raising into a 2-bet / 3-bet / 4-bet on this street!
    let multi_raise_fe_mult = if to_call > 0.0 {
        match ctx.street_raises {
            0 | 1 => 1.0,
            2 => 0.35,
            _ => 0.10,
        }
    } else {
        1.0
    };

    let mut p_all_fold = 1.0f64;
    let mut sum_fold = 0.0f64;
    let mut p_no_raise = 1.0f64;

    for v in &ctx.villains {
        let pot_bb = pot / (ctx.big_blind.max(1) as f64);
        let cliff_range_still_wide = ctx.street == Street::Flop || pot_bb <= 12.0;
        let raw_v5_f = v.model.fold_prob_to_bet_v5(ctx.street, pot_frac);
        let base_f = if regime == PostflopRegime::SharkSizingCliff && !cliff_range_still_wide {
            let std_f = v.model.fold_prob_to_bet(ctx.street, pot_frac);
            let w_cliff = ((28.0 - pot_bb) / 16.0).clamp(0.18, 0.70);
            raw_v5_f * w_cliff + std_f * (1.0 - w_cliff)
        } else {
            raw_v5_f
        };
        let adj_shift = fe_shift * (0.35 + 0.65 * v.model.sizing_elasticity);
        let upper_cap = if regime == PostflopRegime::SharkSizingCliff
            && cliff_range_still_wide
            && pot_frac >= 0.88
            && to_call == 0.0
        {
            0.82
        } else if regime == PostflopRegime::AtmSledgehammer && ctx.street == Street::River {
            0.16
        } else {
            0.72
        };
        let vf = ((base_f + adj_shift) * multi_raise_fe_mult).clamp(0.01, upper_cap);
        p_all_fold *= vf;
        sum_fold += vf;

        let vr = v.model.raise_prob_vs_bet(ctx.street, pot_frac);
        p_no_raise *= 1.0 - vr;
    }

    let avg_fold = sum_fold / (n_villains as f64);
    let p_not_fold = (1.0 - p_all_fold).clamp(0.08, 0.99);

    let is_all_in = invest >= eff_rem - (ctx.big_blind as f64) * 0.5;
    let p_raised = if is_all_in {
        0.0
    } else {
        (p_not_fold * (1.0 - p_no_raise)).min(p_not_fold * 0.45)
    };
    let p_called = (p_not_fold - p_raised).max(0.0);

    if ctx.street == Street::River && effective_station && report.equity_vs_range < 0.25 {
        p_all_fold *= if regime == PostflopRegime::AtmSledgehammer {
            0.25
        } else {
            0.45
        };
    }

    let mut eq_called = report.equity_when_called(avg_fold);
    // Honest calling-range tightening when betting/raising huge sizes!
    if pot_frac > 1.20 && !effective_station {
        let tighten = ((pot_frac - 1.20) * 0.24).clamp(0.0, 0.48);
        eq_called = eq_called * (1.0 - tighten) + (report.equity_vs_top_quarter * 0.85) * tighten;
    } else if pot_frac > 2.20 && effective_station && !can_overbet_value {
        let st_tighten = ((pot_frac - 2.20) * 0.18).clamp(0.0, 0.55);
        eq_called = eq_called * (1.0 - st_tighten) + report.equity_vs_top_quarter * st_tighten;
    }
    // Facing a raise/3-bet (`street_raises >= 2`), villain's continuing range is condensed top-quarter!
    if to_call > 0.0 && ctx.street_raises >= 2 && !any_maniac {
        eq_called = (0.45 * eq_called + 0.55 * report.equity_vs_top_quarter).min(eq_called);
    }

    if n_villains >= 2 {
        eq_called = (eq_called * (1.0 - 0.05 * ((n_villains - 1) as f64))).clamp(0.02, 0.98);
    }

    let villain_call_add = if to_call > 0.0 {
        (invest - to_call).max(0.0)
    } else {
        invest
    };
    let call_pot_mult = if n_villains >= 2 && effective_station {
        1.15
    } else {
        1.0
    };
    let final_pot_called = pot + invest + villain_call_add * call_pot_mult;

    let mut ev_called = eq_called * final_pot_called - invest;

    if ctx.street != Street::River {
        if eq_called >= 0.58 && tex.connected_score >= 0.30 {
            ev_called += 0.05 * tex.connected_score * pot;
        }
        if (feats.has_flush_draw || feats.has_oesd || feats.has_combo_draw) && !effective_station {
            let barrel_fe = if all_rocks { 0.12 } else { 0.06 };
            let pos_bonus = if hero_ip { 1.15 } else { 0.95 };
            ev_called += barrel_fe * pos_bonus * pot;
        }
        if eq_called >= 0.80 && is_nut_value && eff_rem > pot * 1.5 {
            ev_called += 0.04 * invest.min(pot * 1.5);
        }
    }

    let ev_vs_raise = if p_raised > 1e-6 {
        let eq_vs_raise = if any_maniac {
            0.62 * report.equity_vs_top_quarter + 0.38 * report.equity_vs_range
        } else {
            report.equity_vs_top_quarter
        };
        let extra_to_call = (invest * 1.6).min((eff_rem - invest).max(0.0));
        let pot_if_call_xr = final_pot_called + extra_to_call * 2.0;
        let continue_ev = eq_vs_raise * pot_if_call_xr - (invest + extra_to_call);
        let fold_ev = -invest;
        continue_ev.max(fold_ev)
    } else {
        0.0
    };

    let pot_bb_here = pot / (ctx.big_blind.max(1) as f64);
    let cliff_wide_here = ctx.street == Street::Flop || pot_bb_here <= 12.0;
    let is_valid_cliff_blast = regime == PostflopRegime::SharkSizingCliff
        && cliff_wide_here
        && to_call == 0.0
        && n_villains == 1
        && (0.88..=1.06).contains(&pot_frac)
        && ctx.villains[0].model.fold_vs_big_bet >= 0.44;

    let mut overbet_pen = 0.0f64;
    if pot_frac > 1.25 && (!can_overbet_value || eq_called < 0.74) {
        let blocker_disc = if ctx.street == Street::River
            && feats.blocks_nut_flush
            && pot_frac <= 1.65
            && !effective_station
        {
            0.40
        } else {
            1.0
        };
        overbet_pen = (pot_frac - 1.25) * 0.36 * pot * blocker_disc;
    }
    if is_strong_one_pair && !atm_one_pair_fat_ok && pot_frac > 1.20 && !is_valid_cliff_blast {
        overbet_pen += (pot_frac - 1.10) * 0.40 * pot;
    }
    let wp_cut = if any_loose_fish || any_maniac { 1.55 } else { 1.20 };
    if is_weak_or_med_pair && pot_frac > wp_cut && !is_valid_cliff_blast {
        overbet_pen += (pot_frac - (wp_cut - 0.10)) * 0.52 * pot;
    }

    let has_real_draw =
        ctx.street != Street::River && (feats.has_flush_draw || feats.has_oesd || feats.has_combo_draw);
    let is_air_bluff = (tier <= HandStrengthTier::Air || eq_called < 0.22)
        && !has_real_draw
        && report.equity_vs_range < 0.34;
    let is_mid_eq_raise_spew = to_call > 0.0
        && !has_real_draw
        && (eq_called < 0.42 || report.equity_vs_range < 0.44);

    let mut bluff_spew_pen = 0.0f64;
    if is_mid_eq_raise_spew {
        bluff_spew_pen += (0.30 + 0.20 * pot_frac.min(1.6)) * pot;
    } else if is_air_bluff && !is_valid_cliff_blast {
        if to_call > 0.0 {
            bluff_spew_pen += (0.28 + 0.20 * pot_frac.min(1.5)) * pot;
        } else if ctx.street == Street::River && pot_frac >= 0.60 {
            let good_blocker_bluff = feats.blocks_nut_flush
                && !effective_station
                && n_villains == 1
                && pot_frac <= 1.25;
            if !good_blocker_bluff {
                bluff_spew_pen += (0.26 + 0.24 * (pot_frac - 0.50).max(0.0)) * pot;
            }
        } else if ctx.street == Street::Turn && pot_frac >= 0.65 {
            if !(all_rocks && n_villains == 1 && pot_frac <= 0.85) {
                bluff_spew_pen += (0.20 + 0.18 * (pot_frac - 0.50).max(0.0)) * pot;
            }
        }
        if n_villains >= 2 && pot_frac >= 0.55 {
            bluff_spew_pen += 0.16 * pot;
        }
    } else if is_valid_cliff_blast && is_air_bluff {
        let blocker_relief = if feats.blocks_nut_flush || feats.overcards >= 1 || hero_ip {
            0.05
        } else {
            0.12
        };
        bluff_spew_pen += blocker_relief * pot;
    }

    p_all_fold * pot + p_called * ev_called + p_raised * ev_vs_raise - overbet_pen - bluff_spew_pen
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::Card;
    use crate::opponent::OpponentModel;
    use crate::protocol::{LegalActions, Position, Street};
    use crate::range::RangeBelief;
    use crate::solver::{StrategyVersion, VillainState};

    fn cards(text: &str) -> Vec<Card> {
        text.as_bytes()
            .chunks(2)
            .map(|chunk| Card::parse(std::str::from_utf8(chunk).unwrap()).unwrap())
            .collect()
    }

    fn atm_model() -> OpponentModel {
        let mut m = OpponentModel::infer(None, None);
        m.archetype = Archetype::NoCodeStation;
        m.is_no_code_atm = true;
        m.fold_to_cbet = 0.20;
        m.fold_to_turn_bet = 0.10;
        m.fold_to_river_bet = 0.04;
        m.fold_vs_big_bet = 0.14;
        m.vpip = 0.52;
        m.pfr = 0.14;
        m.bluff_freq = 0.12;
        m
    }

    fn shark_model() -> OpponentModel {
        let mut m = OpponentModel::infer(None, None);
        m.archetype = Archetype::ApexShark;
        m.is_no_code_atm = false;
        m.fold_to_3bet = 0.65;
        m.fold_to_cbet = 0.45;
        m.fold_to_turn_bet = 0.42;
        m.fold_to_river_bet = 0.44;
        m.fold_vs_big_bet = 0.65;
        m.vpip = 0.55;
        m.pfr = 0.24;
        m.bluff_freq = 0.20;
        m
    }

    #[test]
    fn taxonomy_fixes_paired_board_underpairs_and_separates_one_pair() {
        for (hole, board, expected) in [
            // Board two-pair only -> BoardOnly
            ("KsQh", "AcAd4s4c2d", HandStrengthTier::BoardOnly),
            // Underpair on paired board (`77` on `8-4-4`, `88` on `A-A-4-2`) -> MediumOnePair, NOT NutValue!
            ("7s7h", "8c4d4s", HandStrengthTier::MediumOnePair),
            ("8s8h", "AcAd4s2c", HandStrengthTier::MediumOnePair),
            // Overpair / TPTK -> StrongOnePair, NOT NutValue!
            ("AsAh", "Jc8d3s", HandStrengthTier::StrongOnePair),
            ("AsJd", "Jc8d3s", HandStrengthTier::StrongOnePair),
            // Board trips only -> BoardOnly
            ("KsQh", "AcAdAh4c", HandStrengthTier::BoardOnly),
            // True two pair on unpaired board -> NutValue!
            ("AsKh", "AcKd4s2c", HandStrengthTier::NutValue),
            // Set -> Monster!
            ("4s4h", "Ac4d2s", HandStrengthTier::Monster),
        ] {
            let h = cards(hole);
            let b = cards(board);
            let tex = BoardTexture::analyze(&b);
            let feats = HandFeatures::analyze([h[0], h[1]], &b, &tex);
            let tier = classify_hand_strength_v7([h[0], h[1]], &b, &feats, &tex);
            assert_eq!(tier, expected, "mismatch for {} on {}", hole, board);
        }
    }

    #[test]
    fn regression_2cd6aa9e_tptk_does_not_overbet_deep_vs_atm() {
        let board = cards("Jc8d3s");
        let hole = cards("AsJd");
        let range = RangeBelief::uniform();
        let ctx = DecisionContext {
            hand_id: "2cd6aa9e",
            street: Street::Flop,
            hole: [hole[0], hole[1]],
            board: &board,
            hero_pos: Position::Btn,
            hero_stack: 4800,
            hero_bet_street: 0,
            pot: 400,
            folded_bets: vec![],
            big_blind: 20,
            legal: LegalActions {
                can_fold: false,
                can_check: true,
                call_amount: None,
                raise_bounds: Some((20, 4800)),
                all_in_amount: Some(4800),
            },
            villains: vec![VillainState {
                seat: 1,
                stack: 4800,
                bet_street: 0,
                pos: Position::Bb,
                is_aggressor: false,
                model: atm_model(),
                range: &range,
            }],
            preflop_raises: 1,
            preflop_limpers: 0,
            street_raises: 0,
            hero_was_aggressor_prev_street: true,
            players_behind_to_act: 0,
            hero_range: None,
            strategy: StrategyVersion::V7Apex,
            cfr_iters: 160,
            seed: 42,
        };
        let dec = decide_v7(&ctx);
        match dec.action {
            ChosenAction::Raise(to) => {
                assert!(
                    to <= 400,
                    "V7 TPTK should NOT overbet >1.0x pot (got to={} into pot=400: {})",
                    to,
                    dec.reason
                );
            }
            ChosenAction::AllIn => panic!("V7 TPTK must NEVER jam 12x pot on flop! ({})", dec.reason),
            _ => {}
        }
    }

    #[test]
    fn regression_866ec5cc_ako_does_not_7bet_shove_331bb_deep() {
        let hole = cards("AsKd");
        let mut range = RangeBelief::uniform();
        let shark = shark_model();
        range.update_preflop(crate::range::ObservedAction::Raise, Position::Btn, 2, 45.0, &shark);
        let ctx = DecisionContext {
            hand_id: "866ec5cc",
            street: Street::Preflop,
            hole: [hole[0], hole[1]],
            board: &[],
            hero_pos: Position::Co,
            hero_stack: 5800,
            hero_bet_street: 800,
            pot: 2400,
            folded_bets: vec![],
            big_blind: 20,
            legal: LegalActions {
                can_fold: true,
                can_check: false,
                call_amount: Some(800),
                raise_bounds: Some((2400, 6600)),
                all_in_amount: Some(6600),
            },
            villains: vec![VillainState {
                seat: 1,
                stack: 5000,
                bet_street: 1600,
                pos: Position::Btn,
                is_aggressor: true,
                model: shark,
                range: &range,
            }],
            preflop_raises: 4,
            preflop_limpers: 0,
            street_raises: 4,
            hero_was_aggressor_prev_street: false,
            players_behind_to_act: 0,
            hero_range: None,
            strategy: StrategyVersion::V7Apex,
            cfr_iters: 160,
            seed: 77,
        };
        let dec = decide_v7(&ctx);
        assert!(
            !matches!(dec.action, ChosenAction::AllIn | ChosenAction::Raise(_)),
            "AKo facing 5-bet 330BB deep must NOT 6-bet/7-bet shove! Got {:?} ({})",
            dec.action,
            dec.reason
        );
    }

    #[test]
    fn regression_08d50dcd_flush_draw_does_not_5bet_flop_4bet() {
        let board = cards("Qd7d2c");
        let hole = cards("Kd8d");
        let range = RangeBelief::uniform();
        let ctx = DecisionContext {
            hand_id: "08d50dcd",
            street: Street::Flop,
            hole: [hole[0], hole[1]],
            board: &board,
            hero_pos: Position::Btn,
            hero_stack: 3800,
            hero_bet_street: 600,
            pot: 2200,
            folded_bets: vec![],
            big_blind: 20,
            legal: LegalActions {
                can_fold: true,
                can_check: false,
                call_amount: Some(800),
                raise_bounds: Some((2200, 4400)),
                all_in_amount: Some(4400),
            },
            villains: vec![VillainState {
                seat: 1,
                stack: 3600,
                bet_street: 1400,
                pos: Position::Sb,
                is_aggressor: true,
                model: shark_model(),
                range: &range,
            }],
            preflop_raises: 1,
            preflop_limpers: 0,
            street_raises: 3, // Facing flop 3-bet/4-bet!
            hero_was_aggressor_prev_street: true,
            players_behind_to_act: 0,
            hero_range: None,
            strategy: StrategyVersion::V7Apex,
            cfr_iters: 160,
            seed: 99,
        };
        let dec = decide_v7(&ctx);
        assert!(
            !matches!(dec.action, ChosenAction::AllIn | ChosenAction::Raise(_)),
            "Kd8d flush draw facing flop 3-bet/4-bet must NOT 5-bet spew! Got {:?} ({})",
            dec.action,
            dec.reason
        );
    }

    #[test]
    fn regression_qd6c_river_middle_pair_does_not_open_shove_5_5x_pot_vs_atm() {
        let board = cards("KdQs7h4c2s");
        let hole = cards("Qd6c");
        let hero_range = RangeBelief::uniform();
        let villain_range = RangeBelief::uniform();
        let ctx = DecisionContext {
            hand_id: "qd6c_river",
            street: Street::River,
            hole: [hole[0], hole[1]],
            board: &board,
            hero_pos: Position::Btn,
            hero_stack: 1780,
            hero_bet_street: 0,
            pot: 324,
            folded_bets: vec![],
            big_blind: 20,
            legal: LegalActions {
                can_fold: false,
                can_check: true,
                call_amount: None,
                raise_bounds: Some((20, 1780)),
                all_in_amount: Some(1780),
            },
            villains: vec![VillainState {
                seat: 1,
                stack: 2000,
                bet_street: 0,
                pos: Position::Bb,
                is_aggressor: false,
                model: atm_model(),
                range: &villain_range,
            }],
            preflop_raises: 1,
            preflop_limpers: 0,
            street_raises: 0,
            hero_was_aggressor_prev_street: true,
            players_behind_to_act: 0,
            hero_range: Some(&hero_range),
            strategy: StrategyVersion::V7Apex,
            cfr_iters: 120,
            seed: 1234,
        };
        let dec = decide_v7(&ctx);
        assert!(
            !matches!(dec.action, ChosenAction::AllIn),
            "Qd6c middle pair must NOT 5.5x pot open-shove river! Got {:?} ({})",
            dec.action,
            dec.reason
        );
        if let ChosenAction::Raise(to) = dec.action {
            assert!(
                to <= 420,
                "Qd6c river value bet must be disciplined (<=420 into 324 pot), got {} ({})",
                to,
                dec.reason
            );
        }
    }

    #[test]
    fn regression_0bd959ff_k7_trips_does_not_10x_shove_flop_into_deep_shark() {
        let board = cards("KdKs4c");
        let hole = cards("Kc7s");
        let range = RangeBelief::uniform();
        let ctx = DecisionContext {
            hand_id: "0bd959ff",
            street: Street::Flop,
            hole: [hole[0], hole[1]],
            board: &board,
            hero_pos: Position::Btn,
            hero_stack: 4900,
            hero_bet_street: 0,
            pot: 480,
            folded_bets: vec![],
            big_blind: 20,
            legal: LegalActions {
                can_fold: false,
                can_check: true,
                call_amount: None,
                raise_bounds: Some((20, 4900)),
                all_in_amount: Some(4900),
            },
            villains: vec![
                VillainState {
                    seat: 1,
                    stack: 4850,
                    bet_street: 0,
                    pos: Position::Sb,
                    is_aggressor: false,
                    model: shark_model(),
                    range: &range,
                },
                VillainState {
                    seat: 2,
                    stack: 1050,
                    bet_street: 0,
                    pos: Position::Bb,
                    is_aggressor: false,
                    model: atm_model(),
                    range: &range,
                },
            ],
            preflop_raises: 1,
            preflop_limpers: 0,
            street_raises: 0,
            hero_was_aggressor_prev_street: true,
            players_behind_to_act: 0,
            hero_range: None,
            strategy: StrategyVersion::V7Apex,
            cfr_iters: 160,
            seed: 555,
        };
        let dec = decide_v7(&ctx);
        assert!(
            !matches!(dec.action, ChosenAction::AllIn),
            "K7 weak trips on KK4 must NOT 10x pot open-shove flop into deep shark! Got {:?} ({})",
            dec.action,
            dec.reason
        );
    }

    #[test]
    fn regression_medium_pair_does_not_raise_into_flop_bet() {
        let board = cards("Ac6d5s");
        let hole = cards("TsTh");
        let range = RangeBelief::uniform();
        let ctx = DecisionContext {
            hand_id: "tt_on_a65",
            street: Street::Flop,
            hole: [hole[0], hole[1]],
            board: &board,
            hero_pos: Position::Btn,
            hero_stack: 4800,
            hero_bet_street: 0,
            pot: 420,
            folded_bets: vec![],
            big_blind: 20,
            legal: LegalActions {
                can_fold: true,
                can_check: false,
                call_amount: Some(200),
                raise_bounds: Some((400, 4800)),
                all_in_amount: Some(4800),
            },
            villains: vec![VillainState {
                seat: 1,
                stack: 4600,
                bet_street: 200,
                pos: Position::Co,
                is_aggressor: true,
                model: shark_model(),
                range: &range,
            }],
            preflop_raises: 1,
            preflop_limpers: 0,
            street_raises: 1,
            hero_was_aggressor_prev_street: false,
            players_behind_to_act: 0,
            hero_range: None,
            strategy: StrategyVersion::V7Apex,
            cfr_iters: 160,
            seed: 314,
        };
        let dec = decide_v7(&ctx);
        assert!(
            !matches!(dec.action, ChosenAction::Raise(_) | ChosenAction::AllIn),
            "TT on A65 facing a flop bet must NOT raise! Got {:?} ({})",
            dec.action,
            dec.reason
        );
    }

    #[test]
    fn v7_preserves_v6_unmatched_shove_guard() {
        let board = cards("4dAc3h");
        let hole = cards("KsQh");
        let range = RangeBelief::uniform();
        let context = DecisionContext {
            hand_id: "unmatched_shove_v7",
            street: Street::Flop,
            hole: [hole[0], hole[1]],
            board: &board,
            hero_pos: Position::Bb,
            hero_stack: 4925,
            hero_bet_street: 0,
            pot: 238269,
            folded_bets: Vec::new(),
            big_blind: 20,
            legal: LegalActions {
                can_fold: true,
                can_check: false,
                call_amount: Some(4925),
                raise_bounds: None,
                all_in_amount: None,
            },
            villains: vec![VillainState {
                seat: 1,
                stack: 0,
                bet_street: 237750,
                pos: Position::Btn,
                is_aggressor: true,
                model: OpponentModel::infer(None, None),
                range: &range,
            }],
            preflop_raises: 2,
            preflop_limpers: 0,
            street_raises: 1,
            hero_was_aggressor_prev_street: true,
            players_behind_to_act: 0,
            hero_range: None,
            strategy: StrategyVersion::V7Apex,
            cfr_iters: 160,
            seed: 2026,
        };
        assert_eq!(decide_v7(&context).action, ChosenAction::Fold);
    }
}
