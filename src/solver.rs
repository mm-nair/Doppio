use crate::cards::{Card, Combo};
use crate::equity::{compute_equity, EquityReport};
use crate::eval::{BoardTexture, HandCategory, HandFeatures};
use crate::opponent::{Archetype, OpponentModel};
use crate::protocol::{ChosenAction, LegalActions, Position, Street};
use crate::range::{hole_preflop_percentile, RangeBelief};
use rand::Rng;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Strategy engine version selector for clean A/B benchmarking & SQLite tracking.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum StrategyVersion {
    /// v1.0: Exact original Doppio heuristic EV solver (git commit 4ef0e18).
    V1Original,
    /// v2.0: Exploitative multi-street EV solver with anti-spew & 0%-rake preflop/red-line upgrades.
    V2Heuristic,
    /// v3.0: v2 Preflop/Flop/Turn + Live Real-Time Exact River DCFR Subgame Solver with RNR HUD Node-Locking!
    V3Dcfr,
    /// v4.0: Trained 6-Max Zero-Rake Preflop Blueprint + DeepStack Neural Flop/Turn/River DCFR + CEM Meta-Policy!
    V4Trained,
    /// v5.0: Jekyll & Hyde Dual-Regime Exploiter (ATM Min-Steal/0%-Bluff + Shark Sizing-Cliff Inversion + 5 Bug Fixes)!
    V5JekyllHyde,
    V6EligiblePot,
    /// v7.0: Apex Live-Snipe + Exact Hand-Strength Taxonomy + Multi-Raise/Overbet Discipline + 0%-Rake Deep-Stack Meta!
    V7Apex,
    /// v8.0: Omniscient Spectator-Swarm HUD + Effective-Stack/Zero-SPR/Raise-War/Cliff-Curve Fixes + Deep-Stack Fortress!
    V8Omniscient,
}

impl StrategyVersion {
    pub fn label(self) -> &'static str {
        match self {
            StrategyVersion::V1Original => "v1.0",
            StrategyVersion::V2Heuristic => "v2.0",
            StrategyVersion::V3Dcfr => "v3.0",
            StrategyVersion::V4Trained => "v4.0",
            StrategyVersion::V5JekyllHyde => "v5.0",
            StrategyVersion::V6EligiblePot => "v6.0",
            StrategyVersion::V7Apex => "v7.0",
            StrategyVersion::V8Omniscient => "v8.0",
        }
    }
}

/// Complete decision context passed into Doppio's solver.
#[derive(Clone, Debug)]
pub struct DecisionContext<'a> {
    pub hand_id: &'a str,
    pub street: Street,
    pub hole: [Card; 2],
    pub board: &'a [Card],
    pub hero_pos: Position,
    pub hero_stack: i64,
    pub hero_bet_street: i64,
    pub pot: i64,
    pub folded_bets: Vec<i64>,
    pub big_blind: i64,
    pub legal: LegalActions,
    /// Active villains still in the hand (not folded), ordered with primary aggressor first.
    pub villains: Vec<VillainState<'a>>,
    pub preflop_raises: u8,
    pub preflop_limpers: u8,
    /// Number of aggressive bet/raise actions on the CURRENT street so far (0=unopened, 1=bet/open, 2=raise/3bet, 3=3bet/4bet, ...).
    pub street_raises: u8,
    pub hero_was_aggressor_prev_street: bool,
    pub players_behind_to_act: usize,
    pub hero_range: Option<&'a RangeBelief>,
    pub strategy: StrategyVersion,
    pub cfr_iters: usize,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct VillainState<'a> {
    pub seat: usize,
    pub stack: i64,
    pub bet_street: i64,
    pub pos: Position,
    pub is_aggressor: bool,
    pub model: OpponentModel,
    pub range: &'a RangeBelief,
}

#[derive(Clone, Debug)]
pub struct DecisionOutput {
    pub action: ChosenAction,
    pub ev_chips: f64,
    pub equity: f64,
    pub reason: String,
}

pub fn decide(ctx: &DecisionContext<'_>) -> DecisionOutput {
    if ctx.strategy == StrategyVersion::V8Omniscient {
        return crate::solver_v8::decide_v8(ctx);
    }
    if ctx.strategy == StrategyVersion::V7Apex {
        return crate::solver_v7::decide_v7(ctx);
    }
    if ctx.strategy == StrategyVersion::V6EligiblePot {
        return crate::solver_v6::decide_v6(ctx);
    }
    if ctx.strategy == StrategyVersion::V1Original {
        return crate::solver_v1::decide_v1(ctx);
    }
    if ctx.strategy == StrategyVersion::V4Trained {
        return crate::solver_v4::decide_v4(ctx);
    }
    if ctx.strategy == StrategyVersion::V5JekyllHyde {
        return crate::solver_v5::decide_v5(ctx);
    }
    let out = match ctx.street {
        Street::Preflop => decide_preflop(ctx),
        Street::Flop | Street::Turn | Street::River => decide_postflop(ctx),
    };
    DecisionOutput {
        action: out.action.sanitize(&ctx.legal),
        ev_chips: out.ev_chips,
        equity: out.equity,
        reason: out.reason,
    }
}

/// Dynamic, position-aware, fish-isolating & shark-balanced Preflop Engine.
pub(crate) fn decide_preflop(ctx: &DecisionContext<'_>) -> DecisionOutput {
    let combo = Combo::new(ctx.hole[0], ctx.hole[1]);
    let pct = hole_preflop_percentile(ctx.hole) as f64; // 0.0 (72o) .. 1.0 (AA)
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

    let primary_v = ctx.villains.first();
    let any_station = ctx
        .villains
        .iter()
        .any(|v| matches!(v.model.archetype, Archetype::NoCodeStation | Archetype::SelfHostedFish));
    let any_maniac = ctx
        .villains
        .iter()
        .any(|v| v.model.archetype == Archetype::NoCodeManiac);
    let avg_fold_steal = if ctx.villains.is_empty() {
        0.50
    } else {
        ctx.villains.iter().map(|v| v.model.fold_to_steal).sum::<f64>() / ctx.villains.len() as f64
    };
    let max_shark_temp = ctx
        .villains
        .iter()
        .map(|v| v.model.quantal_temp)
        .fold(0.0f64, f64::max);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(ctx.seed ^ 0x1337_BEEF_CAFE_0001);

    // =========================================================================
    // CASE 1: UNOPENED POT (no raises yet, no limpers) — RFI / Blind Steal!
    // =========================================================================
    if ctx.preflop_raises == 0 && ctx.preflop_limpers == 0 && to_call <= ctx.big_blind {
        if ctx.legal.can_check && ctx.hero_pos == Position::Bb {
            return DecisionOutput {
                action: ChosenAction::Check,
                ev_chips: pot * 0.5,
                equity: pct,
                reason: "pf_bb_walk_check".into(),
            };
        }

        let mut open_top = match ctx.hero_pos {
            Position::Utg => 0.20,
            Position::Hj => 0.27,
            Position::Co => 0.38,
            Position::Btn => 0.56,
            Position::Sb => {
                if ctx.villains.len() == 1 {
                    0.74
                } else {
                    0.54
                }
            }
            Position::Bb => 0.56,
        };

        if matches!(ctx.hero_pos, Position::Co | Position::Btn | Position::Sb) {
            let steal_adj = (avg_fold_steal - 0.50) * 0.48;
            open_top = (open_top + steal_adj).clamp(0.24, 0.78);
        }
        if any_maniac && ctx.players_behind_to_act >= 1 {
            open_top = (open_top - 0.04).max(0.16);
        }

        let cutoff = 1.0 - open_top;
        let jitter = if max_shark_temp > 0.05 {
            (rng.gen::<f64>() - 0.5) * 0.04
        } else {
            0.0
        };

        if pct + jitter >= cutoff {
            let open_mult = if any_station && pct >= 0.72 {
                3.5
            } else if any_station {
                3.0
            } else if avg_fold_steal >= 0.56 {
                2.2
            } else if ctx.hero_pos == Position::Sb {
                2.8
            } else {
                2.3
            };
            let raise_to = (open_mult * bb).round() as i64;
            return DecisionOutput {
                action: ChosenAction::Raise(raise_to),
                ev_chips: bb * 1.2,
                equity: pct,
                reason: format!("pf_rfi(pos={:?},pct={:.2},cut={:.2},sz={})", ctx.hero_pos, pct, cutoff, raise_to),
            };
        }

        if ctx.hero_pos == Position::Sb && to_call <= ctx.big_blind / 2 && !any_maniac && pct >= 0.36 {
            return DecisionOutput {
                action: ChosenAction::Call,
                ev_chips: bb * 0.15,
                equity: pct,
                reason: format!("pf_sb_complete(pct={:.2})", pct),
            };
        }

        return DecisionOutput {
            action: if ctx.legal.can_check { ChosenAction::Check } else { ChosenAction::Fold },
            ev_chips: 0.0,
            equity: pct,
            reason: format!("pf_rfi_fold(pos={:?},pct={:.2}<{:.2})", ctx.hero_pos, pct, cutoff),
        };
    }

    // =========================================================================
    // CASE 2: LIMPED POT (preflop_raises == 0, preflop_limpers >= 1) — FISH ISOLATION!
    // =========================================================================
    if ctx.preflop_raises == 0 && ctx.preflop_limpers >= 1 {
        let in_pos = matches!(ctx.hero_pos, Position::Btn | Position::Co | Position::Hj);
        let limpers = ctx.preflop_limpers as f64;

        let iso_top = if in_pos {
            if any_station { 0.48 } else { 0.40 }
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
                reason: format!("pf_iso_limp(limpers={},pct={:.2},sz={})", ctx.preflop_limpers, pct, raise_to),
            };
        }

        if ctx.legal.can_check {
            return DecisionOutput {
                action: ChosenAction::Check,
                ev_chips: pot * 0.25,
                equity: pct,
                reason: format!("pf_bb_check_limped(pct={:.2})", pct),
            };
        }

        let speculative = is_pair || (is_suited && (hi == 12 || (hi - lo <= 2 && lo >= 3)));
        if to_call <= ctx.big_blind && (pct >= 0.38 || (in_pos && speculative && pct >= 0.24)) {
            return DecisionOutput {
                action: ChosenAction::Call,
                ev_chips: bb * 0.3,
                equity: pct,
                reason: format!("pf_overlimp_spec(pct={:.2})", pct),
            };
        }

        return DecisionOutput {
            action: ChosenAction::Fold,
            ev_chips: 0.0,
            equity: pct,
            reason: format!("pf_limp_fold(pct={:.2})", pct),
        };
    }

    // =========================================================================
    // CASE 3: FACING AN OPEN RAISE (`preflop_raises == 1`)
    // =========================================================================
    let aggressor = ctx
        .villains
        .iter()
        .find(|v| v.is_aggressor)
        .or(primary_v);

    if ctx.preflop_raises == 1 && to_call_bb <= 12.0 {
        let v_model = aggressor.map(|v| &v.model);
        let v_arch = v_model.map(|m| m.archetype).unwrap_or(Archetype::NoCodeTag);
        let v_f3b = v_model.map(|m| m.fold_to_3bet).unwrap_or(0.48);
        let v_pfr = v_model.map(|m| m.pfr).unwrap_or(0.20);
        let in_pos = aggressor
            .map(|v| ctx.hero_pos.postflop_order() > v.pos.postflop_order())
            .unwrap_or(false);

        let val_3bet_top = match v_arch {
            Archetype::NoCodeManiac => 0.22, // crush maniac opens linearly!
            Archetype::NoCodeStation | Archetype::SelfHostedFish => 0.16,
            Archetype::NoCodeRock => 0.04,
            Archetype::ApexShark | Archetype::SvanCloneShark => {
                if in_pos { 0.10 } else { 0.085 }
            }
            Archetype::NoCodeTag => 0.095,
        };

        let is_good_3bet_bluff =
            is_suited && ((hi == 12 && lo <= 4) || (hi >= 9 && hi - lo <= 2));
        let want_bluff_3bet = v_f3b >= 0.52
            && !matches!(v_arch, Archetype::NoCodeStation | Archetype::NoCodeManiac)
            && is_good_3bet_bluff
            && pct >= 0.58
            && pct < (1.0 - val_3bet_top)
            && rng.gen::<f64>() < ((v_f3b - 0.45) * 1.4).clamp(0.10, 0.55);

        if pct >= (1.0 - val_3bet_top) || want_bluff_3bet {
            let mult = if matches!(v_arch, Archetype::NoCodeStation) {
                3.6
            } else if in_pos {
                3.1
            } else {
                3.8
            };
            let raise_to = ((current_bet as f64) * mult).round() as i64;
            return DecisionOutput {
                action: ChosenAction::Raise(raise_to),
                ev_chips: pot * 0.45,
                equity: pct,
                reason: format!(
                    "pf_3bet(v={},pct={:.2},bluff={},sz={})",
                    v_arch.label(),
                    pct,
                    want_bluff_3bet,
                    raise_to
                ),
            };
        }

        let pot_odds = (to_call as f64) / (pot + to_call as f64);
        let mut call_top = match v_arch {
            Archetype::NoCodeRock => 0.15,
            Archetype::NoCodeManiac => 0.48, // call wide & print postflop vs maniacs!
            Archetype::NoCodeStation => 0.40,
            _ => (v_pfr * 1.48).clamp(0.20, 0.44),
        };
        if ctx.hero_pos == Position::Bb && to_call_bb <= 4.0 {
            call_top += 0.22;
        } else if in_pos && to_call_bb <= 4.2 {
            call_top += 0.12;
        }
        if to_call_bb > 4.5 && v_arch != Archetype::NoCodeManiac {
            call_top *= (4.0 / to_call_bb).clamp(0.40, 1.0);
        }

        let set_mine_ok = is_pair && eff_stack >= (to_call as f64) * 12.0 && to_call_bb <= 7.0;
        let suited_implied_ok = in_pos
            && is_suited
            && to_call_bb <= 4.5
            && (hi == 12 || (hi - lo <= 2 && lo >= 2))
            && eff_stack >= (to_call as f64) * 13.0;

        if pct >= (1.0 - call_top.clamp(0.06, 0.68)) || set_mine_ok || suited_implied_ok {
            return DecisionOutput {
                action: ChosenAction::Call,
                ev_chips: pot * (0.5 - pot_odds).max(0.05),
                equity: pct,
                reason: format!(
                    "pf_call_open(v={},pct={:.2},top={:.2},setm={})",
                    v_arch.label(),
                    pct,
                    call_top,
                    set_mine_ok
                ),
            };
        }

        return DecisionOutput {
            action: ChosenAction::Fold,
            ev_chips: 0.0,
            equity: pct,
            reason: format!("pf_fold_open(v={},pct={:.2})", v_arch.label(), pct),
        };
    }

    // =========================================================================
    // CASE 4: FACING A 3-BET / 4-BET / BIG SHOVE — COMMITTED-ONLY RANGE EV!
    // =========================================================================
    // CRITICAL: Only evaluate equity against villains who have ACTUALLY COMMITTED to the pot
    // (NOT unacted players behind us who will fold 85% of the time!).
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

    let is_all_in_call = to_call >= ctx.hero_stack
        || aggressor.map(|v| v.stack <= ctx.big_blind).unwrap_or(false);
    let real = if is_all_in_call {
        1.0
    } else if in_pos {
        1.00
    } else {
        0.90
    };

    // Implied odds for calling a moderate 3-bet against a Maniac or Station when deep!
    let mut implied_pf = 0.0f64;
    if !is_all_in_call && to_call_bb <= 12.0 && eff_bb >= 40.0 {
        if matches!(v_arch, Archetype::NoCodeManiac | Archetype::NoCodeStation) && pct >= 0.72 {
            implied_pf = (to_call as f64) * 0.22;
        } else if is_pair && eff_stack >= (to_call as f64) * 14.0 {
            implied_pf = (to_call as f64) * 0.20;
        }
    }

    let ev_call = (eq * real) * (pot + to_call as f64) - (to_call as f64) + implied_pf;

    let mut best_action = ChosenAction::Fold;
    let mut best_ev = 0.0f64;
    let mut best_reason = format!(
        "pf_big_fold(n={},eq={:.2},po={:.2})",
        committed_refs.len(),
        eq,
        pot_odds
    );

    if ev_call > best_ev {
        best_ev = ev_call;
        best_action = ChosenAction::Call;
        best_reason = format!(
            "pf_big_call(n={},eq={:.2},po={:.2},ev={:.0})",
            committed_refs.len(),
            eq,
            pot_odds,
            ev_call
        );
    }

    // 4-bet / Value-Jam with premiums (widened vs Maniacs!)
    let is_premium_value = pct >= 0.965
        || (v_arch == Archetype::NoCodeManiac && pct >= 0.87)
        || (eff_bb <= 45.0 && pct >= 0.91);

    if is_premium_value {
        if let Some((mn, mx)) = ctx.legal.raise_bounds {
            let v_f4b = aggressor
                .map(|v| (v.model.fold_to_3bet * 0.65).clamp(0.10, 0.58))
                .unwrap_or(0.32);
            let four_bet_to = ((current_bet as f64) * 2.35).round() as i64;
            let target = if four_bet_to >= (mx as f64 * 0.60) as i64 || eff_bb <= 55.0 {
                mx
            } else {
                four_bet_to.clamp(mn, mx)
            };
            let invest = (target - ctx.hero_bet_street).max(1) as f64;
            let eq_called = eq_rep.equity_when_called(v_f4b);
            let ev_raise = v_f4b * pot
                + (1.0 - v_f4b)
                    * (eq_called * (pot + invest + (target - current_bet).max(0) as f64) - invest);
            if ev_raise > best_ev {
                best_ev = ev_raise;
                best_action = if target >= mx && ctx.legal.all_in_amount.is_some() {
                    ChosenAction::AllIn
                } else {
                    ChosenAction::Raise(target)
                };
                best_reason = format!(
                    "pf_4bet_jam(eq={:.2},eqc={:.2},ev={:.0},to={})",
                    eq, eq_called, ev_raise, target
                );
            }
        } else if ctx.legal.all_in_amount.is_some() && eq >= 0.55 {
            best_action = ChosenAction::AllIn;
            best_ev = ev_call + pot * 0.15;
            best_reason = format!("pf_all_in(eq={:.2})", eq);
        }
    }

    DecisionOutput {
        action: best_action,
        ev_chips: best_ev,
        equity: eq,
        reason: best_reason,
    }
}

/// Multi-Street Exploitative EV Tree & Live DCFR/RNR Subgame Postflop Engine!
pub(crate) fn decide_postflop(ctx: &DecisionContext<'_>) -> DecisionOutput {
    // v3.0: Real-Time Discounted CFR + Restricted Nash Response (HUD Node-Locking) on Turn & River HU!
    if ctx.strategy == StrategyVersion::V3Dcfr
        && ctx.cfr_iters > 0
        && ctx.villains.len() == 1
        && ctx.street == Street::River
    {
        let v = &ctx.villains[0];
        let hero_is_ip = ctx.hero_pos.postflop_order() > v.pos.postflop_order();
        let fallback_hr = RangeBelief::uniform();
        let hr = ctx.hero_range.unwrap_or(&fallback_hr);
        let iters = if ctx.street == Street::River {
            ctx.cfr_iters
        } else {
            (ctx.cfr_iters * 2 / 3).max(40)
        };
        if let Some(cfr_dec) = crate::cfr::solve_hu_subgame_cfr(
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
            iters,
            ctx.seed,
        ) {
            let st_tag = if ctx.street == Street::River { "r" } else { "t" };
            return DecisionOutput {
                action: cfr_dec.action,
                ev_chips: cfr_dec.ev_chips,
                equity: cfr_dec.equity,
                reason: format!(
                    "cfr_{}(a={:.2},{},{:.1}ms)",
                    st_tag, cfr_dec.lock_alpha, cfr_dec.strategy_summary, cfr_dec.solve_ms
                ),
            };
        }
    }

    let tex = BoardTexture::analyze(ctx.board);
    let feats = HandFeatures::analyze(ctx.hole, ctx.board, &tex);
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

    let any_station = ctx
        .villains
        .iter()
        .any(|v| matches!(v.model.archetype, Archetype::NoCodeStation | Archetype::SelfHostedFish));
    let any_maniac = ctx
        .villains
        .iter()
        .any(|v| v.model.archetype == Archetype::NoCodeManiac);
    let all_rocks = !ctx.villains.is_empty()
        && ctx
            .villains
            .iter()
            .all(|v| v.model.archetype == Archetype::NoCodeRock);
    let max_quantal_temp = ctx
        .villains
        .iter()
        .map(|v| v.model.quantal_temp)
        .fold(0.0f64, f64::max);

    let mut candidates: Vec<(ChosenAction, f64, String)> = Vec::with_capacity(12);

    // 1. FOLD
    if to_call > 0 && ctx.legal.can_fold {
        candidates.push((ChosenAction::Fold, 0.0, "fold".into()));
    }

    // 2. CHECK (with Check-Trap / Induce-Bluff Lookahead!)
    if ctx.legal.can_check {
        let ev_check = evaluate_check_ev(ctx, &tex, &feats, &report, pot, eff_rem, hero_ip);
        candidates.push((
            ChosenAction::Check,
            ev_check,
            format!("check(ev={:.0},eq={:.2})", ev_check, report.equity_vs_range),
        ));
    }

    // 3. CALL
    if to_call > 0 && ctx.legal.call_amount.is_some() {
        let ev_call = evaluate_call_ev(ctx, &tex, &feats, &report, pot, to_call_f, eff_rem, hero_ip);
        candidates.push((
            ChosenAction::Call,
            ev_call,
            format!("call(ev={:.0},eq={:.2})", ev_call, report.equity_vs_range),
        ));
    }

    // 4. BET / RAISE CANDIDATE MENU
    if let Some((min_to, max_to)) = ctx.legal.raise_bounds {
        let mut target_totals: Vec<i64> = Vec::with_capacity(10);

        if to_call == 0 {
            let mut fracs = vec![0.30, 0.50, 0.75, 1.05];
            // Exploitative value overbets vs stations/maniacs or with very strong hands
            if any_station || report.equity_vs_top_half >= 0.78 || (any_maniac && report.equity_vs_top_half >= 0.72) {
                fracs.push(1.50);
                if any_station || report.equity_vs_top_half >= 0.78 {
                    fracs.push(2.20);
                }
                if any_station && report.equity_vs_top_half >= 0.84 {
                    fracs.push(3.00);
                }
            }
            // Geometric stack-off sizing when SPR is moderate
            if spr > 0.4 && spr < 6.5 {
                let geom = ((1.0 + 2.0 * spr).powf(1.0 / streets_left) - 1.0) / 2.0;
                if geom >= 0.25 && geom <= 2.5 {
                    fracs.push(geom);
                }
            }
            for f in fracs {
                let amt = (ctx.hero_bet_street as f64 + f * pot).round() as i64;
                target_totals.push(amt.clamp(min_to, max_to));
            }
            // Only consider all-in jam when SPR <= 2.4 or nutted vs station
            if spr <= 2.4 || (any_station && report.equity_vs_top_quarter >= 0.84 && spr <= 4.5) {
                target_totals.push(max_to);
            }
        } else {
            // Raising a bet: disciplined sizing menu (NO random 250bb air shoves!)
            let cur_bet = (ctx.hero_bet_street + to_call) as f64;
            let pot_after_call = pot + to_call_f;
            target_totals.push(((cur_bet * 2.5).round() as i64).clamp(min_to, max_to));
            target_totals.push(((cur_bet + pot_after_call * 0.75).round() as i64).clamp(min_to, max_to));
            if report.equity_vs_top_half >= 0.72 || any_station {
                target_totals.push(((cur_bet + pot_after_call * 1.25).round() as i64).clamp(min_to, max_to));
            }
            // All-in raise ONLY when SPR <= 2.6 or nutted!
            if spr <= 2.6 || report.equity_vs_top_quarter >= 0.78 {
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
            let ev_bet = evaluate_bet_raise_ev(
                ctx,
                &tex,
                &feats,
                &report,
                pot,
                to_call_f,
                invest,
                eff_rem,
                hero_ip,
                n_villains,
                all_rocks,
            );
            let act = if target >= max_to && ctx.legal.all_in_amount.is_some() {
                ChosenAction::AllIn
            } else {
                ChosenAction::Raise(target)
            };
            let pf = invest / pot;
            candidates.push((
                act,
                ev_bet,
                format!("bet_{:.2}p(to={},ev={:.0})", pf, target, ev_bet),
            ));
        }
    } else if let Some(ai_amt) = ctx.legal.all_in_amount {
        let invest = (ai_amt - ctx.hero_bet_street).max(ctx.hero_stack).max(1) as f64;
        let ev_ai = evaluate_bet_raise_ev(
            ctx,
            &tex,
            &feats,
            &report,
            pot,
            to_call_f,
            invest,
            eff_rem,
            hero_ip,
            n_villains,
            all_rocks,
        );
        candidates.push((ChosenAction::AllIn, ev_ai, format!("all_in(ev={:.0})", ev_ai)));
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
            reason: "fallback".into(),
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

    let tau = (max_quantal_temp * pot * 0.28).max(bb * 0.5);
    let max_gap = pot * 0.10;
    let eligible: Vec<&(ChosenAction, f64, String)> = candidates
        .iter()
        .filter(|c| best_ev - c.1 <= max_gap)
        .take(3)
        .collect();

    let mut weights = Vec::with_capacity(eligible.len());
    let mut w_sum = 0.0f64;
    for c in &eligible {
        let w = ((c.1 - best_ev) / tau).exp();
        weights.push(w);
        w_sum += w;
    }

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(ctx.seed ^ 0xDEAD_BEEF_1234_5678);
    let mut u = rng.gen::<f64>() * w_sum;
    for (i, c) in eligible.iter().enumerate() {
        u -= weights[i];
        if u <= 0.0 {
            return DecisionOutput {
                action: c.0.clone(),
                ev_chips: c.1,
                equity: report.equity_vs_range,
                reason: format!("qr:{}", c.2),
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

/// Evaluate EV(Check) INCLUDING Check-Trap / Induce-Bluff lookahead!
fn evaluate_check_ev(
    ctx: &DecisionContext<'_>,
    tex: &BoardTexture,
    feats: &HandFeatures,
    report: &EquityReport,
    pot: f64,
    eff_rem: f64,
    hero_ip: bool,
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
    let xr_invest = (stab_sz * 2.6).min(eff_rem);
    if xr_invest > stab_sz * 1.3 && (report.equity_vs_top_half >= 0.74 || feats.has_combo_draw) {
        let p_v_fold_xr = (avg_stab_bluff * 0.75 + 0.14).clamp(0.12, 0.62);
        let eq_vs_xr_call = report.equity_vs_top_quarter;
        ev_xr = p_v_fold_xr * (pot + stab_sz)
            + (1.0 - p_v_fold_xr) * (eq_vs_xr_call * (pot + 2.0 * xr_invest) - xr_invest);
    }

    let ev_when_stabbed = ev_xc.max(ev_xr).max(0.0);
    (1.0 - p_stab) * ev_checked_through + p_stab * ev_when_stabbed
}

/// Evaluate EV(Call) with exact implied odds & reverse implied odds!
fn evaluate_call_ev(
    ctx: &DecisionContext<'_>,
    tex: &BoardTexture,
    feats: &HandFeatures,
    report: &EquityReport,
    pot: f64,
    to_call: f64,
    eff_rem: f64,
    hero_ip: bool,
) -> f64 {
    let eq = report.equity_vs_range;
    let rem_after_call = (eff_rem - to_call).max(0.0);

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
            .map(|v| (1.0 - v.model.fold_to_turn_bet).clamp(0.25, 0.85))
            .fold(0.0f64, f64::max);

        let turn_draw_scale = if ctx.street == Street::Turn { 0.48 } else { 1.0 };
        let paired_fd_scale = if tex.is_paired && !feats.has_nut_flush_draw { 0.25 } else { 1.0 };
        let draw_implied = if feats.has_nut_flush_draw || feats.has_combo_draw {
            0.20 * turn_draw_scale * sticky_factor * rem_after_call.min(pot * 1.6)
        } else if feats.has_flush_draw {
            0.12 * turn_draw_scale * paired_fd_scale * sticky_factor * rem_after_call.min(pot * 1.3)
        } else if feats.has_oesd {
            0.11 * turn_draw_scale * sticky_factor * rem_after_call.min(pot * 1.2)
        } else if feats.is_set || (feats.has_real_made_hand() && feats.category >= Some(HandCategory::TwoPair)) {
            0.16 * sticky_factor * rem_after_call.min(pot * 1.4)
        } else {
            0.0
        };
        ev += draw_implied;

        if (!feats.has_real_made_hand() && !feats.has_flush_draw && !feats.has_oesd && !feats.has_combo_draw)
            && to_call > pot * 0.55
        {
            ev -= 0.14 * to_call;
        } else if feats.category == Some(HandCategory::OnePair)
            && !feats.is_overpair
            && !feats.is_top_pair_good_kicker
            && (tex.is_four_flush || tex.four_straight || to_call > pot * 0.65 || (!feats.is_top_pair && to_call > pot * 0.50))
        {
            let oop_m = if hero_ip { 0.08 } else { 0.13 };
            ev -= oop_m * to_call;
        }
    }

    if ctx.street == Street::River && feats.blocks_nut_flush && eq >= 0.22 {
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

/// Evaluate EV(Bet / Raise) with bounded fold elasticity, accurate calling-range equity,
/// and strict anti-spew protection against deep-stack sharks!
#[allow(clippy::too_many_arguments)]
fn evaluate_bet_raise_ev(
    ctx: &DecisionContext<'_>,
    tex: &BoardTexture,
    feats: &HandFeatures,
    report: &EquityReport,
    pot: f64,
    to_call: f64,
    invest: f64,
    eff_rem: f64,
    hero_ip: bool,
    n_villains: usize,
    all_rocks: bool,
) -> f64 {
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
        // Villain ALREADY bet -> their range is stronger, so they fold MUCH LESS to a raise!
        fe_shift -= match ctx.street {
            Street::Flop => 0.09,
            Street::Turn => 0.14,
            Street::River => 0.18,
            Street::Preflop => 0.08,
        };
    } else if pot >= (ctx.big_blind as f64) * 8.0 {
        // In medium/large pots on Turn/River, villain already continued earlier -> condensed range!
        match ctx.street {
            Street::Turn => fe_shift -= 0.04,
            Street::River => fe_shift -= 0.07,
            _ => {}
        }
    }

    let mut p_all_fold = 1.0f64;
    let mut sum_fold = 0.0f64;
    let mut p_no_raise = 1.0f64;
    let mut any_station = false;

    for v in &ctx.villains {
        if matches!(v.model.archetype, Archetype::NoCodeStation | Archetype::SelfHostedFish) {
            any_station = true;
        }
        let base_f = v.model.fold_prob_to_bet(ctx.street, pot_frac);
        let adj_shift = fe_shift * (0.35 + 0.65 * v.model.sizing_elasticity);
        let vf = (base_f + adj_shift).clamp(0.04, 0.72);
        p_all_fold *= vf;
        sum_fold += vf;

        let vr = v.model.raise_prob_vs_bet(ctx.street, pot_frac);
        p_no_raise *= 1.0 - vr;
    }

    let avg_fold = sum_fold / (n_villains as f64);
    let p_not_fold = (1.0 - p_all_fold).clamp(0.10, 0.96);

    let is_all_in = invest >= eff_rem - (ctx.big_blind as f64) * 0.5;
    let p_raised = if is_all_in {
        0.0
    } else {
        (p_not_fold * (1.0 - p_no_raise)).min(p_not_fold * 0.45)
    };
    let p_called = (p_not_fold - p_raised).max(0.0);

    // Anti-spew guard: never pure-bluff into calling stations on the river!
    if ctx.street == Street::River && any_station && report.equity_vs_range < 0.20 {
        p_all_fold *= 0.45;
    }

    // Equity against villain's continuing/calling range (tightens further on huge bets!)
    let mut eq_called = report.equity_when_called(avg_fold);
    if pot_frac > 1.25 && !any_station {
        // Against non-stations, calling a huge overbet filters strongly to their top range!
        let tighten = ((pot_frac - 1.25) * 0.20).clamp(0.0, 0.40);
        eq_called = eq_called * (1.0 - tighten) + (report.equity_vs_top_quarter * 0.85) * tighten;
    }

    if n_villains >= 2 {
        eq_called = (eq_called * (1.0 - 0.05 * ((n_villains - 1) as f64))).clamp(0.02, 0.98);
    }

    let villain_call_add = if to_call > 0.0 {
        (invest - to_call).max(0.0)
    } else {
        invest
    };
    let call_pot_mult = if n_villains >= 2 && any_station { 1.15 } else { 1.0 };
    let final_pot_called = pot + invest + villain_call_add * call_pot_mult;

    let mut ev_called = eq_called * final_pot_called - invest;

    if ctx.street != Street::River {
        if eq_called >= 0.58 && tex.connected_score >= 0.30 {
            ev_called += 0.05 * tex.connected_score * pot;
        }
        if (feats.has_flush_draw || feats.has_oesd || feats.has_combo_draw) && !any_station {
            let barrel_fe = if all_rocks { 0.12 } else { 0.06 };
            let pos_bonus = if hero_ip { 1.15 } else { 0.95 };
            ev_called += barrel_fe * pos_bonus * pot;
        }
        if eq_called >= 0.80 && eff_rem > pot * 1.5 {
            ev_called += 0.04 * invest.min(pot * 1.5);
        }
    }

    let ev_vs_raise = if p_raised > 1e-6 {
        let eq_vs_raise = report.equity_vs_top_quarter;
        let extra_to_call = (invest * 1.6).min((eff_rem - invest).max(0.0));
        let pot_if_call_xr = final_pot_called + extra_to_call * 2.0;
        let continue_ev = eq_vs_raise * pot_if_call_xr - (invest + extra_to_call);
        let fold_ev = -invest;
        continue_ev.max(fold_ev)
    } else {
        0.0
    };

    // Strict overbet & multi-street air-bluff discipline!
    // Stops Doppio from firing 105% pot Turn/River bluffs or bluff-raises with air / board-pair-only hands
    // (the exact root cause of -2,811 chips across 8d9d, QdKs, 5dKh, Ah3s live!), while keeping cheap
    // 33%-50% flop red-line stabs and polarized nut-blocker bluffs intact!
    let mut overbet_pen = 0.0f64;
    if pot_frac > 1.30 && (eq_called < 0.74 || !feats.has_real_made_hand()) {
        let blocker_disc = if ctx.street == Street::River && feats.blocks_nut_flush && pot_frac <= 1.65 && !any_station {
            0.40
        } else {
            1.0
        };
        overbet_pen = (pot_frac - 1.30) * 0.30 * pot * blocker_disc;
    }

    let has_real_draw = ctx.street != Street::River
        && (feats.has_flush_draw || feats.has_oesd || feats.has_combo_draw);
    let is_air_bluff = (!feats.has_real_made_hand() || eq_called < 0.20) && !has_real_draw && report.equity_vs_range < 0.32;
    let mut bluff_spew_pen = 0.0f64;
    if is_air_bluff {
        if to_call > 0.0 {
            // Never bluff-raise big into a bet with pure air / board-pair-only!
            bluff_spew_pen += (0.24 + 0.16 * pot_frac.min(1.5)) * pot;
        } else if ctx.street == Street::River && pot_frac >= 0.60 {
            let good_blocker_bluff = feats.blocks_nut_flush && !any_station && n_villains == 1 && pot_frac <= 1.25;
            if !good_blocker_bluff {
                bluff_spew_pen += (0.24 + 0.22 * (pot_frac - 0.50).max(0.0)) * pot;
            }
        } else if ctx.street == Street::Turn && pot_frac >= 0.65 {
            if !(all_rocks && n_villains == 1 && pot_frac <= 0.85) {
                bluff_spew_pen += (0.18 + 0.18 * (pot_frac - 0.50).max(0.0)) * pot;
            }
        }
        if n_villains >= 2 && pot_frac >= 0.55 {
            bluff_spew_pen += 0.14 * pot;
        }
    }

    p_all_fold * pot + p_called * ev_called + p_raised * ev_vs_raise - overbet_pen - bluff_spew_pen
}
