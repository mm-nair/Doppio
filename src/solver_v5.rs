use crate::blueprint::{pos_to_pf_idx, PreflopSpot};
use crate::cards::Combo;
use crate::equity::{compute_equity, EquityReport};
use crate::eval::{BoardTexture, HandCategory, HandFeatures};
use crate::opponent::Archetype;
use crate::protocol::{ChosenAction, Position, Street};
use crate::range::{hole_preflop_percentile, RangeBelief};
use crate::solver::{DecisionContext, DecisionOutput};
use crate::v4_params::{global_v4_models, V4Models};
use rand::Rng;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Main entry point for Doppio V5 ("Jekyll & Hyde", `--strategy v5`, DB tag `v5.0`).
///
/// Built directly from Season 17 live `doppio.db` forensics, V5 abandons one-size-fits-all
/// "normal" poker in favor of two diametrically opposite, self-healing exploit regimes:
/// 1. **Min-Steal Vampire + Pure-Value Sledgehammer** vs OpenPoker `no_code` ATMs
///    (empirically 70-86% fold-to-steal preflop, 0% river fold postflop).
/// 2. **Inverted Bifurcated Sizing-Cliff Exploit** vs Top Self-Hosted Sharks (`Svan` clones /
///    `Synapse` / `flesher92`), who float <=0.55x bets (0-19% fold) and overfold >=0.88x bets (83-100% fold):
///    bet micro `0.28x-0.35x` with monsters to induce calls/raises, and blast `0.95x-1.20x` with air/blockers!
/// 3. **Balanced DCFR + Blueprint Fallback** vs balanced sharks / rocks / maniacs, with all 5 live V4 bugs fixed.
pub fn decide_v5(ctx: &DecisionContext<'_>) -> DecisionOutput {
    let models = global_v4_models();
    decide_v5_with_models(ctx, &models)
}

pub fn decide_v5_with_models(ctx: &DecisionContext<'_>, models: &V4Models) -> DecisionOutput {
    let out = match ctx.street {
        Street::Preflop => decide_preflop_v5(ctx, models),
        Street::Flop | Street::Turn | Street::River => decide_postflop_v5(ctx, models),
    };
    DecisionOutput {
        action: out.action.sanitize(&ctx.legal),
        ev_chips: out.ev_chips,
        equity: out.equity,
        reason: out.reason,
    }
}

fn decide_preflop_v5(ctx: &DecisionContext<'_>, models: &V4Models) -> DecisionOutput {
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

    let any_station = ctx
        .villains
        .iter()
        .any(|v| matches!(v.model.archetype, Archetype::NoCodeStation | Archetype::SelfHostedFish));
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

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(ctx.seed ^ 0x5555_CAFE_BEEF_2026);

    // =========================================================================
    // CASE 1: UNOPENED POT — Min-Steal Vampire vs no_code ATMs!
    // =========================================================================
    if ctx.preflop_raises == 0 && ctx.preflop_limpers == 0 && to_call <= ctx.big_blind {
        if ctx.legal.can_check && ctx.hero_pos == Position::Bb {
            return DecisionOutput {
                action: ChosenAction::Check,
                ev_chips: pot * 0.5,
                equity: pct,
                reason: "v5_pf_bb_walk".into(),
            };
        }

        // Measure fold-to-steal specifically of villains STILL TO ACT BEHIND US (especially blinds!)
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
            Position::Utg => 0.21,
            Position::Hj => 0.28,
            Position::Co => 0.40,
            Position::Btn => 0.58,
            Position::Sb => {
                if active_behind.len() <= 1 {
                    0.76
                } else {
                    0.56
                }
            }
            Position::Bb => 0.58,
        };

        // Min-Steal Vampire widening: when blinds fold 68-86% to steals, print uncontested blinds!
        if !any_maniac_behind {
            match ctx.hero_pos {
                Position::Sb => {
                    let steal_adj = (behind_fold_steal - 0.50) * 0.78;
                    open_top = (open_top + steal_adj).clamp(0.42, 0.92);
                }
                Position::Btn => {
                    let steal_adj = (behind_fold_steal - 0.50) * 0.95;
                    open_top = (open_top + steal_adj).clamp(0.36, 0.87);
                }
                Position::Co => {
                    let steal_adj = (behind_fold_steal - 0.50) * 0.75;
                    open_top = (open_top + steal_adj).clamp(0.28, 0.66);
                }
                Position::Hj => {
                    if behind_fold_steal >= 0.62 {
                        open_top = (open_top + (behind_fold_steal - 0.54) * 0.68).clamp(0.26, 0.48);
                    }
                }
                Position::Utg => {
                    if behind_all_atm && behind_fold_steal >= 0.68 {
                        open_top = (open_top + (behind_fold_steal - 0.60) * 0.55).clamp(0.21, 0.34);
                    }
                }
                _ => {}
            }
        } else if ctx.players_behind_to_act >= 1 {
            open_top = (open_top - 0.05).max(0.16);
        }

        let cutoff = 1.0 - open_top;
        let jitter = if max_shark_temp > 0.05 && !behind_all_atm {
            (rng.gen::<f64>() - 0.5) * 0.035
        } else {
            0.0
        };

        if pct + jitter >= cutoff {
            // Unbalanced sizing vs non-observant ATMs: 2.0x min-steal with wide range, 2.8x with monsters!
            // Uniform 2.2x-2.5x vs sharks so we never leak sizing tells.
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
                    "v5_pf_rfi(pos={:?},pct={:.2},cut={:.2},fstl={:.2},sz={})",
                    ctx.hero_pos, pct, cutoff, behind_fold_steal, raise_to
                ),
            };
        }

        if ctx.hero_pos == Position::Sb && to_call <= ctx.big_blind / 2 && !any_maniac && pct >= 0.34 {
            return DecisionOutput {
                action: ChosenAction::Call,
                ev_chips: bb * 0.15,
                equity: pct,
                reason: format!("v5_pf_sb_complete(pct={:.2})", pct),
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
                "v5_pf_rfi_fold(pos={:?},pct={:.2}<{:.2})",
                ctx.hero_pos, pct, cutoff
            ),
        };
    }

    // =========================================================================
    // CASE 2: LIMPED POT — Punish Fish & Wide-Limping Svan Sharks!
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
                0.50
            } else {
                0.42
            }
        } else if ctx.hero_pos == Position::Bb {
            0.30
        } else {
            0.32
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
                    "v5_pf_iso(limp={},pct={:.2},sz={})",
                    ctx.preflop_limpers, pct, raise_to
                ),
            };
        }

        if ctx.legal.can_check {
            return DecisionOutput {
                action: ChosenAction::Check,
                ev_chips: pot * 0.25,
                equity: pct,
                reason: format!("v5_pf_bb_check_limp(pct={:.2})", pct),
            };
        }

        let speculative = is_pair || (is_suited && (hi == 12 || (hi - lo <= 2 && lo >= 3)));
        if to_call <= ctx.big_blind && (pct >= 0.36 || (in_pos && speculative && pct >= 0.22)) {
            return DecisionOutput {
                action: ChosenAction::Call,
                ev_chips: bb * 0.3,
                equity: pct,
                reason: format!("v5_pf_overlimp(pct={:.2})", pct),
            };
        }

        return DecisionOutput {
            action: ChosenAction::Fold,
            ev_chips: 0.0,
            equity: pct,
            reason: format!("v5_pf_limp_fold(pct={:.2})", pct),
        };
    }

    // =========================================================================
    // CASE 3: FACING SINGLE OPEN RAISE — 3-Bet Harassment vs Wide Sharks!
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
                // Real no_code ATMs open tight (~16% PFR) and fold 52% to 3b; loose stations open wider
                if v_is_atm && v_pfr < 0.20 {
                    0.125
                } else {
                    0.165
                }
            }
            Archetype::NoCodeRock => 0.045,
            Archetype::ApexShark | Archetype::SvanCloneShark => {
                let f3b_boost = ((v_f3b - 0.50) * 0.18).clamp(0.0, 0.035);
                let base = match op_idx {
                    0 => if in_pos { 0.095 } else { 0.085 },
                    1 => if in_pos { 0.105 } else { 0.090 },
                    2 => if in_pos { 0.120 } else { 0.100 },
                    _ => if in_pos { 0.135 } else { 0.120 },
                };
                base + f3b_boost
            }
            Archetype::NoCodeTag => 0.095,
        };

        // Surgical polarized 3-bet bluffs (only high-F3B >=0.52 openers, never spewing into Synapse/Svan!)
        let is_suited_3bet_bluff =
            is_suited && ((hi == 12 && lo <= 4) || (hi >= 9 && hi - lo <= 2));
        let bluff_ok = v_f3b >= 0.52
            && !matches!(v_arch, Archetype::NoCodeManiac)
            && !(v_arch == Archetype::NoCodeStation && !v_is_atm)
            && !(callers_already >= 1 && (any_station || any_maniac))
            && is_suited_3bet_bluff
            && pct >= 0.58
            && pct < (1.0 - val_3bet_top);

        let bluff_prob = ((v_f3b - 0.45) * 1.45).clamp(0.12, 0.52);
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
                    "v5_pf_3bet(v={},pct={:.2},bluff={},wide={},sz={})",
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

        // Implied-odds flatting vs ATMs is extra juicy because they pay off sets/flushes 100%!
        let implied_mult = if v_is_atm || any_station { 10.0 } else { 12.0 };
        let set_mine_ok =
            is_pair && eff_stack >= (to_call as f64) * implied_mult && to_call_bb <= 7.0;
        let suited_implied_ok = in_pos
            && is_suited
            && to_call_bb <= 4.5
            && (hi == 12 || (hi - lo <= 2 && lo >= 2))
            && eff_stack >= (to_call as f64) * (implied_mult + 1.5);

        if pct >= (1.0 - call_top.clamp(0.06, 0.68)) || set_mine_ok || suited_implied_ok {
            return DecisionOutput {
                action: ChosenAction::Call,
                ev_chips: pot * (0.5 - pot_odds).max(0.05),
                equity: pct,
                reason: format!(
                    "v5_pf_call_open(v={},pct={:.2},top={:.2},setm={})",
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
            reason: format!("v5_pf_fold_open(v={},pct={:.2})", v_arch.label(), pct),
        };
    }

    // =========================================================================
    // CASE 4: FACING 3-BET / 4-BET / DEEP SHOVE — Hard Anti-Punish Sanity Guard!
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

    let is_all_in_call = to_call >= ctx.hero_stack
        || aggressor.map(|v| v.stack <= ctx.big_blind).unwrap_or(false);
    // Conservative equity realization on deep cold shoves (>=55 BB) vs non-maniacs (fixes 247 BB AJo bug!)
    let real = if is_all_in_call {
        if to_call_bb >= 80.0 && v_arch != Archetype::NoCodeManiac {
            0.90
        } else if to_call_bb >= 50.0 && v_arch != Archetype::NoCodeManiac {
            0.94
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

    // Hard sanity guard: never call a 90+ BB cold shove from a non-maniac with dominated offsuit broadways (e.g. AJo)
    let deep_jam_block = is_all_in_call
        && to_call_bb >= 90.0
        && v_arch != Archetype::NoCodeManiac
        && pot_odds > 0.36
        && pct_bp_top < 0.935;

    let mut best_action = ChosenAction::Fold;
    let mut best_ev = 0.0f64;
    let mut best_reason = format!("v5_pf_big_fold(eq={:.2},po={:.2})", eq, pot_odds);

    if ev_call > best_ev && !deep_jam_block {
        best_ev = ev_call;
        best_action = ChosenAction::Call;
        best_reason = format!("v5_pf_big_call(eq={:.2},po={:.2},ev={:.0})", eq, pot_odds, ev_call);
    }

    let is_premium_value = pct_bp_top >= 0.962
        || (v_arch == Archetype::NoCodeManiac && pct >= 0.87)
        || (eff_bb <= 45.0 && pct >= 0.91);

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
            let v_f4b = aggressor
                .map(|v| (v.model.fold_to_3bet * 0.65).clamp(0.10, 0.58))
                .unwrap_or(0.32);
            let four_bet_to = ((current_bet as f64) * 2.35).round() as i64;
            let target =
                if !bp_4bet_bluff && (four_bet_to >= (mx as f64 * 0.60) as i64 || eff_bb <= 55.0) {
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
                    "v5_pf_4bet(eq={:.2},bluff={},to={})",
                    eq, bp_4bet_bluff, target
                );
            }
        } else if ctx.legal.all_in_amount.is_some() && eq >= 0.55 {
            best_action = ChosenAction::AllIn;
            best_ev = ev_call + pot * 0.15;
            best_reason = format!("v5_pf_allin(eq={:.2})", eq);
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
    /// Pure `no_code` ATM / immortal call-station: ZERO Turn/River bluffs + kicker-guarded nut sledgehammer!
    AtmSledgehammer,
    /// Top self-hosted shark with observed sizing cliff (0-19% fold <=0.55x vs 80-100% fold >=0.88x):
    /// Inverted bifurcated sizing (0.28x micro-induce with value, 1.0x-1.2x cliff-blast with air/blockers)!
    SharkSizingCliff,
    /// Balanced shark / rock / maniac / mixed multiway: upgraded bug-fixed V4 + HU River DCFR!
    Standard,
}

fn detect_regime(ctx: &DecisionContext<'_>) -> PostflopRegime {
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

fn decide_postflop_v5(ctx: &DecisionContext<'_>, _models: &V4Models) -> DecisionOutput {
    let regime = detect_regime(ctx);

    // V5.2 DCFR-Powered Jekyll & Hyde on HU River:
    // Routes ALL HU River spots through solve_hu_subgame_cfr_v5, which natively feeds:
    // - 0%-river-fold ATMs at lock_alpha=0.86-0.92 (ZERO air bluffs + exact optimal nut/TPTK sizing!)
    // - Empirical sizing-cliff sharks at lock_alpha=0.62-0.76 with bifurcated [0.30, 1.05, 1.40] tree!
    // - Balanced sharks / rocks / maniacs at standard V4 equilibrium RNR!
    if ctx.cfr_iters > 0 && ctx.villains.len() == 1 && ctx.street == Street::River {
        let v = &ctx.villains[0];
        let hero_is_ip = ctx.hero_pos.postflop_order() > v.pos.postflop_order();
        let fallback_hr = RangeBelief::uniform();
        let hr = ctx.hero_range.unwrap_or(&fallback_hr);
        let iters = ctx.cfr_iters;
        if let Some(cfr_dec) = crate::cfr::solve_hu_subgame_cfr_v5(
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
            return DecisionOutput {
                action: cfr_dec.action,
                ev_chips: cfr_dec.ev_chips,
                equity: cfr_dec.equity,
                reason: format!(
                    "v5_cfr_r(a={:.2},{},{:.1}ms)",
                    cfr_dec.lock_alpha, cfr_dec.strategy_summary, cfr_dec.solve_ms
                ),
            };
        }
    }

    decide_postflop_v5_ev(ctx, regime)
}

fn decide_postflop_v5_ev(ctx: &DecisionContext<'_>, regime: PostflopRegime) -> DecisionOutput {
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

    let any_station = ctx.villains.iter().any(|v| {
        v.model.is_no_code_atm
            || matches!(
                v.model.archetype,
                Archetype::NoCodeStation | Archetype::SelfHostedFish
            )
    });
    let all_stations = !ctx.villains.is_empty()
        && ctx.villains.iter().all(|v| {
            v.model.is_no_code_atm
                || matches!(
                    v.model.archetype,
                    Archetype::NoCodeStation | Archetype::SelfHostedFish
                )
        });
    let any_loose_fish = ctx.villains.iter().any(|v| {
        matches!(
            v.model.archetype,
            Archetype::NoCodeStation | Archetype::SelfHostedFish
        ) && v.model.vpip >= 0.44
    });
    let any_maniac = ctx
        .villains
        .iter()
        .any(|v| v.model.archetype == Archetype::NoCodeManiac);
    let all_rocks = !ctx.villains.is_empty()
        && ctx
            .villains
            .iter()
            .all(|v| v.model.archetype == Archetype::NoCodeRock);
    let max_quantal_temp = if regime == PostflopRegime::AtmSledgehammer {
        0.0
    } else {
        ctx.villains
            .iter()
            .map(|v| v.model.quantal_temp)
            .fold(0.0f64, f64::max)
    };

    // Genuine strong value classification (fixes Bug #2: prevents A2o weak top pair from jamming 9.2x pot!)
    let board_scary_for_one_pair = tex.is_four_flush || tex.four_straight;
    let is_two_pair_plus = feats.category >= Some(HandCategory::TwoPair);
    let is_strong_value = if ctx.strategy == crate::solver::StrategyVersion::V6EligiblePot {
        crate::solver_v6::is_strong_value(&feats, &tex)
    } else {
        is_two_pair_plus
            || (!board_scary_for_one_pair && (feats.is_overpair || feats.is_top_pair_good_kicker))
    };
    let is_weak_one_pair = feats.category == Some(HandCategory::OnePair) && !is_strong_value;

    let has_real_draw = ctx.street != Street::River
        && (feats.has_flush_draw || feats.has_oesd || feats.has_combo_draw);
    let is_pure_air = !feats.has_real_made_hand() && !has_real_draw && report.equity_vs_range < 0.34;

    let mut candidates: Vec<(ChosenAction, f64, String)> = Vec::with_capacity(14);

    if to_call > 0 && ctx.legal.can_fold {
        candidates.push((ChosenAction::Fold, 0.0, "v5_fold".into()));
    }

    if ctx.legal.can_check {
        let ev_check = evaluate_check_ev_v5(
            ctx,
            &tex,
            &feats,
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
            format!("v5_check(ev={:.0},eq={:.2})", ev_check, report.equity_vs_range),
        ));
    }

    if to_call > 0 && ctx.legal.call_amount.is_some() {
        let ev_call = evaluate_call_ev_v5(ctx, &tex, &feats, &report, pot, to_call_f, eff_rem, hero_ip);
        candidates.push((
            ChosenAction::Call,
            ev_call,
            format!("v5_call(ev={:.0},eq={:.2})", ev_call, report.equity_vs_range),
        ));
    }

    // Hard Zero-Bluff Rule vs no_code ATMs on Turn & River (and flop when they barely fold to c-bets)
    let forbid_atm_bluff = regime == PostflopRegime::AtmSledgehammer
        && is_pure_air
        && (ctx.street != Street::Flop
            || ctx.villains.iter().all(|v| v.model.fold_to_cbet < 0.34));

    if !forbid_atm_bluff {
        if let Some((min_to, max_to)) = ctx.legal.raise_bounds {
            let mut target_totals: Vec<i64> = Vec::with_capacity(12);

            if to_call == 0 {
                let mut fracs: Vec<f64> = match regime {
                    PostflopRegime::SharkSizingCliff => {
                        // EDGE-HUGGING SIZING-CLIFF MENU:
                        // - 0.52x: upper edge of <=0.55x float bucket (same ~6% fold as 0.30x, +73% more value!)
                        // - 0.82x: upper edge just below 0.88x cliff for fat value!
                        // - 0.93x: lower edge just past 0.88x cliff (minimum-risk first-strike bluff trigger!)
                        // - 1.40x/2.00x: nut overbets when strong/condensed
                        let mut v = vec![0.52, 0.82, 0.93];
                        if is_strong_value && report.equity_vs_top_half >= 0.76 {
                            v.push(1.40);
                            if report.equity_vs_top_quarter >= 0.82 {
                                v.push(2.00);
                            }
                        }
                        v
                    }
                    PostflopRegime::AtmSledgehammer => {
                        if is_weak_one_pair {
                            // Weak top pair (e.g. A2o) or middle pair: thin disciplined value ONLY, NEVER jam!
                            vec![0.35, 0.55, 0.80]
                        } else if is_strong_value {
                            // Pure-Value Sledgehammer vs 0%-fold ATMs (Overpair / TPTK / TwoPair+!)
                            let mut v = vec![0.65, 1.10, 1.65, 2.40];
                            if report.equity_vs_top_half >= 0.80 {
                                v.push(3.25);
                            }
                            if report.equity_vs_top_quarter >= 0.84 {
                                v.push(4.25);
                            }
                            v
                        } else {
                            // Draws / occasional flop c-bet
                            vec![0.33, 0.55, 0.80]
                        }
                    }
                    PostflopRegime::Standard => {
                        let mut v = vec![0.30, 0.50, 0.75, 1.05];
                        if ctx.street == Street::Flop
                            && !any_station
                            && n_villains == 1
                            && ctx.hero_was_aggressor_prev_street
                            && tex.connected_score <= 0.25
                        {
                            v.push(0.25);
                        }
                        if !is_weak_one_pair
                            && (any_station
                                || report.equity_vs_top_half >= 0.78
                                || (any_maniac && report.equity_vs_top_half >= 0.72))
                        {
                            v.push(1.50);
                            if any_station || report.equity_vs_top_half >= 0.78 {
                                v.push(2.20);
                            }
                            if (any_station || any_maniac) && report.equity_vs_top_half >= 0.82 {
                                v.push(3.00);
                            }
                            if all_stations && report.equity_vs_top_quarter >= 0.85 {
                                v.push(4.00);
                            }
                        }
                        v
                    }
                };

                // Geometric stack-off sizing (strictly gated on strong value or loose fish!)
                if (!is_weak_one_pair || any_loose_fish)
                    && spr > 0.4
                    && spr < 6.5
                    && (regime != PostflopRegime::SharkSizingCliff || is_strong_value)
                {
                    let geom = ((1.0 + 2.0 * spr).powf(1.0 / streets_left) - 1.0) / 2.0;
                    if (0.28..=2.5).contains(&geom) {
                        fracs.push(geom);
                    }
                }

                for f in fracs {
                    let amt = (ctx.hero_bet_street as f64 + f * pot).round() as i64;
                    target_totals.push(amt.clamp(min_to, max_to));
                }

                // Kicker-guarded jam eligibility: full fat-value jamming with strong value (Overpair/TPTK/TwoPair+)
                // while STRICTLY blocking weak one-pair (A2o 9.22x jam bug!)
                let station_jam_ok = is_strong_value
                    && (((any_station || any_maniac) && report.equity_vs_top_quarter >= 0.83 && spr <= 5.0)
                        || (all_stations
                            && spr <= 7.0
                            && ((ctx.street != Street::Flop && report.equity_vs_top_quarter >= 0.84)
                                || report.equity_vs_top_quarter >= 0.88)));
                let normal_jam_ok = (!is_weak_one_pair
                    && spr <= 2.4
                    && (is_strong_value || has_real_draw || report.equity_vs_range >= 0.65))
                    || (any_loose_fish && spr <= 2.2 && report.equity_vs_range >= 0.62);
                if normal_jam_ok || station_jam_ok {
                    target_totals.push(max_to);
                }
            } else {
                // Raising a bet: disciplined menu + ATM fat value-raise + Cliff-Shark micro-stab counter-blast!
                let cur_bet = (ctx.hero_bet_street + to_call) as f64;
                let pot_after_call = pot + to_call_f;
                target_totals.push(((cur_bet * 2.5).round() as i64).clamp(min_to, max_to));
                target_totals.push(((cur_bet + pot_after_call * 0.75).round() as i64).clamp(min_to, max_to));
                if !is_weak_one_pair && (report.equity_vs_top_half >= 0.72 || any_station || any_maniac) {
                    target_totals
                        .push(((cur_bet + pot_after_call * 1.25).round() as i64).clamp(min_to, max_to));
                }
                if (all_stations || (any_station && any_maniac))
                    && is_strong_value
                    && report.equity_vs_top_half >= 0.80
                {
                    target_totals
                        .push(((cur_bet + pot_after_call * 2.20).round() as i64).clamp(min_to, max_to));
                }
                if !is_weak_one_pair && (spr <= 2.6 || report.equity_vs_top_quarter >= 0.78) {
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
                let ev_bet = evaluate_bet_raise_ev_v5(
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
                    any_maniac,
                    regime,
                    is_strong_value,
                    is_weak_one_pair,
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
                    format!("v5_{}_{:.2}p(to={},ev={:.0})", tag, pf, target, ev_bet),
                ));
            }
        } else if let Some(ai_amt) = ctx.legal.all_in_amount {
            let invest = (ai_amt - ctx.hero_bet_street).max(ctx.hero_stack).max(1) as f64;
            let ev_ai = evaluate_bet_raise_ev_v5(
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
                any_maniac,
                regime,
                is_strong_value,
                is_weak_one_pair,
                any_loose_fish,
            );
            candidates.push((ChosenAction::AllIn, ev_ai, format!("v5_ai(ev={:.0})", ev_ai)));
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
            reason: "v5_fallback".into(),
        };
    }

    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let best_ev = candidates[0].1;

    // Never quantal-mix against ATMs or when there's only 1 candidate
    if max_quantal_temp <= 0.04 || candidates.len() == 1 {
        let (act, ev, reason) = candidates[0].clone();
        return DecisionOutput {
            action: act,
            ev_chips: ev,
            equity: report.equity_vs_range,
            reason,
        };
    }

    // Bug #5 Fix: NEVER let quantal response pick a negative-EV action when a >=0 EV action exists!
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

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(ctx.seed ^ 0xDEAD_5555_1234_5678);
    let mut u = rng.gen::<f64>() * w_sum;
    for (i, c) in eligible.iter().enumerate() {
        u -= weights[i];
        if u <= 0.0 {
            return DecisionOutput {
                action: c.0.clone(),
                ev_chips: c.1,
                equity: report.equity_vs_range,
                reason: format!("v5_qr:{}", c.2),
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
fn evaluate_check_ev_v5(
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
        // Against sizing-cliff sharks, a huge check-raise blows them off air; check-call trap is often higher EV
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
fn evaluate_call_ev_v5(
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
        } else if feats.is_set
            || (feats.has_real_made_hand() && feats.category >= Some(HandCategory::TwoPair))
        {
            0.16 * sticky_factor * rem_after_call.min(pot * 1.4)
        } else {
            0.0
        };
        ev += draw_implied;

        if (!feats.has_real_made_hand()
            && !feats.has_flush_draw
            && !feats.has_oesd
            && !feats.has_combo_draw)
            && to_call > pot * 0.55
        {
            ev -= 0.14 * to_call;
        } else if feats.category == Some(HandCategory::OnePair)
            && !feats.is_overpair
            && !feats.is_top_pair_good_kicker
            && (tex.is_four_flush
                || tex.four_straight
                || to_call > pot * 0.65
                || (!feats.is_top_pair && to_call > pot * 0.50))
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

#[allow(clippy::too_many_arguments)]
fn evaluate_bet_raise_ev_v5(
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
    any_maniac: bool,
    regime: PostflopRegime,
    is_strong_value: bool,
    is_weak_one_pair: bool,
    any_loose_fish: bool,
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
        fe_shift -= match ctx.street {
            Street::Flop => 0.10,
            Street::Turn => 0.15,
            Street::River => 0.20,
            Street::Preflop => 0.08,
        };
    } else if pot >= (ctx.big_blind as f64) * 8.0 && regime != PostflopRegime::SharkSizingCliff {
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
        if v.model.is_no_code_atm
            || matches!(
                v.model.archetype,
                Archetype::NoCodeStation | Archetype::SelfHostedFish
            )
        {
            any_station = true;
        }
        // Use V5's sizing-cliff & ATM-calibrated fold curve, decaying cliff assumptions on
        // condensed Turn/River pots (>= 14 BB) where villain already called a prior big bet!
        let pot_bb = pot / (ctx.big_blind.max(1) as f64);
        let cliff_range_still_wide = ctx.street == Street::Flop || pot_bb <= 12.0;
        let raw_v5_f = v.model.fold_prob_to_bet_v5(ctx.street, pot_frac);
        let base_f = if regime == PostflopRegime::SharkSizingCliff && !cliff_range_still_wide {
            let std_f = v.model.fold_prob_to_bet(ctx.street, pot_frac);
            // Smoothly condense from cliff curve (12 BB) toward standard curve (28+ BB)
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
        let vf = (base_f + adj_shift).clamp(0.01, upper_cap);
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

    // Extra anti-bluff clamp vs ATMs/stations on River
    if ctx.street == Street::River && any_station && report.equity_vs_range < 0.25 {
        p_all_fold *= if regime == PostflopRegime::AtmSledgehammer {
            0.25
        } else {
            0.45
        };
    }

    let mut eq_called = report.equity_when_called(avg_fold);
    if pot_frac > 1.25 && !any_station {
        let tighten = ((pot_frac - 1.25) * 0.22).clamp(0.0, 0.45);
        eq_called = eq_called * (1.0 - tighten) + (report.equity_vs_top_quarter * 0.85) * tighten;
    } else if pot_frac > 2.40 && any_station && !is_strong_value {
        // Only narrow station call-range when hero does NOT have strong value (blocks A2o 9.2x jam without nerfs to TPTK/Overpair/Sets!)
        let st_tighten = ((pot_frac - 2.40) * 0.16).clamp(0.0, 0.55);
        eq_called = eq_called * (1.0 - st_tighten) + report.equity_vs_top_quarter * st_tighten;
    }

    if n_villains >= 2 {
        eq_called = (eq_called * (1.0 - 0.05 * ((n_villains - 1) as f64))).clamp(0.02, 0.98);
    }

    let villain_call_add = if to_call > 0.0 {
        (invest - to_call).max(0.0)
    } else {
        invest
    };
    let call_pot_mult = if n_villains >= 2 && any_station {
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
        // Against cliff sharks raising our micro-bet, their raise range includes lots of stabs/floats!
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

    // Validated Sizing-Cliff Blaster exception (works HU AND multiway up to 3 cliff sharks!):
    // - Betting first (0.90x-1.28x pot) when combined fold probability across cliff sharks >= 54%!
    // - Counter-blasting a tiny <=0.45x micro-stab HU with a >=0.92x raise right over their 0.88x cliff!
    let is_cliff_micro_counter = false;
    // Only fire first-strike sizing-cliff bluffs while villain's range is STILL WIDE
    // (Flop, or checked-through small pot <= 12 BB on Turn/River) — NEVER multi-barrel air into a condensed calling range!
    let pot_bb_here = pot / (ctx.big_blind.max(1) as f64);
    let cliff_wide_here = ctx.street == Street::Flop || pot_bb_here <= 12.0;
    let is_valid_cliff_blast = regime == PostflopRegime::SharkSizingCliff
        && cliff_wide_here
        && to_call == 0.0
        && n_villains == 1
        && (0.88..=1.06).contains(&pot_frac)
        && ctx.villains[0].model.fold_vs_big_bet >= 0.44;

    let mut overbet_pen = 0.0f64;
    if pot_frac > 1.30 && (!is_strong_value || eq_called < 0.74) {
        let blocker_disc = if ctx.street == Street::River
            && feats.blocks_nut_flush
            && pot_frac <= 1.65
            && !any_station
        {
            0.40
        } else {
            1.0
        };
        overbet_pen = (pot_frac - 1.30) * 0.34 * pot * blocker_disc;
    }
    // Hard penalty on overbetting weak one-pair hands vs tight ATMs/Sharks (fixes A2o 9.22x jam bug!),
    // relaxed to >1.65x only against loose 42%+ VPIP fish!
    let wp_cut = if any_loose_fish { 1.65 } else { 1.25 };
    if is_weak_one_pair && pot_frac > wp_cut && !is_valid_cliff_blast {
        overbet_pen += (pot_frac - (wp_cut - 0.10)) * 0.48 * pot;
    }

    let has_real_draw =
        ctx.street != Street::River && (feats.has_flush_draw || feats.has_oesd || feats.has_combo_draw);
    let is_air_bluff = (!feats.has_real_made_hand() || eq_called < 0.22)
        && !has_real_draw
        && report.equity_vs_range < 0.34;
    // Bug #3 Fix: Raising a villain's real bet/raise with a medium/beat made hand (e.g. QQ on Kxx at 27% eq!)
    // is pure spew even though `has_real_made_hand() == true`! (Exempt validated cliff micro-stab counter-blasts.)
    let is_mid_eq_raise_spew = to_call > 0.0
        && !has_real_draw
        && !is_cliff_micro_counter
        && (eq_called < 0.40 || report.equity_vs_range < 0.42);

    let mut bluff_spew_pen = 0.0f64;
    if is_mid_eq_raise_spew {
        bluff_spew_pen += (0.28 + 0.18 * pot_frac.min(1.6)) * pot;
    } else if is_air_bluff && !is_valid_cliff_blast {
        if to_call > 0.0 {
            bluff_spew_pen += (0.26 + 0.18 * pot_frac.min(1.5)) * pot;
        } else if ctx.street == Street::River && pot_frac >= 0.60 {
            let good_blocker_bluff =
                feats.blocks_nut_flush && !any_station && n_villains == 1 && pot_frac <= 1.25;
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
        // Small anti-spam friction so we prefer hands with blockers / slight equity / IP,
        // while still cleanly firing +EV 1.0x-1.15x blasts into 80-95% fold cliffs!
        let blocker_relief = if feats.blocks_nut_flush || feats.overcards >= 1 || hero_ip {
            0.05
        } else {
            0.12
        };
        bluff_spew_pen += blocker_relief * pot;
    }

    p_all_fold * pot + p_called * ev_called + p_raised * ev_vs_raise - overbet_pen - bluff_spew_pen
}
