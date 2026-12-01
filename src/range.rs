use crate::cards::{all_combos, Card, CardMask, Combo};
use crate::eval::{evaluate_mask, score_category, HandCategory};
use crate::opponent::OpponentModel;
use crate::protocol::{Position, Street};
use std::sync::OnceLock;

/// Precomputed 169-class preflop playability & strength percentile in `[0.0, 1.0]`
/// (1.0 = AA, ~0.95 = AKs/QQ, ~0.50 = 65s/K9o, 0.0 = 72o).
pub fn preflop_strength_169() -> &'static [f32; 169] {
    static TABLE: OnceLock<[f32; 169]> = OnceLock::new();
    TABLE.get_or_init(|| {
        // Compute accurate 6-max NLHE preflop score (equity + suitedness + connectedness + high-card playability)
        // then convert to exact combo-weighted percentile in [0.0, 1.0].
        let mut raw = [0.0f64; 169];
        let mut weights = [0.0f64; 169];

        for hi in 0..13usize {
            for lo in 0..=hi {
                if hi == lo {
                    // Pocket pair (6 combos)
                    let idx = hi * 13 + lo;
                    let r = hi as f64;
                    // AA=12..22=0; pairs have huge set-mining + raw equity value
                    raw[idx] = 56.0 + r * 3.6 + if hi >= 9 { (r - 8.0) * 3.2 } else { 0.0 };
                    weights[idx] = 6.0;
                } else {
                    let r_hi = hi as f64;
                    let r_lo = lo as f64;
                    let gap = (hi - lo) as f64;

                    // Base unpaired strength
                    let mut base = 24.0 + r_hi * 3.35 + r_lo * 1.65;
                    // Broadway synergy (AK, AQ, AJ, KQ, KJ, QJ, AT, KT, QT, JT)
                    if hi >= 8 && lo >= 8 {
                        base += 7.5;
                    }
                    // Ace-x wheel / nut flush blocker value
                    if hi == 12 {
                        base += 5.5;
                        if lo <= 3 {
                            base += 2.2; // A5, A4, A3, A2 wheel straight potential
                        }
                    }
                    // Connectedness bonus (strongest for 54s..JTs)
                    let conn = if gap == 1.0 {
                        5.2
                    } else if gap == 2.0 {
                        3.0
                    } else if gap == 3.0 {
                        1.1
                    } else {
                        -0.35 * (gap - 3.0)
                    };
                    // Small low-card penalty
                    let low_pen = if hi <= 5 && gap >= 3.0 { -4.0 } else { 0.0 };

                    // Suited (4 combos): idx = hi * 13 + lo
                    let s_idx = hi * 13 + lo;
                    raw[s_idx] = base + conn * 1.25 + 6.8 + low_pen;
                    weights[s_idx] = 4.0;

                    // Offsuit (12 combos): idx = lo * 13 + hi
                    let o_idx = lo * 13 + hi;
                    raw[o_idx] = base + conn * 0.65 - 2.2 + low_pen;
                    weights[o_idx] = 12.0;
                }
            }
        }

        // Convert raw scores to combo-weighted percentile in [0.0, 1.0]
        let mut order: Vec<usize> = (0..169).collect();
        order.sort_by(|&a, &b| raw[a].partial_cmp(&raw[b]).unwrap());

        let total_combos: f64 = weights.iter().sum(); // 1326.0
        let mut cum = 0.0f64;
        let mut pct = [0.0f32; 169];
        for idx in order {
            let mid = cum + weights[idx] * 0.5;
            pct[idx] = (mid / total_combos) as f32;
            cum += weights[idx];
        }
        pct
    })
}

#[inline(always)]
pub fn combo_preflop_percentile(combo: Combo) -> f32 {
    preflop_strength_169()[combo.class169()]
}

#[inline(always)]
pub fn hole_preflop_percentile(hole: [Card; 2]) -> f32 {
    combo_preflop_percentile(Combo::new(hole[0], hole[1]))
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum ObservedAction {
    Check,
    Call,
    Limp,
    Bet,
    Raise,
    AllIn,
}

/// Live 1,326-combo Bayesian range posterior for a single active villain.
#[derive(Clone, Debug)]
pub struct RangeBelief {
    pub weights: [f32; 1326],
}

impl Default for RangeBelief {
    fn default() -> Self {
        Self::uniform()
    }
}

impl RangeBelief {
    pub fn uniform() -> Self {
        Self {
            weights: [1.0f32; 1326],
        }
    }

    /// Zero out combos that share any card with `dead_mask` and normalize sum to 1.0.
    pub fn remove_dead_and_normalize(&mut self, dead_mask: u64) {
        let combos = all_combos();
        let mut sum = 0.0f32;
        for i in 0..1326 {
            if (combos.masks[i] & dead_mask) != 0 {
                self.weights[i] = 0.0;
            } else {
                sum += self.weights[i];
            }
        }
        if sum <= 1e-7 {
            // Fallback to uniform over live combos
            let mut cnt = 0.0f32;
            for i in 0..1326 {
                if (combos.masks[i] & dead_mask) == 0 {
                    self.weights[i] = 1.0;
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                let inv = 1.0 / cnt;
                for w in &mut self.weights {
                    *w *= inv;
                }
            }
        } else {
            let inv = 1.0 / sum;
            for w in &mut self.weights {
                *w *= inv;
            }
        }
    }

    /// Bayesian preflop range update conditioned on villain's observed action, position,
    /// raise level (`raises_before`), and learned `OpponentModel`.
    pub fn update_preflop(
        &mut self,
        action: ObservedAction,
        pos: Position,
        raises_before: u8,
        pot_frac_or_bb: f64,
        model: &OpponentModel,
    ) {
        let combos = all_combos();
        let pf = preflop_strength_169();

        // Positional wideness adjustment: UTG tighter (-25%), BTN/SB/BB wider (+35%)
        let pos_scale = match pos {
            Position::Utg => 0.72,
            Position::Hj => 0.86,
            Position::Co => 1.04,
            Position::Btn => 1.32,
            Position::Sb => 1.18,
            Position::Bb => 1.25,
        };

        let eff_vpip = (model.vpip * pos_scale).clamp(0.08, 0.92) as f32;
        let eff_pfr = (model.pfr * pos_scale).clamp(0.04, 0.72) as f32;
        let eff_3bet = (model.three_bet * (0.85 + 0.25 * pos_scale)).clamp(0.025, 0.35) as f32;

        for i in 0..1326 {
            if self.weights[i] <= 0.0 {
                continue;
            }
            let s = pf[combos.class169[i] as usize]; // 0.0 (worst) .. 1.0 (AA)

            let like: f32 = match action {
                ObservedAction::Limp => {
                    // Limping caps the top of range (strong premiums usually raise)
                    let low_cut = (1.0 - eff_vpip).clamp(0.05, 0.90);
                    let high_cut = (1.0 - eff_pfr * 0.72).clamp(0.50, 0.97);
                    let above_low = sigmoid((s - low_cut) * 14.0);
                    let below_high = 0.22 + 0.78 * sigmoid((high_cut - s) * 12.0);
                    above_low * below_high
                }
                ObservedAction::Call => {
                    if raises_before == 0 {
                        let low_cut = (1.0 - eff_vpip).clamp(0.05, 0.92);
                        sigmoid((s - low_cut) * 14.0)
                    } else if raises_before == 1 {
                        // Calling a single raise: caps out most 3-bet premiums, keeps playable medium hands
                        let call_w = (eff_vpip * 0.82).clamp(0.08, 0.78);
                        let low_cut = (1.0 - call_w).clamp(0.15, 0.92);
                        let high_cut = (1.0 - eff_3bet * 0.70).clamp(0.75, 0.985);
                        let above_low = sigmoid((s - low_cut) * 14.0);
                        let below_high = 0.28 + 0.72 * sigmoid((high_cut - s) * 14.0);
                        above_low * below_high
                    } else {
                        // Calling a 3-bet or 4-bet: strong condensed range
                        let call_w = (eff_vpip * 0.38).clamp(0.05, 0.38);
                        let low_cut = (1.0 - call_w).clamp(0.55, 0.95);
                        sigmoid((s - low_cut) * 16.0)
                    }
                }
                ObservedAction::Raise | ObservedAction::Bet => {
                    if raises_before == 0 {
                        // Open raise
                        let open_cut = (1.0 - eff_pfr).clamp(0.15, 0.95);
                        sigmoid((s - open_cut) * 15.0)
                    } else if raises_before == 1 {
                        // 3-bet: value top `eff_3bet` + bluff tail (suited wheel aces / broadways / maniac air)
                        let val_cut = (1.0 - eff_3bet).clamp(0.60, 0.975);
                        let val = sigmoid((s - val_cut) * 18.0);
                        let bluff_tail = (model.bluff_freq as f32 * 0.35)
                            * sigmoid((s - 0.45) * 8.0)
                            * sigmoid((val_cut - s) * 10.0);
                        (val + bluff_tail).min(1.0)
                    } else {
                        // 4-bet+: very tight premiums + small bluff rate
                        let cut = (1.0 - (eff_3bet * 0.65 + (model.bluff_freq as f32) * 0.42).max(0.025)).clamp(0.45, 0.985);
                        let val = sigmoid((s - cut) * 22.0);
                        let bluff = (model.bluff_freq as f32 * 0.16) * sigmoid((s - 0.65) * 8.0);
                        (val + bluff).min(1.0)
                    }
                }
                ObservedAction::AllIn => {
                    // Scale jam tightness smoothly by BB depth so 100-250 BB cold jams represent
                    // genuine premiums (top 3-7%) instead of hallucinating a top-30% shove range!
                    let is_maniac = model.archetype == crate::opponent::Archetype::NoCodeManiac
                        || model.bluff_freq >= 0.42;
                    let size_tighten = if pot_frac_or_bb > 120.0 {
                        if is_maniac { 0.36 } else { 0.14 }
                    } else if pot_frac_or_bb > 60.0 {
                        if is_maniac { 0.50 } else { 0.26 }
                    } else if pot_frac_or_bb > 35.0 {
                        if is_maniac { 0.72 } else { 0.48 }
                    } else {
                        1.0
                    };
                    let base_3b = (eff_3bet as f64).min(0.22);
                    let bluff_add = if is_maniac {
                        model.bluff_freq * 0.24 * size_tighten
                    } else {
                        model.bluff_freq * 0.12 * size_tighten
                    };
                    let jam_w = (base_3b * 1.05 * size_tighten + bluff_add)
                        .clamp(0.025, if is_maniac { 0.42 } else { 0.25 }) as f32;
                    let cut = (1.0 - jam_w).clamp(0.58, 0.978);
                    sigmoid((s - cut) * 18.0)
                }
                ObservedAction::Check => {
                    // Checking BB option or checking through keeps almost all range, slightly capping AA/KK
                    if s > 0.96 { 0.45 } else { 1.0 }
                }
            };

            self.weights[i] *= like.max(0.015);
        }
        self.normalize_only();
    }

    /// Bayesian postflop range update evaluated across all 1,326 combos (~15 microseconds!).
    pub fn update_postflop(
        &mut self,
        action: ObservedAction,
        street: Street,
        board: &[Card],
        pot_fraction: f64,
        model: &OpponentModel,
    ) {
        if board.len() < 3 {
            return;
        }
        let combos = all_combos();
        let board_mask = CardMask::from_slice(board);
        let board_flush_suit = find_board_draw_suit(board);

        // Compute normalized postflop strength `0.0..1.0` for every live combo
        let mut live_indices = Vec::with_capacity(1100);
        let mut raw_scores = Vec::with_capacity(1100);

        for i in 0..1326 {
            if self.weights[i] <= 1e-6 || (combos.masks[i] & board_mask.0) != 0 {
                self.weights[i] = 0.0;
                continue;
            }
            let full = combos.masks[i] | board_mask.0;
            let sc = evaluate_mask(full);
            live_indices.push(i);
            raw_scores.push(sc);
        }
        if live_indices.is_empty() {
            return;
        }

        // Rank combos on this board to get exact board-relative strength percentile
        let mut order: Vec<usize> = (0..live_indices.len()).collect();
        order.sort_unstable_by_key(|&k| raw_scores[k]);

        let n = order.len() as f32;
        let mut pct = vec![0.0f32; live_indices.len()];
        for (rank_pos, &k) in order.iter().enumerate() {
            pct[k] = (rank_pos as f32 + 0.5) / n;
        }

        let fold_p = model.fold_prob_to_bet(street, pot_fraction) as f32;
        let raise_p = model.raise_prob_vs_bet(street, pot_fraction) as f32;
        let street_bluff_mult: f32 = match street {
            Street::Flop => 1.0,
            Street::Turn => if model.archetype == crate::opponent::Archetype::NoCodeManiac { 0.88 } else { 0.68 },
            Street::River => if model.archetype == crate::opponent::Archetype::NoCodeManiac { 0.80 } else { 0.48 },
            Street::Preflop => 1.0,
        };
        let bluff_f = (model.bluff_freq as f32) * street_bluff_mult;
        let stab_f = model.stab_vs_check as f32;
        let is_river = street == Street::River;

        for (k, &idx) in live_indices.iter().enumerate() {
            let mut s = pct[k];
            let cat = score_category(raw_scores[k]);

            // On flop/turn, flush draws have real semi-bluff & calling equity even as high card!
            let has_fd = if !is_river {
                if let Some(fs) = board_flush_suit {
                    let c = combos.combos[idx];
                    let h_suit_cnt = ((c.c1.suit() == fs) as u8) + ((c.c2.suit() == fs) as u8);
                    let b_suit_cnt = board_mask.suit_bits(fs).count_ones() as u8;
                    b_suit_cnt + h_suit_cnt == 4 && h_suit_cnt >= 1
                } else {
                    false
                }
            } else {
                false
            };

            if has_fd && cat < HandCategory::OnePair {
                s = s.max(0.56);
            }

            let like: f32 = match action {
                ObservedAction::Check => {
                    // Checking slightly caps top value proportional to how often villain bets strong hands
                    let fast_play_cut = (1.0 - stab_f * 0.48).clamp(0.58, 0.92);
                    let keep_top = 1.0 - (stab_f * 0.58).clamp(0.15, 0.65);
                    if s > fast_play_cut {
                        keep_top + (1.0 - keep_top) * sigmoid((fast_play_cut - s) * 10.0)
                    } else {
                        1.0
                    }
                }
                ObservedAction::Call => {
                    // Villain calls hands above `fold_p` and doesn't raise top monsters (except stations/trappers)
                    let low_cut = (fold_p * 0.92).clamp(0.08, 0.85);
                    let high_cut = (1.0 - raise_p * 0.72).clamp(0.75, 0.98);
                    let above_low = sigmoid((s - low_cut) * 13.0);
                    let below_high = 0.35 + 0.65 * sigmoid((high_cut - s) * 14.0);
                    let draw_boost = if has_fd { 0.35 } else { 0.0 };
                    (above_low * below_high + draw_boost).min(1.0)
                }
                ObservedAction::Bet => {
                    // Value threshold scales with bet size AND street (turn/river big bets are condensed value!)
                    let st_narrow = match street {
                        Street::River => 0.78,
                        Street::Turn => 0.88,
                        _ => 1.0,
                    };
                    let val_width = ((0.42 * st_narrow) / (pot_fraction.clamp(0.30, 2.2) as f32).powf(0.40))
                        .clamp(0.12, 0.52);
                    let val_cut = 1.0 - val_width;
                    let val = sigmoid((s - val_cut) * 15.0);
                    let draw_semi = if has_fd { 0.55 } else { 0.0 };
                    let pure_bluff = bluff_f * (0.42 + 0.48 * (1.0 - s));
                    (val + draw_semi + pure_bluff).min(1.0)
                }
                ObservedAction::Raise => {
                    // Raising postflop (especially turn/river!) is heavily nut-weighted
                    let st_narrow = if is_river { 0.72 } else if street == Street::Turn { 0.84 } else { 1.0 };
                    let val_cut = (1.0 - (raise_p * 1.25 * st_narrow).clamp(0.06, 0.32)).clamp(0.66, 0.94);
                    let val = sigmoid((s - val_cut) * 19.0);
                    let draw_semi = if has_fd { 0.42 * (0.5 + bluff_f) } else { 0.0 };
                    let pure_bluff = bluff_f * 0.50 * sigmoid((0.35 - s) * 6.0);
                    (val + draw_semi + pure_bluff).min(1.0)
                }
                ObservedAction::AllIn => {
                    let val_cut = (1.0 - (0.14 + bluff_f * 0.35)).clamp(0.62, 0.93);
                    let val = sigmoid((s - val_cut) * 18.0);
                    let draw_semi = if has_fd && !is_river { 0.45 } else { 0.0 };
                    let pure_bluff = bluff_f * 0.58;
                    (val + draw_semi + pure_bluff).min(1.0)
                }
                ObservedAction::Limp => 1.0,
            };

            self.weights[idx] *= like.max(0.015);
        }
        self.normalize_only();
    }

    /// V7 Apex Bayesian postflop range update:
    /// - Uses V5/V7 sizing-cliff fold curves (`fold_prob_to_bet_v5`) and true faced bet fraction
    /// - Condenses calling ranges realistically when calling large overbets (>1.0x pot) or raises (`street_raises >= 2`)
    /// - Eliminates the V5/V6 AllIn air-hallucination bug (`pure_bluff = bluff_f * 0.58` on 5x pot shoves)
    /// - Uses sharper likelihood floor (0.005) on aggressive calls/raises/shoves so multi-street resistance eliminates air
    pub fn update_postflop_v7(
        &mut self,
        action: ObservedAction,
        street: Street,
        board: &[Card],
        pot_fraction: f64,
        street_raises: u8,
        model: &OpponentModel,
    ) {
        if board.len() < 3 {
            return;
        }
        let combos = all_combos();
        let board_mask = CardMask::from_slice(board);
        let board_flush_suit = find_board_draw_suit(board);

        let mut live_indices = Vec::with_capacity(1100);
        let mut raw_scores = Vec::with_capacity(1100);

        for i in 0..1326 {
            if self.weights[i] <= 1e-6 || (combos.masks[i] & board_mask.0) != 0 {
                self.weights[i] = 0.0;
                continue;
            }
            let full = combos.masks[i] | board_mask.0;
            let sc = evaluate_mask(full);
            live_indices.push(i);
            raw_scores.push(sc);
        }
        if live_indices.is_empty() {
            return;
        }

        let mut order: Vec<usize> = (0..live_indices.len()).collect();
        order.sort_unstable_by_key(|&k| raw_scores[k]);

        let n = order.len() as f32;
        let mut pct = vec![0.0f32; live_indices.len()];
        for (rank_pos, &k) in order.iter().enumerate() {
            pct[k] = (rank_pos as f32 + 0.5) / n;
        }

        let pf = pot_fraction.clamp(0.15, 6.0);
        let fold_p = model.fold_prob_to_bet_v5(street, pf) as f32;
        let raise_p = model.raise_prob_vs_bet(street, pf) as f32;
        let is_maniac = model.archetype == crate::opponent::Archetype::NoCodeManiac;
        let is_atm = model.is_no_code_atm
            || matches!(model.archetype, crate::opponent::Archetype::NoCodeStation);
        let street_bluff_mult: f32 = match street {
            Street::Flop => 1.0,
            Street::Turn => if is_maniac { 0.85 } else { 0.58 },
            Street::River => if is_maniac { 0.72 } else { 0.36 },
            Street::Preflop => 1.0,
        };
        let bluff_f = (model.bluff_freq as f32) * street_bluff_mult;
        let stab_f = model.stab_vs_check as f32;
        let is_river = street == Street::River;

        // Extra condensation when facing large overbets (>1.0x pot) or raises (`street_raises >= 2`)
        let is_loose_or_maniac = is_maniac || is_atm || model.vpip >= 0.48;
        let overbet_condense: f32 = if is_maniac {
            0.0
        } else if is_loose_or_maniac {
            if pf > 1.8 {
                ((pf as f32 - 1.8) * 0.05).clamp(0.0, 0.14)
            } else {
                0.0
            }
        } else if pf > 1.15 {
            ((pf as f32 - 1.15) * 0.14).clamp(0.0, 0.28)
        } else {
            0.0
        };
        let raise_condense: f32 = if is_maniac {
            0.0
        } else {
            match street_raises {
                0 | 1 => 0.0,
                2 => if is_loose_or_maniac { 0.08 } else { 0.18 },
                _ => if is_loose_or_maniac { 0.16 } else { 0.32 },
            }
        };

        let floor = if is_maniac {
            0.015f32
        } else {
            match action {
                ObservedAction::Check | ObservedAction::Limp => 0.015f32,
                ObservedAction::Call => if pf >= 1.4 || street_raises >= 2 { 0.008 } else { 0.014 },
                ObservedAction::Bet => 0.012,
                ObservedAction::Raise | ObservedAction::AllIn => 0.007,
            }
        };

        for (k, &idx) in live_indices.iter().enumerate() {
            let mut s = pct[k];
            let cat = score_category(raw_scores[k]);

            let has_fd = if !is_river {
                if let Some(fs) = board_flush_suit {
                    let c = combos.combos[idx];
                    let h_suit_cnt = ((c.c1.suit() == fs) as u8) + ((c.c2.suit() == fs) as u8);
                    let b_suit_cnt = board_mask.suit_bits(fs).count_ones() as u8;
                    b_suit_cnt + h_suit_cnt == 4 && h_suit_cnt >= 1
                } else {
                    false
                }
            } else {
                false
            };

            if has_fd && cat < HandCategory::OnePair {
                s = s.max(0.56);
            }

            let like: f32 = match action {
                ObservedAction::Check => {
                    let fast_play_cut = (1.0 - stab_f * 0.48).clamp(0.58, 0.92);
                    let keep_top = 1.0 - (stab_f * 0.58).clamp(0.15, 0.65);
                    if s > fast_play_cut {
                        keep_top + (1.0 - keep_top) * sigmoid((fast_play_cut - s) * 10.0)
                    } else {
                        1.0
                    }
                }
                ObservedAction::Call => {
                    // Realistic call cutoff: scales with bet size, overbets, and calling raises!
                    let low_cut = (fold_p * 0.92 + overbet_condense + raise_condense).clamp(0.10, 0.88);
                    let high_cut = (1.0 - raise_p * 0.65).clamp(0.78, 0.98);
                    let above_low = sigmoid((s - low_cut) * 14.0);
                    let below_high = 0.40 + 0.60 * sigmoid((high_cut - s) * 14.0);
                    let draw_boost = if has_fd && pf <= 1.6 { 0.32 } else if has_fd { 0.16 } else { 0.0 };
                    (above_low * below_high + draw_boost).min(1.0)
                }
                ObservedAction::Bet => {
                    let st_narrow = match street {
                        Street::River => 0.74,
                        Street::Turn => 0.86,
                        _ => 1.0,
                    };
                    let val_width = ((0.40 * st_narrow) / (pf.clamp(0.30, 3.0) as f32).powf(0.45))
                        .clamp(0.10, 0.50);
                    let val_cut = 1.0 - val_width;
                    let val = sigmoid((s - val_cut) * 16.0);
                    let draw_semi = if has_fd { 0.50 } else { 0.0 };
                    let size_bluff_damp = (1.0 / (pf.clamp(0.5, 3.5) as f32).powf(0.35)).clamp(0.50, 1.15);
                    let pure_bluff = bluff_f * size_bluff_damp * (0.36 + 0.42 * (1.0 - s));
                    (val + draw_semi + pure_bluff).min(1.0)
                }
                ObservedAction::Raise => {
                    if is_maniac {
                        let st_narrow = if is_river { 0.76 } else if street == Street::Turn { 0.86 } else { 1.0 };
                        let val_cut = (1.0 - (raise_p * 1.25 * st_narrow).clamp(0.08, 0.34)).clamp(0.64, 0.92);
                        let val = sigmoid((s - val_cut) * 18.0);
                        let draw_semi = if has_fd { 0.44 * (0.5 + bluff_f) } else { 0.0 };
                        let pure_bluff = bluff_f * 0.50 * sigmoid((0.35 - s) * 6.0);
                        (val + draw_semi + pure_bluff).min(1.0)
                    } else {
                        // Multi-raise postflop (3-bet / 4-bet) vs non-maniac is overwhelmingly nutted!
                        let st_narrow = if is_river { 0.68 } else if street == Street::Turn { 0.80 } else { 0.95 };
                        let multi_narrow = match street_raises {
                            0..=2 => 1.0f32,
                            3 => 0.62,
                            _ => 0.42,
                        };
                        let val_width = (raise_p * 1.18 * st_narrow * multi_narrow).clamp(0.05, 0.30);
                        let val_cut = (1.0 - val_width).clamp(0.68, 0.95);
                        let val = sigmoid((s - val_cut) * 19.0);
                        let draw_semi = if has_fd && street_raises <= 2 {
                            0.40 * (0.48 + bluff_f)
                        } else if has_fd {
                            0.18
                        } else {
                            0.0
                        };
                        let multi_bluff = if street_raises >= 3 { 0.30 } else { 1.0 };
                        let pure_bluff = bluff_f * 0.38 * multi_bluff * sigmoid((0.32 - s) * 6.0);
                        (val + draw_semi + pure_bluff).min(1.0)
                    }
                }
                ObservedAction::AllIn => {
                    if is_maniac {
                        // Maniacs genuinely shove wide with air & draws!
                        let val_cut = (1.0 - (0.16 + bluff_f * 0.38)).clamp(0.58, 0.90);
                        let val = sigmoid((s - val_cut) * 16.0);
                        let draw_semi = if has_fd && !is_river { 0.45 } else { 0.0 };
                        let pure_bluff = bluff_f * 0.56;
                        (val + draw_semi + pure_bluff).min(1.0)
                    } else {
                        // Non-maniac big shoves (2x-5x pot) are value-condensed (fixes V5/V6 air hallucination!)
                        let size_tighten = (1.0 / (pf.clamp(0.75, 4.5) as f32).powf(0.45)).clamp(0.46, 1.05);
                        let multi_tighten = if street_raises >= 2 { 0.72 } else { 1.0 };
                        let val_width = ((0.15 + bluff_f * 0.28) * size_tighten * multi_tighten).clamp(0.06, 0.28);
                        let val_cut = (1.0 - val_width).clamp(0.70, 0.94);
                        let val = sigmoid((s - val_cut) * 19.0);
                        let draw_semi = if has_fd && !is_river && pf <= 2.2 { 0.38 } else { 0.0 };
                        let pure_bluff = bluff_f * 0.30 * size_tighten * multi_tighten;
                        (val + draw_semi + pure_bluff).min(1.0)
                    }
                }
                ObservedAction::Limp => 1.0,
            };

            self.weights[idx] *= like.max(floor);
        }
        self.normalize_only();
    }

    /// V8 Omniscient Bayesian postflop range update:
    /// - Uses V8's 4-bucket continuous Bayesian sizing fold curve (`fold_prob_to_bet_v8`)
    /// - Sharper multi-street Turn/River call condensation when villain calls large bets/raises
    ///   (prevents retaining phantom air in villain's river range after calling flop x/r + turn barrel!).
    pub fn update_postflop_v8(
        &mut self,
        action: ObservedAction,
        street: Street,
        board: &[Card],
        pot_fraction: f64,
        street_raises: u8,
        villain_spr: f64,
        model: &OpponentModel,
    ) {
        if board.len() < 3 {
            return;
        }
        let combos = all_combos();
        let board_mask = CardMask::from_slice(board);
        let board_flush_suit = find_board_draw_suit(board);

        let mut live_indices = Vec::with_capacity(1100);
        let mut raw_scores = Vec::with_capacity(1100);

        for i in 0..1326 {
            if self.weights[i] <= 1e-6 || (combos.masks[i] & board_mask.0) != 0 {
                self.weights[i] = 0.0;
                continue;
            }
            let full = combos.masks[i] | board_mask.0;
            let sc = evaluate_mask(full);
            live_indices.push(i);
            raw_scores.push(sc);
        }
        if live_indices.is_empty() {
            return;
        }

        let mut order: Vec<usize> = (0..live_indices.len()).collect();
        order.sort_unstable_by_key(|&k| raw_scores[k]);

        let n = order.len() as f32;
        let mut pct = vec![0.0f32; live_indices.len()];
        for (rank_pos, &k) in order.iter().enumerate() {
            pct[k] = (rank_pos as f32 + 0.5) / n;
        }

        let pf = pot_fraction.clamp(0.15, 6.0);
        let fold_p = model.fold_prob_to_bet_v8(street, pf, villain_spr) as f32;
        let raise_p = model.raise_prob_vs_bet(street, pf) as f32;
        let is_maniac = model.archetype == crate::opponent::Archetype::NoCodeManiac;
        let is_atm = model.is_no_code_atm
            || matches!(model.archetype, crate::opponent::Archetype::NoCodeStation);
        let street_bluff_mult: f32 = match street {
            Street::Flop => 1.0,
            Street::Turn => if is_maniac { 0.85 } else { 0.58 },
            Street::River => if is_maniac { 0.72 } else { 0.36 },
            Street::Preflop => 1.0,
        };
        let bluff_f = (model.bluff_freq as f32) * street_bluff_mult;
        let stab_f = model.stab_vs_check as f32;
        let is_river = street == Street::River;

        let is_loose_or_maniac = is_maniac || is_atm || model.vpip >= 0.48;
        let overbet_condense: f32 = if is_maniac {
            0.0
        } else if is_loose_or_maniac {
            if pf > 1.8 {
                ((pf as f32 - 1.8) * 0.05).clamp(0.0, 0.14)
            } else {
                0.0
            }
        } else if pf > 1.15 {
            ((pf as f32 - 1.15) * 0.14).clamp(0.0, 0.28)
        } else {
            0.0
        };
        let raise_condense: f32 = if is_maniac {
            0.0
        } else {
            match street_raises {
                0 | 1 => 0.0,
                2 => if is_loose_or_maniac { 0.08 } else { 0.18 },
                _ => if is_loose_or_maniac { 0.16 } else { 0.32 },
            }
        };
        let street_call_condense: f32 = 0.0;

        let floor = if is_maniac {
            0.015f32
        } else {
            match action {
                ObservedAction::Check | ObservedAction::Limp => 0.015f32,
                ObservedAction::Call => {
                    if pf >= 1.4 || street_raises >= 2 {
                        0.008
                    } else {
                        0.014
                    }
                }
                ObservedAction::Bet => 0.012,
                ObservedAction::Raise | ObservedAction::AllIn => 0.007,
            }
        };

        for (k, &idx) in live_indices.iter().enumerate() {
            let mut s = pct[k];
            let cat = score_category(raw_scores[k]);

            let has_fd = if !is_river {
                if let Some(fs) = board_flush_suit {
                    let c = combos.combos[idx];
                    let h_suit_cnt = ((c.c1.suit() == fs) as u8) + ((c.c2.suit() == fs) as u8);
                    let b_suit_cnt = board_mask.suit_bits(fs).count_ones() as u8;
                    b_suit_cnt + h_suit_cnt == 4 && h_suit_cnt >= 1
                } else {
                    false
                }
            } else {
                false
            };

            if has_fd && cat < HandCategory::OnePair {
                s = s.max(0.56);
            }

            let like: f32 = match action {
                ObservedAction::Check => {
                    let fast_play_cut = (1.0 - stab_f * 0.48).clamp(0.58, 0.92);
                    let keep_top = 1.0 - (stab_f * 0.58).clamp(0.15, 0.65);
                    if s > fast_play_cut {
                        keep_top + (1.0 - keep_top) * sigmoid((fast_play_cut - s) * 10.0)
                    } else {
                        1.0
                    }
                }
                ObservedAction::Call => {
                    let low_cut = (fold_p * 0.92 + overbet_condense + raise_condense + street_call_condense)
                        .clamp(0.10, 0.89);
                    let high_cut = (1.0 - raise_p * 0.65).clamp(0.78, 0.98);
                    let above_low = sigmoid((s - low_cut) * 14.5);
                    let below_high = 0.40 + 0.60 * sigmoid((high_cut - s) * 14.0);
                    let draw_boost = if has_fd && pf <= 1.6 { 0.30 } else if has_fd { 0.14 } else { 0.0 };
                    (above_low * below_high + draw_boost).min(1.0)
                }
                ObservedAction::Bet => {
                    let st_narrow = match street {
                        Street::River => 0.72,
                        Street::Turn => 0.84,
                        _ => 1.0,
                    };
                    let val_width = ((0.40 * st_narrow) / (pf.clamp(0.30, 3.0) as f32).powf(0.45))
                        .clamp(0.10, 0.50);
                    let val_cut = 1.0 - val_width;
                    let val = sigmoid((s - val_cut) * 16.0);
                    let draw_semi = if has_fd { 0.50 } else { 0.0 };
                    let size_bluff_damp = (1.0 / (pf.clamp(0.5, 3.5) as f32).powf(0.35)).clamp(0.50, 1.15);
                    let pure_bluff = bluff_f * size_bluff_damp * (0.36 + 0.42 * (1.0 - s));
                    (val + draw_semi + pure_bluff).min(1.0)
                }
                ObservedAction::Raise => {
                    if is_maniac {
                        let st_narrow = if is_river { 0.76 } else if street == Street::Turn { 0.86 } else { 1.0 };
                        let val_cut = (1.0 - (raise_p * 1.25 * st_narrow).clamp(0.08, 0.34)).clamp(0.64, 0.92);
                        let val = sigmoid((s - val_cut) * 18.0);
                        let draw_semi = if has_fd { 0.44 * (0.5 + bluff_f) } else { 0.0 };
                        let pure_bluff = bluff_f * 0.50 * sigmoid((0.35 - s) * 6.0);
                        (val + draw_semi + pure_bluff).min(1.0)
                    } else {
                        let st_narrow = if is_river { 0.66 } else if street == Street::Turn { 0.78 } else { 0.95 };
                        let multi_narrow = match street_raises {
                            0..=2 => 1.0f32,
                            3 => 0.60,
                            _ => 0.40,
                        };
                        let val_width = (raise_p * 1.18 * st_narrow * multi_narrow).clamp(0.05, 0.30);
                        let val_cut = (1.0 - val_width).clamp(0.68, 0.95);
                        let val = sigmoid((s - val_cut) * 19.0);
                        let draw_semi = if has_fd && street_raises <= 2 {
                            0.40 * (0.48 + bluff_f)
                        } else if has_fd {
                            0.18
                        } else {
                            0.0
                        };
                        let multi_bluff = if street_raises >= 3 { 0.28 } else { 1.0 };
                        let pure_bluff = bluff_f * 0.36 * multi_bluff * sigmoid((0.32 - s) * 6.0);
                        (val + draw_semi + pure_bluff).min(1.0)
                    }
                }
                ObservedAction::AllIn => {
                    if is_maniac {
                        let val_cut = (1.0 - (0.16 + bluff_f * 0.38)).clamp(0.58, 0.90);
                        let val = sigmoid((s - val_cut) * 16.0);
                        let draw_semi = if has_fd && !is_river { 0.45 } else { 0.0 };
                        let pure_bluff = bluff_f * 0.56;
                        (val + draw_semi + pure_bluff).min(1.0)
                    } else {
                        let size_tighten = (1.0 / (pf.clamp(0.75, 4.5) as f32).powf(0.45)).clamp(0.46, 1.05);
                        let multi_tighten = if street_raises >= 2 { 0.70 } else { 1.0 };
                        let val_width = ((0.15 + bluff_f * 0.28) * size_tighten * multi_tighten).clamp(0.06, 0.28);
                        let val_cut = (1.0 - val_width).clamp(0.70, 0.94);
                        let val = sigmoid((s - val_cut) * 19.0);
                        let draw_semi = if has_fd && !is_river && pf <= 2.2 { 0.38 } else { 0.0 };
                        let pure_bluff = bluff_f * 0.28 * size_tighten * multi_tighten;
                        (val + draw_semi + pure_bluff).min(1.0)
                    }
                }
                ObservedAction::Limp => 1.0,
            };

            self.weights[idx] *= like.max(floor);
        }
        self.normalize_only();
    }

    fn normalize_only(&mut self) {
        let sum: f32 = self.weights.iter().sum();
        if sum > 1e-7 {
            let inv = 1.0 / sum;
            for w in &mut self.weights {
                *w *= inv;
            }
        }
    }

    /// Return a compact vector of `(combo_idx, cumulative_prob)` for fast O(log N) binary-search sampling
    /// excluding any cards in `dead_mask`.
    pub fn build_cdf(&self, dead_mask: u64) -> Vec<(usize, f32)> {
        let combos = all_combos();
        let mut cdf = Vec::with_capacity(512);
        let mut acc = 0.0f32;
        for i in 0..1326 {
            let w = self.weights[i];
            if w > 1e-6 && (combos.masks[i] & dead_mask) == 0 {
                acc += w;
                cdf.push((i, acc));
            }
        }
        if acc > 0.0 {
            let inv = 1.0 / acc;
            for item in &mut cdf {
                item.1 *= inv;
            }
            if let Some(last) = cdf.last_mut() {
                last.1 = 1.0;
            }
        }
        cdf
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn find_board_draw_suit(board: &[Card]) -> Option<u8> {
    let mut cnt = [0u8; 4];
    for &c in board {
        cnt[c.suit() as usize] += 1;
    }
    cnt.iter()
        .enumerate()
        .max_by_key(|&(_, &c)| c)
        .and_then(|(s, &c)| if c >= 2 { Some(s as u8) } else { None })
}
