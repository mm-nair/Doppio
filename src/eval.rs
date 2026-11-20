use crate::cards::{Card, CardMask};
use std::sync::OnceLock;

/// Hand category in ascending strength order (0..=8).
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
#[repr(u8)]
pub enum HandCategory {
    HighCard = 0,
    OnePair = 1,
    TwoPair = 2,
    Trips = 3,
    Straight = 4,
    Flush = 5,
    FullHouse = 6,
    Quads = 7,
    StraightFlush = 8,
}

/// Packed hand score:
/// - Bits 20..24: category (0..8)
/// - Bits 0..20: tie-breaker ranks (five 4-bit nibbles, MSB = primary rank)
/// Larger `u32` strictly means stronger poker hand.
pub type HandScore = u32;

#[inline(always)]
pub const fn score_category(score: HandScore) -> HandCategory {
    match score >> 20 {
        0 => HandCategory::HighCard,
        1 => HandCategory::OnePair,
        2 => HandCategory::TwoPair,
        3 => HandCategory::Trips,
        4 => HandCategory::Straight,
        5 => HandCategory::Flush,
        6 => HandCategory::FullHouse,
        7 => HandCategory::Quads,
        _ => HandCategory::StraightFlush,
    }
}

struct EvalTables {
    /// For any 13-bit rank mask: 0 if no straight, else `(4 << 20) | high_rank`
    /// where `high_rank` is 3 for wheel (A-2-3-4-5) up to 12 for broadway (T-J-Q-K-A).
    straight: [u32; 8192],
    /// For any 13-bit suit mask with >= 5 bits: exact StraightFlush or Flush score.
    flush: [u32; 8192],
    /// For any 13-bit rank mask: highest rank index (0..12), or 0 if empty.
    top1: [u8; 8192],
    /// Top 2 ranks packed as `(r1 << 4) | r2`, and bitmask of top 2 ranks.
    top2: [u16; 8192],
    top2_mask: [u16; 8192],
    /// Top 3 ranks packed as `(r1 << 8) | (r2 << 4) | r3`.
    top3: [u32; 8192],
    /// Top 5 ranks packed as `(r1 << 16) | (r2 << 12) | (r3 << 8) | (r4 << 4) | r5`.
    top5: [u32; 8192],
}

impl EvalTables {
    fn build() -> Self {
        let mut straight = [0u32; 8192];
        let mut flush = [0u32; 8192];
        let mut top1 = [0u8; 8192];
        let mut top2 = [0u16; 8192];
        let mut top2_mask = [0u16; 8192];
        let mut top3 = [0u32; 8192];
        let mut top5 = [0u32; 8192];

        // Straight masks from Ace-high (12) down to 6-high (4), plus wheel (3: A-2-3-4-5).
        const WHEEL_MASK: u16 = (1 << 12) | 0b1111;

        for bits in 0..8192u16 {
            let idx = bits as usize;

            // Collect ranks from high (12) to low (0)
            let mut ranks = [0u8; 13];
            let mut n = 0usize;
            for r in (0..13u8).rev() {
                if (bits & (1u16 << r)) != 0 {
                    ranks[n] = r;
                    n += 1;
                }
            }
            if n >= 1 {
                top1[idx] = ranks[0];
            }
            if n >= 2 {
                top2[idx] = ((ranks[0] as u16) << 4) | (ranks[1] as u16);
                top2_mask[idx] = (1u16 << ranks[0]) | (1u16 << ranks[1]);
            }
            if n >= 3 {
                top3[idx] = ((ranks[0] as u32) << 8) | ((ranks[1] as u32) << 4) | (ranks[2] as u32);
            }
            if n >= 5 {
                top5[idx] = ((ranks[0] as u32) << 16)
                    | ((ranks[1] as u32) << 12)
                    | ((ranks[2] as u32) << 8)
                    | ((ranks[3] as u32) << 4)
                    | (ranks[4] as u32);
            }

            // Straight detection
            let mut straight_hi: Option<u32> = None;
            for hi in (4..=12u32).rev() {
                let pat = 0b11111u16 << (hi - 4);
                if (bits & pat) == pat {
                    straight_hi = Some(hi);
                    break;
                }
            }
            if straight_hi.is_none() && (bits & WHEEL_MASK) == WHEEL_MASK {
                straight_hi = Some(3);
            }

            if let Some(hi) = straight_hi {
                straight[idx] = ((HandCategory::Straight as u32) << 20) | hi;
            }

            if n >= 5 {
                if let Some(hi) = straight_hi {
                    flush[idx] = ((HandCategory::StraightFlush as u32) << 20) | hi;
                } else {
                    flush[idx] = ((HandCategory::Flush as u32) << 20) | top5[idx];
                }
            }
        }

        Self {
            straight,
            flush,
            top1,
            top2,
            top2_mask,
            top3,
            top5,
        }
    }
}

#[inline(always)]
fn tables() -> &'static EvalTables {
    static TABLES: OnceLock<EvalTables> = OnceLock::new();
    TABLES.get_or_init(EvalTables::build)
}

/// Warm up the static lookup tables at startup.
pub fn init_tables() {
    let _ = tables();
}

/// Evaluate any 5-, 6-, or 7-card poker hand given as a `u64` bitmask.
/// Branch-minimal, zero-loop, ~10ns per evaluation!
#[inline(always)]
pub fn evaluate_mask(mask: u64) -> HandScore {
    let t = tables();

    let c = (mask & 0x1FFF) as usize;
    let d = ((mask >> 13) & 0x1FFF) as usize;
    let h = ((mask >> 26) & 0x1FFF) as usize;
    let s = ((mask >> 39) & 0x1FFF) as usize;

    // 1. Flush / Straight Flush (at most one suit can have >= 5 cards in <= 7 cards)
    if (c as u16).count_ones() >= 5 {
        return t.flush[c];
    }
    if (d as u16).count_ones() >= 5 {
        return t.flush[d];
    }
    if (h as u16).count_ones() >= 5 {
        return t.flush[h];
    }
    if (s as u16).count_ones() >= 5 {
        return t.flush[s];
    }

    // 2. Straight (mathematically incompatible with Quads or Full House in <= 7 cards)
    let present = c | d | h | s;
    let st = t.straight[present];
    if st != 0 {
        return st;
    }

    // 3. Bitwise rank-multiplicity decomposition (zero loops!)
    let quads = c & d & h & s;
    if quads != 0 {
        let q = t.top1[quads] as u32;
        let kicker = t.top1[present ^ quads] as u32;
        return ((HandCategory::Quads as u32) << 20) | (q << 4) | kicker;
    }

    let three_or_more = (c & d & h) | (c & d & s) | (c & h & s) | (d & h & s);
    let two_or_more = (c & d) | (c & h) | (c & s) | (d & h) | (d & s) | (h & s);
    let pairs = two_or_more & !three_or_more;

    if three_or_more != 0 {
        let tr = t.top1[three_or_more] as u32;
        let other_trips = three_or_more ^ (1usize << tr);
        if other_trips != 0 {
            let p = t.top1[other_trips] as u32;
            return ((HandCategory::FullHouse as u32) << 20) | (tr << 4) | p;
        }
        if pairs != 0 {
            let p = t.top1[pairs] as u32;
            return ((HandCategory::FullHouse as u32) << 20) | (tr << 4) | p;
        }
        let singles = present & !two_or_more;
        let kickers = t.top2[singles] as u32;
        return ((HandCategory::Trips as u32) << 20) | (tr << 8) | kickers;
    }

    if pairs != 0 {
        if (pairs as u16).count_ones() >= 2 {
            let p2 = t.top2[pairs] as u32;
            let p2_mask = t.top2_mask[pairs] as usize;
            let kicker = t.top1[present ^ p2_mask] as u32;
            return ((HandCategory::TwoPair as u32) << 20) | (p2 << 4) | kicker;
        }
        let p = t.top1[pairs] as u32;
        let singles = present & !two_or_more;
        let kickers = t.top3[singles];
        return ((HandCategory::OnePair as u32) << 20) | (p << 12) | kickers;
    }

    ((HandCategory::HighCard as u32) << 20) | t.top5[present]
}

#[inline(always)]
pub fn evaluate_cards(cards: &[Card]) -> HandScore {
    evaluate_mask(CardMask::from_slice(cards).0)
}

/// Rich structural description of the community board.
#[derive(Clone, Debug, Default)]
pub struct BoardTexture {
    pub num_cards: usize,
    pub is_monotone: bool,
    pub is_two_tone: bool,
    pub is_rainbow: bool,
    pub is_four_flush: bool,
    pub flush_suit: Option<u8>,
    pub is_paired: bool,
    pub is_trips: bool,
    pub is_double_paired: bool,
    pub high_rank: u8,
    pub connected_score: f64, // 0.0 (dry rainbow) .. 1.0 (ultra wet)
    pub four_straight: bool,
    pub three_straight: bool,
}

impl BoardTexture {
    pub fn analyze(board: &[Card]) -> Self {
        let mut tex = Self {
            num_cards: board.len(),
            ..Default::default()
        };
        if board.is_empty() {
            return tex;
        }

        let mut suit_counts = [0u8; 4];
        let mut rank_counts = [0u8; 13];
        let mut rank_mask = 0u16;
        let mut max_rank = 0u8;

        for &c in board {
            suit_counts[c.suit() as usize] += 1;
            rank_counts[c.rank() as usize] += 1;
            rank_mask |= 1u16 << c.rank();
            if c.rank() > max_rank {
                max_rank = c.rank();
            }
        }
        tex.high_rank = max_rank;

        let mut max_suit_cnt = 0u8;
        let mut max_suit = 0u8;
        for (s, &cnt) in suit_counts.iter().enumerate() {
            if cnt > max_suit_cnt {
                max_suit_cnt = cnt;
                max_suit = s as u8;
            }
        }

        if max_suit_cnt >= 4 {
            tex.is_four_flush = true;
            tex.is_monotone = max_suit_cnt as usize == board.len();
            tex.flush_suit = Some(max_suit);
        } else if max_suit_cnt == 3 {
            tex.is_monotone = board.len() == 3;
            tex.flush_suit = Some(max_suit);
        } else if max_suit_cnt == 2 {
            tex.is_two_tone = true;
            tex.flush_suit = Some(max_suit);
        } else {
            tex.is_rainbow = true;
        }

        let pairs = rank_counts.iter().filter(|&&c| c == 2).count();
        let trips = rank_counts.iter().filter(|&&c| c >= 3).count();
        tex.is_trips = trips > 0;
        tex.is_double_paired = pairs >= 2;
        tex.is_paired = pairs >= 1 || trips >= 1;

        // Straight connectedness across all 5-rank windows (including A-2-3-4-5 wheel)
        let mut max_in_window = 0u32;
        for start in 0..=8u16 {
            let win = 0b11111u16 << start;
            let cnt = (rank_mask & win).count_ones();
            if cnt > max_in_window {
                max_in_window = cnt;
            }
        }
        let wheel_cnt = (rank_mask & ((1 << 12) | 0b1111)).count_ones();
        if wheel_cnt > max_in_window {
            max_in_window = wheel_cnt;
        }
        tex.four_straight = max_in_window >= 4;
        tex.three_straight = max_in_window >= 3;

        let mut wet = 0.0f64;
        if tex.is_four_flush {
            wet += 0.45;
        } else if tex.flush_suit.is_some() && max_suit_cnt >= 3 {
            wet += 0.35;
        } else if tex.is_two_tone {
            wet += 0.18;
        }
        if tex.four_straight {
            wet += 0.40;
        } else if tex.three_straight {
            wet += 0.25;
        } else if max_in_window == 2 {
            wet += 0.10;
        }
        if tex.is_paired {
            wet -= 0.10;
        }
        tex.connected_score = wet.clamp(0.0, 1.0);
        tex
    }
}

/// Hero hand features relative to the board (draws, pair quality, nut blockers).
#[derive(Clone, Debug, Default)]
pub struct HandFeatures {
    pub category: Option<HandCategory>,
    pub score: HandScore,
    pub is_overpair: bool,
    pub is_top_pair: bool,
    pub is_top_pair_good_kicker: bool,
    pub is_second_pair: bool,
    pub is_underpair: bool,
    pub is_board_pair_only: bool,
    pub is_board_two_pair_only: bool,
    pub is_board_trips_only: bool,
    pub is_set: bool,
    pub is_two_pair_using_both: bool,
    pub has_nut_flush_draw: bool,
    pub has_flush_draw: bool,
    pub has_oesd: bool,
    pub has_gutshot: bool,
    pub has_combo_draw: bool,
    pub overcards: u8,
    pub blocks_nut_flush: bool,
    pub blocks_top_pair: bool,
    pub draw_outs: u8,
}

impl HandFeatures {
    pub fn analyze(hole: [Card; 2], board: &[Card], tex: &BoardTexture) -> Self {
        let mut f = Self::default();
        if board.len() < 3 {
            return f;
        }

        let mut all = [Card(0); 7];
        all[0] = hole[0];
        all[1] = hole[1];
        for (i, &c) in board.iter().enumerate() {
            all[2 + i] = c;
        }
        let full_mask = CardMask::from_slice(&all[..(2 + board.len())]);
        let score = evaluate_mask(full_mask.0);
        let cat = score_category(score);
        f.score = score;
        f.category = Some(cat);

        let mut board_ranks: Vec<u8> = board.iter().map(|c| c.rank()).collect();
        board_ranks.sort_unstable_by(|a, b| b.cmp(a));
        let top_board = board_ranks[0];
        let second_board = board_ranks.iter().copied().find(|&r| r < top_board).unwrap_or(0);

        let r0 = hole[0].rank();
        let r1 = hole[1].rank();
        let pocket_pair = r0 == r1;
        let hi_hole = r0.max(r1);
        let lo_hole = r0.min(r1);

        f.blocks_top_pair = r0 == top_board || r1 == top_board;

        if cat == HandCategory::OnePair {
            if pocket_pair {
                if r0 > top_board {
                    f.is_overpair = true;
                } else if r0 > second_board {
                    f.is_second_pair = true;
                } else {
                    f.is_underpair = true;
                }
            } else if r0 == top_board || r1 == top_board {
                f.is_top_pair = true;
                let kicker = if r0 == top_board { r1 } else { r0 };
                f.is_top_pair_good_kicker = kicker >= 8; // T+ kicker
            } else if r0 == second_board || r1 == second_board {
                f.is_second_pair = true;
            } else if tex.is_paired {
                f.is_board_pair_only = true;
            } else {
                f.is_underpair = true;
            }
        } else if cat == HandCategory::Trips {
            let hit0 = board.iter().any(|c| c.rank() == r0);
            let hit1 = board.iter().any(|c| c.rank() == r1);
            if pocket_pair && hit0 {
                f.is_set = true;
            } else if tex.is_trips && !hit0 && !hit1 {
                f.is_board_trips_only = true;
            }
        } else if cat == HandCategory::TwoPair {
            let hit0 = board.iter().any(|c| c.rank() == r0);
            let hit1 = board.iter().any(|c| c.rank() == r1);
            f.is_two_pair_using_both = !pocket_pair && hit0 && hit1;
            if tex.is_double_paired && !pocket_pair && !hit0 && !hit1 {
                f.is_board_two_pair_only = true;
            }
        }

        // Overcards
        f.overcards = ((r0 > top_board) as u8) + ((r1 > top_board) as u8);

        // Flush draws & nut-flush blocker
        if board.len() < 5 {
            for s in 0..4u8 {
                let s_bits = full_mask.suit_bits(s);
                let b_bits = CardMask::from_slice(board).suit_bits(s);
                let h_cnt = (s_bits & !b_bits).count_ones();
                if s_bits.count_ones() == 4 && h_cnt >= 1 {
                    f.has_flush_draw = true;
                    let has_ace = (s_bits & (1 << 12)) != 0;
                    let board_has_ace = (b_bits & (1 << 12)) != 0;
                    let has_king = (s_bits & (1 << 11)) != 0;
                    if (has_ace && !board_has_ace) || (board_has_ace && has_king) {
                        f.has_nut_flush_draw = true;
                    }
                }
            }
        }
        // Nut flush blocker (even on river!)
        if let Some(fs) = tex.flush_suit {
            let b_bits = CardMask::from_slice(board).suit_bits(fs);
            if b_bits.count_ones() >= 3 {
                let hero_has_ace_of_fs =
                    (hole[0].suit() == fs && hole[0].rank() == 12) || (hole[1].suit() == fs && hole[1].rank() == 12);
                let board_has_ace = (b_bits & (1 << 12)) != 0;
                let hero_has_king_of_fs =
                    (hole[0].suit() == fs && hole[0].rank() == 11) || (hole[1].suit() == fs && hole[1].rank() == 11);
                if hero_has_ace_of_fs || (board_has_ace && hero_has_king_of_fs) {
                    f.blocks_nut_flush = true;
                }
            }
        }

        // Straight draws (on flop/turn only, when we don't already have a straight+)
        if board.len() < 5 && cat < HandCategory::Straight {
            let mut rank_bits = 0u16;
            for &c in &all[..(2 + board.len())] {
                rank_bits |= 1u16 << c.rank();
            }
            let mut board_rank_bits = 0u16;
            for &c in board {
                board_rank_bits |= 1u16 << c.rank();
            }
            // Count how many distinct next-card ranks complete a straight for hero (that don't also exist on board alone)
            let mut completing_ranks = 0u8;
            for add_r in 0..13u8 {
                if (rank_bits & (1u16 << add_r)) != 0 {
                    continue;
                }
                let test_hero = rank_bits | (1u16 << add_r);
                let test_board = board_rank_bits | (1u16 << add_r);
                if tables().straight[test_hero as usize] > tables().straight[test_board as usize] {
                    completing_ranks += 1;
                }
            }
            if completing_ranks >= 2 {
                f.has_oesd = true;
            } else if completing_ranks == 1 {
                f.has_gutshot = true;
            }
        }

        f.has_combo_draw = f.has_flush_draw && (f.has_oesd || f.has_gutshot || f.is_top_pair || f.is_second_pair);

        let mut outs = 0u8;
        if f.has_flush_draw {
            outs += 9;
        }
        if f.has_oesd {
            outs += if f.has_flush_draw { 6 } else { 8 };
        } else if f.has_gutshot {
            outs += if f.has_flush_draw { 3 } else { 4 };
        }
        if cat == HandCategory::HighCard && f.overcards > 0 {
            outs += f.overcards * 2; // discounted overcard outs
        }
        f.draw_outs = outs;
        let _ = (hi_hole, lo_hole);
        f
    }

    /// True iff hero actually improved beyond high-card / pure board-paired hand.
    #[inline]
    pub fn has_real_made_hand(&self) -> bool {
        match self.category {
            None | Some(HandCategory::HighCard) => false,
            Some(HandCategory::OnePair) => !self.is_board_pair_only,
            Some(HandCategory::TwoPair) => !self.is_board_two_pair_only,
            Some(HandCategory::Trips) => !self.is_board_trips_only,
            Some(_) => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_str(cards: &[&str]) -> HandScore {
        let cs: Vec<Card> = cards.iter().map(|s| Card::parse(s).unwrap()).collect();
        evaluate_cards(&cs)
    }

    #[test]
    fn test_hand_rankings_order() {
        let royal = eval_str(&["As", "Ks", "Qs", "Js", "Ts", "2c", "3d"]);
        let sf = eval_str(&["9h", "8h", "7h", "6h", "5h", "Ac", "Kd"]);
        let wheel_sf = eval_str(&["5c", "4c", "3c", "2c", "Ac", "Kd", "Qh"]);
        let quads = eval_str(&["Ah", "Ad", "Ac", "As", "Kd", "2h", "3c"]);
        let boat = eval_str(&["Kh", "Kd", "Kc", "Qh", "Qd", "As", "2c"]);
        let flush = eval_str(&["Ah", "Jh", "9h", "4h", "2h", "Ks", "Qd"]);
        let straight = eval_str(&["Tc", "9d", "8h", "7s", "6c", "2h", "2d"]);
        let wheel = eval_str(&["Ac", "2d", "3h", "4s", "5c", "Kd", "Kh"]);
        let trips = eval_str(&["Qc", "Qd", "Qh", "As", "9c", "4d", "2h"]);
        let two_pair = eval_str(&["Ac", "Ad", "Kh", "Ks", "Qc", "Jd", "2h"]);
        let one_pair = eval_str(&["Ac", "Ad", "Kh", "Qs", "Jc", "9d", "2h"]);
        let high = eval_str(&["Ac", "Kd", "Qh", "Js", "9c", "7d", "2h"]);

        assert!(royal > sf);
        assert!(sf > wheel_sf);
        assert!(wheel_sf > quads);
        assert!(quads > boat);
        assert!(boat > flush);
        assert!(flush > straight);
        assert!(straight > wheel);
        assert!(wheel > trips);
        assert!(trips > two_pair);
        assert!(two_pair > one_pair);
        assert!(one_pair > high);

        assert_eq!(score_category(royal), HandCategory::StraightFlush);
        assert_eq!(score_category(wheel), HandCategory::Straight);
        assert_eq!(score_category(boat), HandCategory::FullHouse);
    }

    #[test]
    fn test_two_trips_makes_full_house() {
        let fh = eval_str(&["Ac", "Ad", "Ah", "Kc", "Kd", "Kh", "2s"]);
        assert_eq!(score_category(fh), HandCategory::FullHouse);
        let fh_lower = eval_str(&["Ac", "Ad", "Ah", "Qc", "Qd", "Ks", "2s"]);
        assert!(fh > fh_lower);
    }

    #[test]
    fn test_three_pairs_picks_top_two_and_best_kicker() {
        let a = eval_str(&["Ac", "Ad", "Kc", "Kd", "Qc", "Qd", "2s"]);
        let b = eval_str(&["Ac", "Ad", "Kc", "Kd", "Jc", "Jd", "9s"]);
        assert_eq!(score_category(a), HandCategory::TwoPair);
        assert!(a > b); // AA KK with Q kicker beats AA KK with J kicker
    }
}
