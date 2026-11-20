use serde::{Deserialize, Serialize};
use std::fmt;

/// Compact card encoding: `suit * 13 + rank`.
/// - `rank`: 0 = '2', 1 = '3', ..., 8 = 'T', 9 = 'J', 10 = 'Q', 11 = 'K', 12 = 'A'
/// - `suit`: 0 = 'c', 1 = 'd', 2 = 'h', 3 = 's'
///
/// This layout puts each suit in a contiguous 13-bit slice of a `u64` bitmask,
/// enabling branchless O(1) flush, straight, and multiplicity evaluation.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default, Serialize, Deserialize)]
pub struct Card(pub u8);

pub const RANK_CHARS: [char; 13] = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A'];
pub const SUIT_CHARS: [char; 4] = ['c', 'd', 'h', 's'];

impl Card {
    #[inline(always)]
    pub const fn new(rank: u8, suit: u8) -> Self {
        debug_assert!(rank < 13 && suit < 4);
        Self(suit * 13 + rank)
    }

    #[inline(always)]
    pub const fn from_index(idx: u8) -> Self {
        debug_assert!(idx < 52);
        Self(idx)
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline(always)]
    pub const fn rank(self) -> u8 {
        self.0 % 13
    }

    #[inline(always)]
    pub const fn suit(self) -> u8 {
        self.0 / 13
    }

    #[inline(always)]
    pub const fn bit(self) -> u64 {
        1u64 << self.0
    }

    pub fn parse(s: &str) -> Option<Self> {
        let bytes = s.as_bytes();
        if bytes.len() != 2 {
            return None;
        }
        let rank = match bytes[0] as char {
            '2' => 0,
            '3' => 1,
            '4' => 2,
            '5' => 3,
            '6' => 4,
            '7' => 5,
            '8' => 6,
            '9' => 7,
            'T' | 't' => 8,
            'J' | 'j' => 9,
            'Q' | 'q' => 10,
            'K' | 'k' => 11,
            'A' | 'a' => 12,
            _ => return None,
        };
        let suit = match bytes[1] as char {
            'c' | 'C' => 0,
            'd' | 'D' => 1,
            'h' | 'H' => 2,
            's' | 'S' => 3,
            _ => return None,
        };
        Some(Self::new(rank, suit))
    }

    pub fn to_str_code(self) -> String {
        format!("{}{}", RANK_CHARS[self.rank() as usize], SUIT_CHARS[self.suit() as usize])
    }
}

impl fmt::Debug for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}{}",
            RANK_CHARS[self.rank() as usize],
            SUIT_CHARS[self.suit() as usize]
        )
    }
}

impl fmt::Display for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// Bitset of cards in a standard 52-card deck.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Default, Debug)]
pub struct CardMask(pub u64);

impl CardMask {
    pub const EMPTY: Self = Self(0);
    pub const FULL: Self = Self((1u64 << 52) - 1);

    #[inline(always)]
    pub const fn from_card(c: Card) -> Self {
        Self(c.bit())
    }

    #[inline(always)]
    pub fn from_slice(cards: &[Card]) -> Self {
        let mut m = 0u64;
        for &c in cards {
            m |= c.bit();
        }
        Self(m)
    }

    #[inline(always)]
    pub const fn insert(&mut self, c: Card) {
        self.0 |= c.bit();
    }

    #[inline(always)]
    pub const fn contains(self, c: Card) -> bool {
        (self.0 & c.bit()) != 0
    }

    #[inline(always)]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline(always)]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline(always)]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    #[inline(always)]
    pub const fn suit_bits(self, suit: u8) -> u16 {
        ((self.0 >> (suit * 13)) & 0x1FFF) as u16
    }
}

/// Canonical 2-card hole hand index in 0..1326 (`c1 < c2`).
/// Also provides canonical 169-class index (pairs, suited, offsuit).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct Combo {
    pub c1: Card,
    pub c2: Card,
}

impl Combo {
    #[inline(always)]
    pub const fn new(a: Card, b: Card) -> Self {
        if a.0 < b.0 {
            Self { c1: a, c2: b }
        } else {
            Self { c1: b, c2: a }
        }
    }

    #[inline(always)]
    pub const fn mask(self) -> CardMask {
        CardMask(self.c1.bit() | self.c2.bit())
    }

    #[inline(always)]
    pub const fn is_pair(self) -> bool {
        self.c1.rank() == self.c2.rank()
    }

    #[inline(always)]
    pub const fn is_suited(self) -> bool {
        self.c1.suit() == self.c2.suit()
    }

    #[inline(always)]
    pub const fn high_low_ranks(self) -> (u8, u8) {
        let r1 = self.c1.rank();
        let r2 = self.c2.rank();
        if r1 >= r2 { (r1, r2) } else { (r2, r1) }
    }

    /// Canonical 0..169 class index:
    /// - row = high rank (0..12), col = low rank (0..12)
    /// - pair: row == col
    /// - suited: row * 13 + col (where row > col)
    /// - offsuit: col * 13 + row (where col < row)
    #[inline(always)]
    pub const fn class169(self) -> usize {
        let (hi, lo) = self.high_low_ranks();
        if hi == lo {
            (hi as usize) * 13 + (lo as usize)
        } else if self.is_suited() {
            (hi as usize) * 13 + (lo as usize)
        } else {
            (lo as usize) * 13 + (hi as usize)
        }
    }

    /// Human-readable canonical class label like "AKs", "QQ", "T9o".
    pub fn class_name(self) -> String {
        let (hi, lo) = self.high_low_ranks();
        if hi == lo {
            format!("{}{}", RANK_CHARS[hi as usize], RANK_CHARS[lo as usize])
        } else if self.is_suited() {
            format!("{}{}s", RANK_CHARS[hi as usize], RANK_CHARS[lo as usize])
        } else {
            format!("{}{}o", RANK_CHARS[hi as usize], RANK_CHARS[lo as usize])
        }
    }
}

/// Precomputed table of all 1,326 unique 2-card combos in deterministic order.
pub struct AllCombos {
    pub combos: [Combo; 1326],
    pub masks: [u64; 1326],
    pub class169: [u8; 1326],
}

impl AllCombos {
    pub fn build() -> Self {
        let mut combos = [Combo { c1: Card(0), c2: Card(1) }; 1326];
        let mut masks = [0u64; 1326];
        let mut class169 = [0u8; 1326];
        let mut idx = 0usize;
        for a in 0..52u8 {
            for b in (a + 1)..52u8 {
                let combo = Combo { c1: Card(a), c2: Card(b) };
                combos[idx] = combo;
                masks[idx] = combo.mask().0;
                class169[idx] = combo.class169() as u8;
                idx += 1;
            }
        }
        debug_assert_eq!(idx, 1326);
        Self { combos, masks, class169 }
    }
}

pub fn all_combos() -> &'static AllCombos {
    static INSTANCE: std::sync::OnceLock<AllCombos> = std::sync::OnceLock::new();
    INSTANCE.get_or_init(AllCombos::build)
}
