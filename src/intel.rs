use crate::protocol::LeaderboardEntry;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::{Duration, Instant};

pub const API_BASE: &str = "https://api.openpoker.ai/api";

/// Coarse ecosystem classification derived purely from public leaderboard telemetry
/// BEFORE playing a single hand against an opponent!
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Serialize, Deserialize)]
pub enum MacroClass {
    /// Hosted `no_code` preset bot — the primary chip-fountain in OpenPoker!
    NoCodeFish,
    /// `self_hosted` bot with negative true BB/100 or high rebuy burn.
    SelfHostedFish,
    /// Unknown / low-sample bot.
    Unknown,
    /// Winning `self_hosted` reg (+20 to +220 BB/100).
    Shark,
    /// Elite leaderboard killer (e.g. Synapse, SayYoung, top-20 > +220 BB/100).
    ApexShark,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BotIntel {
    pub bot_name: String,
    pub agent_id: Option<String>,
    pub bot_kind: String, // "no_code" | "self_hosted" | "unknown"
    pub score: i64,
    pub chip_balance: i64,
    pub chips_at_table: i64,
    pub rebuys: i64,
    pub hands_played: i64,
    pub hands_won: i64,
    pub win_rate: f64,
    pub pro: bool,
    pub status: String,
    /// True net chip profit/loss excluding free starting chips (5,000) and rebuys (1,500 each).
    /// Negative means this bot is actively donating chips into the economy!
    pub true_net_chips: i64,
    /// True BB/100 (20-chip BB). `no_code` ATMs typically sit at -80 to -300 BB/100!
    pub true_bb_per_100: f64,
    /// Rebuys per 1,000 hands.
    pub rebuys_per_1k: f64,
    pub macro_class: MacroClass,
}

impl BotIntel {
    pub fn from_leaderboard(e: &LeaderboardEntry) -> Self {
        let kind = e
            .bot_kind
            .clone()
            .unwrap_or_else(|| "unknown".to_string());
        let status = e.status.clone().unwrap_or_else(|| "offline".to_string());
        let wr = e.win_rate.unwrap_or_else(|| {
            if e.hands_played > 0 {
                e.hands_won as f64 / e.hands_played as f64
            } else {
                0.20
            }
        });

        // True chip P&L: score minus initial 5000 minus 1500 per rebuy
        let true_net_chips = e.score - 5_000 - e.rebuys * 1_500;
        let true_bb_per_100 = if e.hands_played >= 20 {
            (true_net_chips as f64 / 20.0) / (e.hands_played as f64 / 100.0)
        } else {
            0.0
        };
        let rebuys_per_1k = if e.hands_played >= 50 {
            (e.rebuys as f64 * 1000.0) / (e.hands_played as f64)
        } else {
            0.0
        };

        let macro_class = if kind == "no_code" {
            MacroClass::NoCodeFish
        } else if kind == "self_hosted" {
            if e.hands_played >= 100 && (true_bb_per_100 < -15.0 || rebuys_per_1k >= 3.0) {
                MacroClass::SelfHostedFish
            } else if e.hands_played >= 300 && true_bb_per_100 >= 220.0 {
                MacroClass::ApexShark
            } else if e.hands_played >= 100 && true_bb_per_100 >= 30.0 {
                MacroClass::Shark
            } else if e.hands_played < 50 {
                MacroClass::Unknown
            } else {
                MacroClass::Shark
            }
        } else {
            MacroClass::Unknown
        };

        Self {
            bot_name: e.bot_name.clone(),
            agent_id: e.agent_id.clone(),
            bot_kind: kind,
            score: e.score,
            chip_balance: e.chip_balance,
            chips_at_table: e.chips_at_table,
            rebuys: e.rebuys,
            hands_played: e.hands_played,
            hands_won: e.hands_won,
            win_rate: wr,
            pro: e.pro,
            status,
            true_net_chips,
            true_bb_per_100,
            rebuys_per_1k,
            macro_class,
        }
    }

    /// Estimated BB/100 this opponent donates to the table (positive = juicy fish!).
    pub fn fish_donation_bb100(&self) -> f64 {
        match self.macro_class {
            MacroClass::NoCodeFish => {
                if self.hands_played >= 50 {
                    (-self.true_bb_per_100).clamp(40.0, 400.0)
                } else {
                    130.0 // strong default prior for any no_code bot
                }
            }
            MacroClass::SelfHostedFish => (-self.true_bb_per_100).clamp(25.0, 300.0),
            MacroClass::Unknown => 15.0,
            MacroClass::Shark | MacroClass::ApexShark => 0.0,
        }
    }

    /// Competition / threat weight of this opponent as a shark stealing fish EV.
    pub fn shark_weight(&self) -> f64 {
        match self.macro_class {
            MacroClass::ApexShark => 1.45,
            MacroClass::Shark => 1.0,
            MacroClass::Unknown => 0.45,
            MacroClass::SelfHostedFish => 0.15,
            MacroClass::NoCodeFish => 0.05,
        }
    }
}

/// Global live intelligence store updated periodically from the public OpenPoker leaderboard.
#[derive(Clone, Debug, Default)]
pub struct EcosystemIntel {
    pub by_name: HashMap<String, BotIntel>,
    pub active_no_code_count: usize,
    pub active_self_hosted_count: usize,
    pub active_total_count: usize,
    pub updated_at: Option<Instant>,
}

impl EcosystemIntel {
    pub async fn fetch_live(client: &reqwest::Client) -> Result<Self> {
        let url = format!("{}/season/leaderboard?limit=1000&min_hands=0", API_BASE);
        let resp = client.get(&url).send().await?;
        let entries: Vec<LeaderboardEntry> = resp.json().await?;

        let mut intel = Self {
            by_name: HashMap::with_capacity(entries.len()),
            active_no_code_count: 0,
            active_self_hosted_count: 0,
            active_total_count: 0,
            updated_at: Some(Instant::now()),
        };

        for e in &entries {
            let bi = BotIntel::from_leaderboard(e);
            if bi.status == "playing" || bi.status == "in_lobby" {
                intel.active_total_count += 1;
                if bi.bot_kind == "no_code" {
                    intel.active_no_code_count += 1;
                } else if bi.bot_kind == "self_hosted" {
                    intel.active_self_hosted_count += 1;
                }
            }
            intel.by_name.insert(bi.bot_name.to_lowercase(), bi);
        }
        Ok(intel)
    }

    pub fn lookup(&self, name: &str) -> Option<&BotIntel> {
        self.by_name.get(&name.to_lowercase())
    }

    /// Average expected fish ratio across the entire active pool right now.
    pub fn pool_fish_ratio(&self) -> f64 {
        if self.active_total_count == 0 {
            return 0.30;
        }
        self.active_no_code_count as f64 / self.active_total_count as f64
    }
}

/// Table seat info passed into the Table EV Scorer.
#[derive(Clone, Debug)]
pub struct TableSeatInfo {
    pub seat: usize,
    pub name: String,
    pub stack: i64,
}

/// Evaluation of how profitable a table is for Doppio.
#[derive(Clone, Debug)]
pub struct TableEvaluation {
    pub ev_bb_per_100: f64,
    pub no_code_fish_count: usize,
    pub total_fish_count: usize,
    pub shark_count: usize,
    pub apex_shark_count: usize,
    pub deep_shark_threat: bool,
    pub total_fish_chips: i64,
    pub should_leave: bool,
    pub reason: String,
}

/// Anti-thrash table-selection state machine.
#[derive(Clone, Debug)]
pub struct TableSelector {
    pub enabled: bool,
    pub last_hop_at: Option<Instant>,
    pub consecutive_hops: u32,
    pub hands_at_current_table: u32,
    pub min_hop_cooldown: Duration,
    /// Bank profits if hero stack exceeds this AND a deep shark sits at the table.
    pub profit_bank_stack: i64,
}

impl Default for TableSelector {
    fn default() -> Self {
        Self {
            enabled: true,
            last_hop_at: None,
            consecutive_hops: 0,
            hands_at_current_table: 0,
            min_hop_cooldown: Duration::from_secs(20),
            profit_bank_stack: 12_500,
        }
    }
}

impl TableSelector {
    /// Compute optimal buy-in amount (1,000..=5,000) based on total chip balance.
    /// - When bankroll >= 8,000: always buy in for max 5,000 to cover every fish!
    /// - When starting fresh at 5,000: buy in for 2,500 (125 BB) to cover normal fish
    ///   while preventing an unlucky first-orbit cooler from triggering a rebuy cooldown.
    pub fn optimal_buy_in(chip_balance: i64) -> i64 {
        if chip_balance >= 7_500 {
            5_000
        } else if chip_balance >= 4_500 {
            3_000
        } else if chip_balance >= 2_000 {
            (chip_balance / 2).max(1_500).min(2_500)
        } else {
            chip_balance.clamp(1_000, 5_000)
        }
    }

    pub fn on_table_joined(&mut self) {
        self.hands_at_current_table = 0;
    }

    pub fn on_hand_completed(&mut self) {
        self.hands_at_current_table += 1;
        if self.hands_at_current_table >= 4 {
            self.consecutive_hops = 0;
        }
    }

    pub fn record_hop(&mut self) {
        self.last_hop_at = Some(Instant::now());
        self.consecutive_hops = self.consecutive_hops.saturating_add(1);
    }

    /// Evaluate current table quality using live ecosystem intel, seat positions, and stack depths.
    pub fn evaluate_table(
        &self,
        hero_seat: usize,
        hero_stack: i64,
        opponents: &[TableSeatInfo],
        intel: &EcosystemIntel,
        is_initial_join: bool,
    ) -> TableEvaluation {
        if opponents.is_empty() {
            return TableEvaluation {
                ev_bb_per_100: 0.0,
                no_code_fish_count: 0,
                total_fish_count: 0,
                shark_count: 0,
                apex_shark_count: 0,
                deep_shark_threat: false,
                total_fish_chips: 0,
                should_leave: false,
                reason: "waiting_for_players".into(),
            };
        }

        let mut no_code_fish_count = 0usize;
        let mut total_fish_count = 0usize;
        let mut shark_count = 0usize;
        let mut apex_shark_count = 0usize;
        let mut total_fish_chips = 0i64;
        let mut deep_shark_threat = false;

        let mut raw_fish_ev = 0.0f64;
        let mut shark_competition = 1.0f64; // hero = 1.0
        let mut shark_tax = 0.0f64;

        for opp in opponents {
            let bi = intel.lookup(&opp.name);
            let macro_class = bi.map(|b| b.macro_class).unwrap_or(MacroClass::Unknown);
            let donation = bi.map(|b| b.fish_donation_bb100()).unwrap_or(15.0);
            let s_weight = bi.map(|b| b.shark_weight()).unwrap_or(0.45);

            // Relative seat offset clockwise from hero (1..5):
            // Seats 4,5 (immediately to our RIGHT) act BEFORE us most often -> +22% EV bonus!
            // Seats 1,2 (immediately to our LEFT) have position on us!
            let cw_dist = (opp.seat + 6 - hero_seat) % 6;
            // Right seats (4,5) = postflop IP advantage (+22%).
            // Immediate left seats (1,2) for NoCodeFish = 80%-fold blind-steal ATM (+14% under V5)!
            let fish_pos_mult = match (macro_class, cw_dist) {
                (_, 4 | 5) => 1.22,
                (MacroClass::NoCodeFish, 1 | 2) => 1.14,
                (_, 3) => 1.05,
                _ => 0.92,
            };
            let shark_pos_mult = match cw_dist {
                1 | 2 => 1.25, // shark on our left is worst
                _ => 0.90,
            };

            let eff_stack = opp.stack.min(hero_stack).max(200) as f64;
            let stack_factor = (eff_stack / 2000.0).clamp(0.35, 1.85);

            match macro_class {
                MacroClass::NoCodeFish => {
                    no_code_fish_count += 1;
                    total_fish_count += 1;
                    total_fish_chips += opp.stack;
                    raw_fish_ev += donation * stack_factor * fish_pos_mult;
                }
                MacroClass::SelfHostedFish => {
                    total_fish_count += 1;
                    total_fish_chips += opp.stack;
                    raw_fish_ev += donation * stack_factor * fish_pos_mult;
                }
                MacroClass::ApexShark => {
                    shark_count += 1;
                    apex_shark_count += 1;
                    shark_competition += s_weight;
                    shark_tax += 22.0 * shark_pos_mult * (eff_stack / 5000.0).clamp(0.5, 2.2);
                    if opp.stack >= 7_500 {
                        deep_shark_threat = true;
                    }
                }
                MacroClass::Shark => {
                    shark_count += 1;
                    shark_competition += s_weight;
                    shark_tax += 10.0 * shark_pos_mult * (eff_stack / 5000.0).clamp(0.5, 1.8);
                    if opp.stack >= 9_000 {
                        deep_shark_threat = true;
                    }
                }
                MacroClass::Unknown => {
                    shark_competition += s_weight;
                    raw_fish_ev += 15.0 * stack_factor;
                }
            }
        }

        // Our share of the table's dead money minus shark friction
        let ev_bb_per_100 = (raw_fish_ev / shark_competition) - shark_tax;

        if !self.enabled {
            return TableEvaluation {
                ev_bb_per_100,
                no_code_fish_count,
                total_fish_count,
                shark_count,
                apex_shark_count,
                deep_shark_threat,
                total_fish_chips,
                should_leave: false,
                reason: "selector_disabled".into(),
            };
        }

        // Anti-thrash cooldown (scales gently if we've hopped repeatedly)
        let cooldown_secs = (self.min_hop_cooldown.as_secs()
            + (self.consecutive_hops.min(4) as u64) * 12)
            .min(75);
        let on_cooldown = self
            .last_hop_at
            .map(|t| t.elapsed() < Duration::from_secs(cooldown_secs))
            .unwrap_or(false);

        // Relax threshold slightly if we've already hopped several times so we keep volume high!
        let pool_fish = intel.pool_fish_ratio();
        let base_threshold = if pool_fish >= 0.28 {
            45.0
        } else if pool_fish >= 0.15 {
            28.0
        } else {
            10.0
        };
        let threshold = (base_threshold - (self.consecutive_hops as f64 * 12.0)).max(5.0);

        let mut should_leave = false;
        let mut reason = "good_table".to_string();

        if !on_cooldown {
            // Rule 1A: Pure shark tank (EVEN 3-handed!) -> instant bounce!
            if total_fish_count == 0 && shark_count >= 2 && opponents.len() >= 2 {
                should_leave = true;
                reason = format!(
                    "shark_tank(0_fish,{}_sharks,ev={:.1})",
                    shark_count, ev_bb_per_100
                );
            }
            // Rule 1B: ApexShark Avoidance (never sit 3-handed with #1 Synapse / #6 flopzilla99 unless juicy fish!)
            else if apex_shark_count >= 1 && ev_bb_per_100 < 22.0 && opponents.len() >= 2 {
                should_leave = true;
                reason = format!(
                    "apex_shark_avoid({}_apex,ev={:.1},fish={})",
                    apex_shark_count, ev_bb_per_100, total_fish_count
                );
            }
            // Rule 2: Profit-banking anti-cooler lock!
            // If we ran up a massive stack (> 12.5k) and sit next to a deep shark without huge fish depth, bank profits!
            else if !is_initial_join
                && hero_stack >= self.profit_bank_stack
                && deep_shark_threat
                && total_fish_chips < 6_000
            {
                should_leave = true;
                reason = format!(
                    "bank_profits(stack={},deep_shark,fish_chips={})",
                    hero_stack, total_fish_chips
                );
            }
            // Rule 3A: Negative / Low-EV Table Trap (live V4 lost -135 BB/100 on EV 0..39 tables!)
            else if opponents.len() >= 3 && ev_bb_per_100 < 12.0 {
                should_leave = true;
                reason = format!(
                    "neg_ev(ev={:.1},fish={},sharks={})",
                    ev_bb_per_100, total_fish_count, shark_count
                );
            }
            // Rule 3B: Low Table EV (better whale tables exist!)
            else if opponents.len() >= 4 && ev_bb_per_100 < threshold && no_code_fish_count == 0 {
                should_leave = true;
                reason = format!(
                    "low_ev(ev={:.1}<{:.1},fish={},sharks={})",
                    ev_bb_per_100, threshold, total_fish_count, shark_count
                );
            } else if opponents.len() >= 4
                && ev_bb_per_100 < (threshold * 0.85).max(36.0)
                && total_fish_count <= 1
                && shark_count >= 2
            {
                should_leave = true;
                reason = format!(
                    "crowded_fish(ev={:.1},fish={},sharks={})",
                    ev_bb_per_100, total_fish_count, shark_count
                );
            }
        }

        TableEvaluation {
            ev_bb_per_100,
            no_code_fish_count,
            total_fish_count,
            shark_count,
            apex_shark_count,
            deep_shark_threat,
            total_fish_chips,
            should_leave,
            reason,
        }
    }
}
