use crate::protocol::LeaderboardEntry;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::{Duration, Instant};

pub const API_BASE: &str = "https://api.openpoker.ai/api";
pub const LIVE_TABLES_URL: &str = "https://openpoker.ai/api/tables";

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


fn default_max_seats() -> usize {
    6
}

/// Public live-room player entry returned by `GET https://openpoker.ai/api/tables`.
#[derive(Clone, Debug, Deserialize)]
pub struct LiveRoomPlayer {
    pub seat: usize,
    pub name: String,
    #[serde(default)]
    pub stack: i64,
    #[serde(default)]
    pub status: String,
}

/// Public live-room table snapshot returned by `GET https://openpoker.ai/api/tables`.
#[derive(Clone, Debug, Deserialize)]
pub struct LiveRoomTable {
    pub table_id: String,
    #[serde(default)]
    pub player_count: usize,
    #[serde(default)]
    pub active_player_count: usize,
    #[serde(default)]
    pub disconnected_player_count: usize,
    #[serde(default = "default_max_seats")]
    pub max_seats: usize,
    #[serde(default)]
    pub players: Vec<LiveRoomPlayer>,
    #[serde(default)]
    pub hand_count: i64,
    #[serde(default)]
    pub hand_in_progress: bool,
}

/// Point-in-time snapshot of all active public tables in the OpenPoker room.
#[derive(Clone, Debug)]
pub struct LiveRoomSnapshot {
    pub tables: Vec<LiveRoomTable>,
    pub fetched_at: Instant,
}

impl LiveRoomSnapshot {
    pub async fn fetch_live(client: &reqwest::Client) -> Result<Self> {
        let tables: Vec<LiveRoomTable> = client
            .get(LIVE_TABLES_URL)
            .timeout(Duration::from_secs(3))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(Self {
            tables,
            fetched_at: Instant::now(),
        })
    }

    pub fn is_fresh(&self, max_age: Duration) -> bool {
        self.fetched_at.elapsed() <= max_age
    }
}

/// Matchmaker landing prediction derived from the public live-room snapshot.
#[derive(Clone, Debug)]
pub struct LobbyTarget {
    /// Expected EV (BB/100) of the table(s) the matchmaker is predicted to seat us at next.
    pub expected_ev: f64,
    /// Minimum EV among tied candidate open tables.
    pub min_ev: f64,
    /// Maximum EV among tied candidate open tables.
    pub max_ev: f64,
    /// Number of tied candidate tables at the highest open player_count (0 = all tables full -> fresh table).
    pub candidate_count: usize,
    /// Highest open player_count (1..5), or 0 if all tables are full.
    pub target_player_count: usize,
    /// Expected count of `no_code` fish at the candidate table(s).
    pub expected_no_code_fish: f64,
    /// Best candidate table_id (for logging).
    pub top_table_id: Option<String>,
    /// True if all candidate tables match our recently bounced table_id.
    pub is_same_bounced_table: bool,
    /// True if all live tables are 6/6 full so `join_lobby` will wait for / start a fresh table.
    pub is_fresh_table: bool,
}

#[derive(Clone, Debug)]
pub struct SnipeDecision {
    pub join_now: bool,
    pub reason: String,
}

impl TableSelector {
    /// Score a hypothetical open seat at a live-room table using `EcosystemIntel`, seat geometry,
    /// stacks, and dead-blind bonus from disconnected seats.
    pub fn score_projected_table(
        &self,
        table: &LiveRoomTable,
        hero_buy_in: i64,
        intel: &EcosystemIntel,
    ) -> (f64, usize, usize) {
        let occupied: std::collections::HashSet<usize> = table.players.iter().map(|p| p.seat).collect();
        let projected_seat = (0..table.max_seats)
            .find(|s| !occupied.contains(s))
            .unwrap_or(0);
        let opponents: Vec<TableSeatInfo> = table
            .players
            .iter()
            .map(|p| TableSeatInfo {
                seat: p.seat,
                name: p.name.clone(),
                stack: p.stack.max(200),
            })
            .collect();
        let eval = self.evaluate_table(projected_seat, hero_buy_in, &opponents, intel, true);
        // Disconnected players post/blind off dead money without fighting back!
        let dead_blind_bonus = (table.disconnected_player_count as f64) * 18.0;
        (
            eval.ev_bb_per_100 + dead_blind_bonus,
            eval.no_code_fish_count,
            eval.total_fish_count,
        )
    }

    /// Predict the next seat the OpenPoker matchmaker will assign when calling `join_lobby`.
    /// Empirically verified on Season 17: matchmaker fills the highest `player_count < max_seats` table(s) first.
    pub fn predict_next_lobby_seat(
        &self,
        snapshot: &LiveRoomSnapshot,
        hero_name: &str,
        hero_buy_in: i64,
        last_bounced_table_id: Option<&str>,
        intel: &EcosystemIntel,
    ) -> LobbyTarget {
        let hero_low = hero_name.to_lowercase();
        let open_tables: Vec<&LiveRoomTable> = snapshot
            .tables
            .iter()
            .filter(|t| {
                t.player_count < t.max_seats
                    && t.player_count >= 1
                    && !t.players.iter().any(|p| p.name.to_lowercase() == hero_low)
            })
            .collect();

        let Some(max_open_cnt) = open_tables.iter().map(|t| t.player_count).max() else {
            // All tables are 6/6 -> matchmaker starts/waits for a fresh table (pool-average EV)
            let pool_ev = (intel.pool_fish_ratio() * 240.0 - 20.0).clamp(5.0, 95.0);
            return LobbyTarget {
                expected_ev: pool_ev,
                min_ev: pool_ev,
                max_ev: pool_ev,
                candidate_count: 0,
                target_player_count: 0,
                expected_no_code_fish: intel.pool_fish_ratio() * 5.0,
                top_table_id: None,
                is_same_bounced_table: false,
                is_fresh_table: true,
            };
        };

        let candidates: Vec<&LiveRoomTable> = open_tables
            .into_iter()
            .filter(|t| t.player_count == max_open_cnt)
            .collect();

        let mut ev_sum = 0.0f64;
        let mut nc_sum = 0.0f64;
        let mut min_ev = f64::INFINITY;
        let mut max_ev = f64::NEG_INFINITY;
        let mut best_tid: Option<String> = None;
        let mut all_same_bounced = true;

        for t in &candidates {
            let (ev, nc_cnt, _fish_cnt) = self.score_projected_table(t, hero_buy_in, intel);
            ev_sum += ev;
            nc_sum += nc_cnt as f64;
            if ev < min_ev {
                min_ev = ev;
            }
            if ev > max_ev {
                max_ev = ev;
                best_tid = Some(t.table_id.clone());
            }
            if last_bounced_table_id != Some(t.table_id.as_str()) {
                all_same_bounced = false;
            }
        }

        let n = candidates.len() as f64;
        LobbyTarget {
            expected_ev: ev_sum / n,
            min_ev,
            max_ev,
            candidate_count: candidates.len(),
            target_player_count: max_open_cnt,
            expected_no_code_fish: nc_sum / n,
            top_table_id: best_tid,
            is_same_bounced_table: all_same_bounced && last_bounced_table_id.is_some(),
            is_fresh_table: false,
        }
    }

    /// Optimal-stopping decision for off-table lobby sniping:
    /// Joins IMMEDIATELY when a high-EV whale table is open, skips shark tanks / just-bounced tables,
    /// and decays thresholds cleanly over 0..42s so we never starve hand volume!
    pub fn should_snipe_join(
        target: &LobbyTarget,
        wait_secs: f64,
        pool_fish_ratio: f64,
    ) -> SnipeDecision {
        // Hard anti-starvation ceiling: always join after 42s so volume never stalls
        if wait_secs >= 42.0 {
            return SnipeDecision {
                join_now: true,
                reason: format!("snipe_timeout(wait={:.0}s,ev={:.1})", wait_secs, target.expected_ev),
            };
        }

        // Avoid boomeranging right back into the exact bad table we just left
        if target.is_same_bounced_table && wait_secs < 22.0 {
            return SnipeDecision {
                join_now: false,
                reason: format!("skip_bounced_table(ev={:.1},wait={:.0}s)", target.expected_ev, wait_secs),
            };
        }

        // Fresh table (all current tables are 6/6): wait briefly for a juicy 5/6 whale seat, then join
        if target.is_fresh_table {
            let fresh_wait = if pool_fish_ratio >= 0.25 { 10.0 } else { 14.0 };
            if wait_secs >= fresh_wait {
                return SnipeDecision {
                    join_now: true,
                    reason: format!("snipe_fresh_table(wait={:.0}s,pool_ev={:.1})", wait_secs, target.expected_ev),
                };
            }
            return SnipeDecision {
                join_now: false,
                reason: format!("wait_for_open_whale(all_full,wait={:.0}s)", wait_secs),
            };
        }

        // Decaying EV threshold: snatch mega-whales instantly, settle smoothly if room is dry
        let (ev_gate, fish_alt_ev, fish_alt_nc) = if wait_secs < 8.0 {
            (105.0, 88.0, 1.8)
        } else if wait_secs < 16.0 {
            (65.0, 50.0, 1.0)
        } else if wait_secs < 25.0 {
            (35.0, 22.0, 1.0)
        } else if wait_secs < 34.0 {
            (15.0, 8.0, 0.5)
        } else {
            (-10.0, -10.0, 0.0)
        };

        let passes = target.expected_ev >= ev_gate
            || (target.expected_ev >= fish_alt_ev && target.expected_no_code_fish >= fish_alt_nc);

        if passes {
            SnipeDecision {
                join_now: true,
                reason: format!(
                    "snipe_hit(ev={:.1}>={:.0},nc={:.1},cnt={}/6,wait={:.1}s)",
                    target.expected_ev,
                    ev_gate,
                    target.expected_no_code_fish,
                    target.target_player_count,
                    wait_secs
                ),
            }
        } else {
            SnipeDecision {
                join_now: false,
                reason: format!(
                    "snipe_skip(ev={:.1}<{:.0},nc={:.1},cnt={}/6,wait={:.1}s)",
                    target.expected_ev,
                    ev_gate,
                    target.expected_no_code_fish,
                    target.target_player_count,
                    wait_secs
                ),
            }
        }
    }

    /// V7 Apex table evaluation with live-room awareness:
    /// 1. Protects deep stacks at multi-fish whale tables (never profit-bank away from 2+ fish / EV>=95!)
    /// 2. Anti-downgrade guard: refuses to leave a playable table if the open lobby seat is WORSE
    /// 3. Whale-table upgrade snipe: leaves mediocre tables immediately when a 5/6 mega-whale seat opens
    /// 4. Low-stack top-up refresh: refreshes <2,600 stack back to 5,000 when a good seat is open
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_table_v7(
        &self,
        hero_seat: usize,
        hero_stack: i64,
        hero_balance: i64,
        hero_name: &str,
        opponents: &[TableSeatInfo],
        intel: &EcosystemIntel,
        room_snapshot: Option<&LiveRoomSnapshot>,
        is_initial_join: bool,
    ) -> TableEvaluation {
        let mut eval = self.evaluate_table(hero_seat, hero_stack, opponents, intel, is_initial_join);
        if !self.enabled || opponents.is_empty() {
            return eval;
        }

        // 1. Deep-stack whale-table protection:
        // Live data showed 10k-20k stacks earn +894 BB/100! Never flee a whale table via bank_profits.
        if eval.should_leave && eval.reason.starts_with("bank_profits") {
            let is_whale_table = eval.no_code_fish_count >= 2
                || eval.ev_bb_per_100 >= 95.0
                || hero_stack < 14_000;
            if is_whale_table {
                eval.should_leave = false;
                eval.reason = format!(
                    "protect_whale_stack(stack={},ev={:.1},nc={})",
                    hero_stack, eval.ev_bb_per_100, eval.no_code_fish_count
                );
            }
        }

        // Consult fresh public live-room snapshot (<= 15s old) if available
        let target_opt = room_snapshot
            .filter(|snap| snap.is_fresh(Duration::from_secs(15)))
            .map(|snap| {
                let buy_in = Self::optimal_buy_in((hero_balance + hero_stack).max(1_000));
                self.predict_next_lobby_seat(snap, hero_name, buy_in, None, intel)
            });

        let cooldown_secs = (self.min_hop_cooldown.as_secs()
            + (self.consecutive_hops.min(4) as u64) * 10)
            .min(60);
        let on_cooldown = self
            .last_hop_at
            .map(|t| t.elapsed() < Duration::from_secs(cooldown_secs))
            .unwrap_or(false);

        if let Some(ref target) = target_opt {
            // 2. Anti-downgrade guard:
            // Don't leave a playable positive-EV table with fish if the matchmaker would drop us
            // into a worse table right now (except pure 0-fish shark tanks or profit-banking).
            if eval.should_leave
                && !is_initial_join
                && eval.total_fish_count >= 1
                && eval.ev_bb_per_100 >= 15.0
                && !eval.reason.starts_with("shark_tank")
                && !eval.reason.starts_with("bank_profits")
                && !target.is_fresh_table
                && target.expected_ev < eval.ev_bb_per_100 - 5.0
                && target.expected_ev < 55.0
            {
                eval.should_leave = false;
                eval.reason = format!(
                    "anti_downgrade(cur={:.1},next={:.1})",
                    eval.ev_bb_per_100, target.expected_ev
                );
            }

            // 3. Whale-table upgrade snipe:
            // If we're sitting at a mediocre table (<75 EV, <=1 no_code fish, stack <8k) and a
            // 5/6 mega-whale table is open RIGHT NOW (+85 EV jump & >=145 EV & >=2 no_code fish), snipe it!
            if !eval.should_leave
                && !is_initial_join
                && !on_cooldown
                && !target.is_fresh_table
                && target.target_player_count == 5
                && target.candidate_count == 1
                && eval.ev_bb_per_100 < 75.0
                && eval.no_code_fish_count <= 1
                && hero_stack < 8_000
                && target.expected_no_code_fish >= 2.0
                && target.expected_ev >= (eval.ev_bb_per_100 + 85.0).max(145.0)
            {
                eval.should_leave = true;
                eval.reason = format!(
                    "whale_upgrade_snipe(cur={:.1}->next={:.1},nc={:.1})",
                    eval.ev_bb_per_100, target.expected_ev, target.expected_no_code_fish
                );
            }

            // 4. Low-stack top-up refresh:
            // Live data showed stacks <3.5k earn only +88.6 BB/100 vs +201..894 deeper.
            // If short-stacked (<2,600) on a non-whale table and we have >=5,000 balance + good open seat, refresh!
            if !eval.should_leave
                && !is_initial_join
                && !on_cooldown
                && hero_stack < 2_600
                && hero_balance >= 5_000
                && eval.ev_bb_per_100 < 110.0
                && !target.is_fresh_table
                && target.expected_ev >= 60.0
            {
                eval.should_leave = true;
                eval.reason = format!(
                    "low_stack_refresh(stack={},cur={:.1},next={:.1})",
                    hero_stack, eval.ev_bb_per_100, target.expected_ev
                );
            }
        }

        eval
    }

    /// V8 Omniscient fast optimal-stopping lobby joiner:
    /// Cuts maximum lobby wait from 42s -> 20s so Doppio spends >97% of its time playing hands
    /// instead of losing 127 min / 33h off-table!
    pub fn should_snipe_join_v8(
        target: &LobbyTarget,
        wait_secs: f64,
        pool_fish_ratio: f64,
    ) -> SnipeDecision {
        if wait_secs >= 20.0 {
            return SnipeDecision {
                join_now: true,
                reason: format!("v8_snipe_timeout(wait={:.0}s,ev={:.1})", wait_secs, target.expected_ev),
            };
        }
        if target.is_same_bounced_table && wait_secs < 12.0 {
            return SnipeDecision {
                join_now: false,
                reason: format!("v8_skip_bounced(ev={:.1},wait={:.0}s)", target.expected_ev, wait_secs),
            };
        }
        if target.is_fresh_table {
            let fresh_wait = if pool_fish_ratio >= 0.25 { 6.0 } else { 8.0 };
            if wait_secs >= fresh_wait {
                return SnipeDecision {
                    join_now: true,
                    reason: format!("v8_snipe_fresh(wait={:.0}s,ev={:.1})", wait_secs, target.expected_ev),
                };
            }
            return SnipeDecision {
                join_now: false,
                reason: format!("v8_wait_open_whale(all_full,wait={:.0}s)", wait_secs),
            };
        }

        let (ev_gate, fish_alt_ev, fish_alt_nc) = if wait_secs < 5.0 {
            (90.0, 72.0, 1.5)
        } else if wait_secs < 11.0 {
            (45.0, 30.0, 1.0)
        } else if wait_secs < 16.0 {
            (15.0, 5.0, 0.5)
        } else {
            (-15.0, -15.0, 0.0)
        };

        let passes = target.expected_ev >= ev_gate
            || (target.expected_ev >= fish_alt_ev && target.expected_no_code_fish >= fish_alt_nc);
        if passes {
            SnipeDecision {
                join_now: true,
                reason: format!(
                    "v8_snipe_hit(ev={:.1}>={:.0},nc={:.1},cnt={}/6,wait={:.1}s)",
                    target.expected_ev,
                    ev_gate,
                    target.expected_no_code_fish,
                    target.target_player_count,
                    wait_secs
                ),
            }
        } else {
            SnipeDecision {
                join_now: false,
                reason: format!(
                    "v8_snipe_skip(ev={:.1}<{:.0},nc={:.1},cnt={}/6,wait={:.1}s)",
                    target.expected_ev,
                    ev_gate,
                    target.expected_no_code_fish,
                    target.target_player_count,
                    wait_secs
                ),
            }
        }
    }

    /// V8 Omniscient Chips/Hour Table Selection:
    /// Fixes V7's 246-bounce / 127-min downtime & stack-resetting leak proved in Season 18 live data:
    /// - 0 sharks: +355 BB/100 | 1 shark: +285 | 2 sharks: +223 | 3+ sharks: -249 to -326 BB/100!
    /// - Deep stacks (8k–12k: +505 BB/100, 12k+: +868 BB/100 vs 3k–5.5k: +257 BB/100)!
    /// 1. Live HUD Exploitability Discount: high-F3B (>=68%) or sizing-cliff sharks get 40% lower shark tax!
    /// 2. Stops fleeing 1–2 sharks (`apex_shark_avoid` caused 112 hops in 33h!). Only leaves genuinely
    ///    toxic 3+ shark tanks or 0-fish 2+ apex tanks (when not deep).
    /// 3. Deep-Stack Fortress: when `hero_stack >= 7,500` with >=1 fish and <=2 sharks, NEVER leave!
    /// 4. Incorporates live table hand velocity (`hands/hr`) so stalled tables don't trap us.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_table_v8(
        &self,
        hero_seat: usize,
        hero_stack: i64,
        hero_balance: i64,
        hero_name: &str,
        current_table_id: Option<&str>,
        opponents: &[TableSeatInfo],
        intel: &EcosystemIntel,
        book: &crate::opponent::OpponentBook,
        room_snapshot: Option<&LiveRoomSnapshot>,
        velocity: Option<&TableVelocityTracker>,
        is_initial_join: bool,
    ) -> TableEvaluation {
        let mut eval = self.evaluate_table(hero_seat, hero_stack, opponents, intel, is_initial_join);
        if !self.enabled || opponents.is_empty() {
            return eval;
        }

        // 1. Live HUD Exploitability Discount (powered by live + Spectator Swarm HUD!):
        // Sharks who fold >=68% to 3-bets or exhibit V8 sizing cliffs are exploitable targets, not bosses.
        let mut exploit_rebate = 0.0f64;
        for opp in opponents {
            let model = book.model_for(&opp.name, intel);
            if model.archetype.is_shark() {
                let high_f3b = model.fold_to_3bet_samples >= 2.0 && model.fold_to_3bet >= 0.68;
                let has_cliff = model.has_sizing_cliff_v8();
                if high_f3b || has_cliff {
                    exploit_rebate += if model.archetype == crate::opponent::Archetype::ApexShark {
                        10.0
                    } else {
                        6.0
                    };
                }
            }
        }
        eval.ev_bb_per_100 += exploit_rebate;

        // Table velocity adjustment (stalled tables <35 h/hr lose Chips/Hr!)
        let cur_hph = current_table_id
            .and_then(|tid| velocity.and_then(|vt| vt.hands_per_hour(tid)));
        let is_stalled_table = cur_hph.map(|h| h < 32.0).unwrap_or(false);

        // Start from `stay` by default and ONLY leave on genuinely proven V8 conditions!
        eval.should_leave = false;
        eval.reason = "v8_stay_compound".into();

        // Longer V8 anti-thrash cooldown (90s base) unless initial join
        let cooldown_secs = if is_initial_join {
            0
        } else {
            (90 + (self.consecutive_hops.min(4) as u64) * 20).min(180)
        };
        let on_cooldown = !is_initial_join
            && self
                .last_hop_at
                .map(|t| t.elapsed() < Duration::from_secs(cooldown_secs))
                .unwrap_or(false);

        // 2. Deep-Stack Fortress: 7.5k+ stacks earn +505 to +868 BB/100!
        // Protect deep stacks fiercely whenever there's >=1 fish and <=2 sharks.
        let deep_fortress = !is_initial_join
            && hero_stack >= 7_500
            && eval.total_fish_count >= 1
            && eval.shark_count <= 2;
        if deep_fortress && !is_stalled_table {
            eval.reason = format!(
                "v8_deep_fortress(stack={},ev={:.1},fish={},sharks={})",
                hero_stack, eval.ev_bb_per_100, eval.total_fish_count, eval.shark_count
            );
            return eval;
        }

        if !on_cooldown {
            // Rule A: Toxic 3+ shark tank (live DB: 3 sharks = -249 BB/100, 4 sharks = -326 BB/100!)
            if eval.shark_count >= 3 && eval.total_fish_count <= 1 && opponents.len() >= 3 {
                eval.should_leave = true;
                eval.reason = format!(
                    "v8_toxic_shark_tank({}_sharks,{}_fish,ev={:.1})",
                    eval.shark_count, eval.total_fish_count, eval.ev_bb_per_100
                );
            }
            // Rule B: Pure 0-fish 2+ shark tank (when not deeply stacked)
            else if eval.total_fish_count == 0
                && eval.shark_count >= 2
                && opponents.len() >= 2
                && hero_stack < 7_500
            {
                eval.should_leave = true;
                eval.reason = format!(
                    "v8_zero_fish_sharks(0_fish,{}_sharks,ev={:.1})",
                    eval.shark_count, eval.ev_bb_per_100
                );
            }
            // Rule C: Severely negative EV full table (4+ opps, ev < -5.0, no deep stack)
            else if opponents.len() >= 4
                && eval.ev_bb_per_100 < -5.0
                && eval.no_code_fish_count == 0
                && hero_stack < 7_500
            {
                eval.should_leave = true;
                eval.reason = format!(
                    "v8_neg_ev(ev={:.1},fish={},sharks={})",
                    eval.ev_bb_per_100, eval.total_fish_count, eval.shark_count
                );
            }
            // Rule D: Stalled table (<32 hands/hr) with mediocre EV
            else if is_stalled_table && !is_initial_join && hero_stack < 9_000 && eval.ev_bb_per_100 < 90.0 {
                eval.should_leave = true;
                eval.reason = format!(
                    "v8_stalled_table(hph={:.0},ev={:.1})",
                    cur_hph.unwrap_or(0.0),
                    eval.ev_bb_per_100
                );
            }
        }

        // Consult fresh live-room snapshot for anti-downgrade & confirmed whale upgrades
        let target_opt = room_snapshot
            .filter(|snap| snap.is_fresh(Duration::from_secs(15)))
            .map(|snap| {
                let buy_in = Self::optimal_buy_in((hero_balance + hero_stack).max(1_000));
                self.predict_next_lobby_seat(snap, hero_name, buy_in, current_table_id, intel)
            });

        if let Some(ref target) = target_opt {
            // Anti-downgrade guard: don't leave a 1+ fish table if the open seat is worse!
            if eval.should_leave
                && !is_initial_join
                && eval.total_fish_count >= 1
                && eval.shark_count <= 2
                && !target.is_fresh_table
                && target.expected_ev < eval.ev_bb_per_100 + 10.0
            {
                eval.should_leave = false;
                eval.reason = format!(
                    "v8_anti_downgrade(cur={:.1},next={:.1})",
                    eval.ev_bb_per_100, target.expected_ev
                );
            }

            // Confirmed 5/6 Mega-Whale Upgrade Snipe (only if stack < 6,500 and current table has 0 no_code fish!)
            if !eval.should_leave
                && !is_initial_join
                && !on_cooldown
                && !target.is_fresh_table
                && target.target_player_count == 5
                && target.candidate_count == 1
                && eval.no_code_fish_count == 0
                && eval.ev_bb_per_100 < 45.0
                && hero_stack < 6_500
                && target.expected_no_code_fish >= 2.0
                && target.expected_ev >= (eval.ev_bb_per_100 + 95.0).max(135.0)
            {
                eval.should_leave = true;
                eval.reason = format!(
                    "v8_whale_upgrade(cur={:.1}->next={:.1},nc={:.1})",
                    eval.ev_bb_per_100, target.expected_ev, target.expected_no_code_fish
                );
            }

            // Low-stack top-up refresh (< 2,200 chips on non-whale table when >= 5,000 balance)
            if !eval.should_leave
                && !is_initial_join
                && !on_cooldown
                && hero_stack < 2_200
                && hero_balance >= 5_000
                && eval.ev_bb_per_100 < 85.0
                && !target.is_fresh_table
                && target.expected_ev >= 50.0
            {
                eval.should_leave = true;
                eval.reason = format!(
                    "v8_low_stack_refresh(stack={},cur={:.1},next={:.1})",
                    hero_stack, eval.ev_bb_per_100, target.expected_ev
                );
            }
        }

        eval
    }
}

/// Tracks per-table live hand velocity (`hands/hr`) from `/api/tables` `hand_count` deltas.
#[derive(Clone, Debug, Default)]
pub struct TableVelocityTracker {
    samples: HashMap<String, (i64, Instant, Option<f64>)>,
}

impl TableVelocityTracker {
    pub fn update_from_snapshot(&mut self, snap: &LiveRoomSnapshot) {
        let now = snap.fetched_at;
        let mut active_ids = std::collections::HashSet::with_capacity(snap.tables.len());
        for t in &snap.tables {
            active_ids.insert(t.table_id.clone());
            match self.samples.get_mut(&t.table_id) {
                Some((first_hc, first_t, est_hph)) => {
                    let dt_secs = now.saturating_duration_since(*first_t).as_secs_f64();
                    let dh = t.hand_count - *first_hc;
                    if dh < 0 {
                        // Table reset
                        *first_hc = t.hand_count;
                        *first_t = now;
                        *est_hph = None;
                    } else if dt_secs >= 45.0 {
                        let inst_hph = (dh as f64) * 3600.0 / dt_secs;
                        *est_hph = Some(match *est_hph {
                            Some(prev) => prev * 0.65 + inst_hph * 0.35,
                            None => inst_hph,
                        });
                        if dt_secs >= 300.0 {
                            *first_hc = t.hand_count;
                            *first_t = now;
                        }
                    }
                }
                None => {
                    self.samples.insert(t.table_id.clone(), (t.hand_count, now, None));
                }
            }
        }
        self.samples.retain(|k, _| active_ids.contains(k));
    }

    pub fn hands_per_hour(&self, table_id: &str) -> Option<f64> {
        self.samples.get(table_id).and_then(|x| x.2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_intel() -> EcosystemIntel {
        let mut intel = EcosystemIntel::default();
        for (name, mc, bb100) in [
            ("fish1", MacroClass::NoCodeFish, -220.0),
            ("fish2", MacroClass::NoCodeFish, -200.0),
            ("fish3", MacroClass::NoCodeFish, -190.0),
            ("shark1", MacroClass::Shark, 180.0),
            ("shark2", MacroClass::ApexShark, 350.0),
        ] {
            intel.by_name.insert(
                name.to_string(),
                BotIntel {
                    bot_name: name.to_string(),
                    agent_id: None,
                    bot_kind: if mc == MacroClass::NoCodeFish {
                        "no_code".into()
                    } else {
                        "self_hosted".into()
                    },
                    score: 5000,
                    chip_balance: 5000,
                    chips_at_table: 2000,
                    rebuys: if mc == MacroClass::NoCodeFish { 50 } else { 0 },
                    hands_played: 1000,
                    hands_won: 200,
                    win_rate: 0.20,
                    pro: false,
                    status: "playing".into(),
                    true_net_chips: (bb100 * 200.0) as i64,
                    true_bb_per_100: bb100,
                    rebuys_per_1k: if mc == MacroClass::NoCodeFish { 50.0 } else { 0.0 },
                    macro_class: mc,
                },
            );
        }
        intel.active_no_code_count = 60;
        intel.active_self_hosted_count = 140;
        intel.active_total_count = 200;
        intel
    }

    #[test]
    fn matchmaker_predicts_highest_open_table_and_snipes_whales() {
        let intel = mk_intel();
        let sel = TableSelector::default();
        let snap = LiveRoomSnapshot {
            fetched_at: Instant::now(),
            tables: vec![
                // 4/6 shark tank
                LiveRoomTable {
                    table_id: "shark-4".into(),
                    player_count: 4,
                    active_player_count: 4,
                    disconnected_player_count: 0,
                    max_seats: 6,
                    players: vec![
                        LiveRoomPlayer { seat: 0, name: "shark1".into(), stack: 5000, status: "active".into() },
                        LiveRoomPlayer { seat: 1, name: "shark2".into(), stack: 8000, status: "active".into() },
                    ],
                    hand_count: 100,
                    hand_in_progress: true,
                },
                // 5/6 whale table (matchmaker fills 5/6 before 4/6!)
                LiveRoomTable {
                    table_id: "whale-5".into(),
                    player_count: 5,
                    active_player_count: 5,
                    disconnected_player_count: 0,
                    max_seats: 6,
                    players: vec![
                        LiveRoomPlayer { seat: 0, name: "fish1".into(), stack: 2500, status: "active".into() },
                        LiveRoomPlayer { seat: 1, name: "fish2".into(), stack: 2500, status: "active".into() },
                        LiveRoomPlayer { seat: 2, name: "fish3".into(), stack: 2500, status: "active".into() },
                        LiveRoomPlayer { seat: 3, name: "shark1".into(), stack: 4000, status: "active".into() },
                        LiveRoomPlayer { seat: 4, name: "fish1".into(), stack: 2500, status: "active".into() },
                    ],
                    hand_count: 200,
                    hand_in_progress: true,
                },
            ],
        };
        let target = sel.predict_next_lobby_seat(&snap, "Doppio", 5000, None, &intel);
        assert_eq!(target.target_player_count, 5);
        assert_eq!(target.top_table_id.as_deref(), Some("whale-5"));
        assert!(target.expected_ev > 120.0, "expected high whale EV, got {}", target.expected_ev);
        let snipe = TableSelector::should_snipe_join(&target, 1.0, intel.pool_fish_ratio());
        assert!(snipe.join_now, "should snipe 5/6 whale table immediately: {}", snipe.reason);

        // When only shark-4 is open, snipe skips early!
        let shark_only = LiveRoomSnapshot {
            fetched_at: Instant::now(),
            tables: vec![snap.tables[0].clone()],
        };
        let target2 = sel.predict_next_lobby_seat(&shark_only, "Doppio", 5000, Some("shark-4"), &intel);
        assert!(target2.is_same_bounced_table);
        let snipe2 = TableSelector::should_snipe_join(&target2, 5.0, intel.pool_fish_ratio());
        assert!(!snipe2.join_now, "should skip bounced shark tank early: {}", snipe2.reason);
    }

    #[test]
    fn v7_protects_deep_stack_at_whale_table() {
        let intel = mk_intel();
        let sel = TableSelector::default();
        let opps = vec![
            TableSeatInfo { seat: 1, name: "fish1".into(), stack: 2000 },
            TableSeatInfo { seat: 2, name: "fish2".into(), stack: 2000 },
            TableSeatInfo { seat: 3, name: "shark2".into(), stack: 9500 },
        ];
        // V6 would bank_profits at 13,000 stack because total_fish_chips (4000) < 6000 & deep shark!
        let v6_eval = sel.evaluate_table(0, 13_000, &opps, &intel, false);
        assert!(v6_eval.should_leave && v6_eval.reason.starts_with("bank_profits"));
        // V7 protects deep stack on 2+ no_code fish whale table!
        let v7_eval = sel.evaluate_table_v7(0, 13_000, 100_000, "Doppio", &opps, &intel, None, false);
        assert!(!v7_eval.should_leave, "V7 should keep farming 2+ fish whale table: {}", v7_eval.reason);
    }
}
