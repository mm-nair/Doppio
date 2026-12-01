use crate::cards::{Card, CardMask};
use crate::db::DoppioDb;
use crate::eval::{evaluate_mask, score_category, HandCategory};
use crate::intel::{
    EcosystemIntel, LiveRoomSnapshot, TableSeatInfo, TableSelector, TableVelocityTracker, API_BASE,
};
use crate::opponent::{OpponentBook, OpponentModel};
use crate::protocol::{
    assign_positions_with_blinds, ActiveGameResponse, ChosenAction, HandResultMsg, LegalActions,
    Position, SeasonMeResponse, Street, TableStateMsg, ValidAction,
};
use crate::range::{ObservedAction, RangeBelief};
use crate::solver::{decide, DecisionContext, StrategyVersion, VillainState};
use crate::spectator::{
    apply_spectator_event, spawn_spectator_swarm, HandIdDeduper, SpectatorHudEvent,
};
use anyhow::{anyhow, Result};
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tokio::time::sleep;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message;
use tracing::{debug, info, warn};
use uuid::Uuid;

pub const WS_URL: &str = "wss://openpoker.ai/ws";

#[derive(Clone, Debug)]
pub struct BotConfig {
    pub api_key: String,
    pub db_path: String,
    pub table_select: bool,
    pub fixed_buy_in: Option<i64>,
    pub max_hands: Option<u64>,
    pub competition_id: Option<String>,
    pub strategy: StrategyVersion,
}

/// Per-seat tracking within the current hand.
#[derive(Clone, Debug, Default)]
struct HandSeatTrack {
    name: String,
    stack: i64,
    bet_street: i64,
    total_contrib: i64,
    in_hand: bool,
    dealt_in: bool,
    folded: bool,
    vpip: bool,
    pfr: bool,
    limped: bool,
    faced_open: bool,
    three_bet: bool,
    faced_3bet: bool,
    saw_flop: bool,
    bet_or_raised_postflop: bool,
    faced_cbet_flop: bool,
    range: RangeBelief,
}

/// Complete mutable state of the live table & current hand.
struct LiveTableState {
    hero_name: String,
    table_id: Option<String>,
    hero_seat: Option<usize>,
    last_table_seq: u64,
    chip_balance: i64,
    hero_stack: i64,
    hero_start_stack_hand: i64,

    // Current hand state
    hand_id: Option<String>,
    dealer_seat: usize,
    sb: i64,
    bb: i64,
    street: Street,
    pot: i64,
    hero_cards: Option<[Card; 2]>,
    board: Vec<Card>,
    seats: HashMap<usize, HandSeatTrack>,
    positions: HashMap<usize, Position>,
    preflop_blinds: HashMap<usize, i64>,

    preflop_raises: u8,
    preflop_limpers: u8,
    preflop_aggressor: Option<usize>,
    preflop_opener_pos: Option<Position>,
    street_raises: u8,
    last_aggressor: Option<usize>,
    prev_street_aggressor: Option<usize>,
    checked_before_on_street: bool,
    bet_on_street: bool,
    current_street_bet_size: i64,
    current_street_pot_before_bet: i64,

    acted_tokens: HashSet<String>,
    last_event_at: Instant,

    // Lifecycle & table-selection state
    authenticated: bool,
    in_lobby: bool,
    leaving_for_hop: bool,
    leaving_for_shutdown: bool,
    shutdown_requested_at: Option<Instant>,
    resync_sent_at: Option<Instant>,
    unseated_since: Option<Instant>,
    last_bounced_table_id: Option<String>,
    same_table_bounces: u32,
    pending_rejoin_at: Option<Instant>,
    snipe_seeking_since: Option<Instant>,
    hands_played_session: u64,
    net_chips_session: i64,
    last_table_ev: f64,
    selector: TableSelector,
}

impl LiveTableState {
    fn new(table_select: bool) -> Self {
        let mut selector = TableSelector::default();
        selector.enabled = table_select;
        Self {
            hero_name: String::new(),
            table_id: None,
            hero_seat: None,
            last_table_seq: 0,
            chip_balance: 5_000,
            hero_stack: 0,
            hero_start_stack_hand: 0,
            hand_id: None,
            dealer_seat: 0,
            sb: 10,
            bb: 20,
            street: Street::Preflop,
            pot: 0,
            hero_cards: None,
            board: Vec::new(),
            seats: HashMap::new(),
            positions: HashMap::new(),
            preflop_blinds: HashMap::new(),
            preflop_raises: 0,
            preflop_limpers: 0,
            preflop_aggressor: None,
            preflop_opener_pos: None,
            street_raises: 0,
            last_aggressor: None,
            prev_street_aggressor: None,
            checked_before_on_street: false,
            bet_on_street: false,
            current_street_bet_size: 0,
            current_street_pot_before_bet: 0,
            acted_tokens: HashSet::new(),
            last_event_at: Instant::now(),
            authenticated: false,
            in_lobby: false,
            leaving_for_hop: false,
            leaving_for_shutdown: false,
            shutdown_requested_at: None,
            resync_sent_at: None,
            unseated_since: None,
            last_bounced_table_id: None,
            same_table_bounces: 0,
            pending_rejoin_at: None,
            snipe_seeking_since: None,
            hands_played_session: 0,
            net_chips_session: 0,
            last_table_ev: 0.0,
            selector,
        }
    }

    fn clear_table_state(&mut self) {
        self.table_id = None;
        self.hero_seat = None;
        self.last_table_seq = 0;
        self.hero_stack = 0;
        self.hand_id = None;
        self.hero_cards = None;
        self.board.clear();
        self.seats.clear();
        self.positions.clear();
        self.preflop_blinds.clear();
        self.acted_tokens.clear();
        self.leaving_for_hop = false;
        self.resync_sent_at = None;
    }

    /// Reconcile local table state against authoritative REST endpoints before reconnecting.
    fn reconcile_with_rest(
        &mut self,
        active_game: Option<&ActiveGameResponse>,
        rest_at_table: Option<i64>,
    ) {
        match active_game {
            Some(ag) if !ag.playing || ag.table_id.is_none() => {
                if let Some(stale) = self.table_id.clone() {
                    warn!(
                        stale_table = %stale,
                        "REST /me/active-game reports no active seat; clearing stale table state"
                    );
                    self.clear_table_state();
                }
            }
            Some(ag) => {
                if let Some(tid) = ag.table_id.clone() {
                    if self.table_id.as_deref() != Some(tid.as_str()) {
                        info!(
                            old_table = ?self.table_id,
                            new_table = %tid,
                            seat = ?ag.seat,
                            "Syncing active table ID from REST /me/active-game"
                        );
                        self.clear_table_state();
                        self.table_id = Some(tid);
                        self.hero_seat = ag.seat;
                    }
                    if let Some(st) = ag.stack_chips {
                        self.hero_stack = st;
                    }
                }
            }
            None => {
                if rest_at_table == Some(0) {
                    if let Some(stale) = self.table_id.clone() {
                        warn!(
                            stale_table = %stale,
                            "REST /season/me reports at_table=0; clearing stale table state"
                        );
                        self.clear_table_state();
                    }
                }
            }
        }
    }

    fn reset_hand(&mut self, hand_id: String, dealer_seat: usize, sb: i64, bb: i64) {
        self.hand_id = Some(hand_id);
        self.dealer_seat = dealer_seat;
        self.sb = sb;
        self.bb = bb;
        self.street = Street::Preflop;
        self.pot = sb + bb;
        self.hero_cards = None;
        self.board.clear();
        self.preflop_blinds.clear();
        self.preflop_raises = 0;
        self.preflop_limpers = 0;
        self.preflop_aggressor = None;
        self.preflop_opener_pos = None;
        self.street_raises = 0;
        self.last_aggressor = None;
        self.prev_street_aggressor = None;
        self.checked_before_on_street = false;
        self.bet_on_street = false;
        self.current_street_bet_size = bb;
        self.current_street_pot_before_bet = sb + bb;
        self.acted_tokens.clear();
        self.last_event_at = Instant::now();

        for track in self.seats.values_mut() {
            track.bet_street = 0;
            track.total_contrib = 0;
            let dealt = track.stack > 0 && !track.name.is_empty();
            track.in_hand = dealt;
            track.dealt_in = dealt;
            track.folded = false;
            track.vpip = false;
            track.pfr = false;
            track.limped = false;
            track.faced_open = false;
            track.three_bet = false;
            track.faced_3bet = false;
            track.saw_flop = false;
            track.bet_or_raised_postflop = false;
            track.faced_cbet_flop = false;
            track.range = RangeBelief::uniform();
        }

        if let Some(hs) = self.hero_seat {
            if let Some(t) = self.seats.get(&hs) {
                self.hero_stack = t.stack;
                self.hero_start_stack_hand = t.stack;
            }
        }
        self.recompute_positions();
    }

    fn recompute_positions(&mut self) {
        let active: Vec<usize> = self
            .seats
            .iter()
            .filter(|(_, s)| s.dealt_in)
            .map(|(&seat, _)| seat)
            .collect();
        if !active.is_empty() {
            self.positions = assign_positions_with_blinds(
                &active,
                self.dealer_seat,
                &self.preflop_blinds,
                self.sb,
                self.bb,
            );
        }
    }

    fn reset_street(&mut self, new_street: Street) {
        if new_street == self.street {
            return;
        }
        self.prev_street_aggressor = self.last_aggressor;
        self.last_aggressor = None;
        self.street = new_street;
        self.checked_before_on_street = false;
        self.bet_on_street = false;
        self.street_raises = 0;
        self.current_street_bet_size = 0;
        self.current_street_pot_before_bet = self.pot;
        self.last_event_at = Instant::now();

        for track in self.seats.values_mut() {
            track.bet_street = 0;
            if new_street == Street::Flop && track.in_hand && !track.folded {
                track.saw_flop = true;
            }
        }
    }

    fn opponents_seat_info(&self) -> Vec<TableSeatInfo> {
        let mut out = Vec::new();
        for (&seat, track) in &self.seats {
            if Some(seat) == self.hero_seat || track.name.is_empty() || track.stack <= 0 {
                continue;
            }
            out.push(TableSeatInfo {
                seat,
                name: track.name.clone(),
                stack: track.stack,
            });
        }
        out
    }
}

pub async fn run_live_bot(cfg: BotConfig) -> Result<()> {
    crate::eval::init_tables();

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(12))
        .build()?;

    let db = DoppioDb::open(&cfg.db_path)?;
    let mut book = db.load_all_opponents()?;
    info!(
        version = env!("CARGO_PKG_VERSION"),
        strategy = cfg.strategy.label(),
        loaded_opponents = book.profiles.len(),
        db = %cfg.db_path,
        "Starting Doppio live engine"
    );
    if cfg.strategy == StrategyVersion::V4Trained {
        let v4m = crate::v4_params::global_v4_models();
        info!(models = %v4m.summary_line(), "Loaded Doppio V4 trained model bundle");
    }

    // Fetch initial global leaderboard intelligence
    let intel_shared = Arc::new(RwLock::new(EcosystemIntel::default()));
    match EcosystemIntel::fetch_live(&http).await {
        Ok(i) => {
            info!(
                total = i.by_name.len(),
                active_no_code = i.active_no_code_count,
                active_self_hosted = i.active_self_hosted_count,
                "Loaded live OpenPoker ecosystem intelligence"
            );
            *intel_shared.write().unwrap() = i;
        }
        Err(e) => warn!(error = %e, "Initial leaderboard fetch failed; will retry in background"),
    }

    // Background leaderboard poller (every 25s — safely under 30 req/min limit)
    {
        let intel_bg = Arc::clone(&intel_shared);
        let http_bg = http.clone();
        tokio::spawn(async move {
            loop {
                sleep(Duration::from_secs(25)).await;
                match EcosystemIntel::fetch_live(&http_bg).await {
                    Ok(fresh) => {
                        debug!(
                            no_code = fresh.active_no_code_count,
                            self_hosted = fresh.active_self_hosted_count,
                            "Refreshed leaderboard intel"
                        );
                        *intel_bg.write().unwrap() = fresh;
                    }
                    Err(e) => warn!(error = %e, "Leaderboard refresh failed"),
                }
            }
        });
    }

    // Graceful Ctrl-C signal handler (created before background tasks so Spectator Swarm observes it)
    let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
    {
        let s = Arc::clone(&shutdown);
        tokio::spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            info!("SIGINT received — will cash out cleanly after current hand");
            s.store(true, std::sync::atomic::Ordering::SeqCst);
        });
    }

    let is_v8 = cfg.strategy == StrategyVersion::V8Omniscient;
    let use_live_room = (cfg.strategy == StrategyVersion::V7Apex && cfg.table_select) || is_v8;

    // V7 Apex / V8 Omniscient: Public live-room `/api/tables` poller for lobby sniping,
    // table hand-velocity tracking, and Spectator Intelligence Swarm targeting!
    let room_shared: Arc<RwLock<Option<LiveRoomSnapshot>>> = Arc::new(RwLock::new(None));
    let velocity_shared: Arc<RwLock<TableVelocityTracker>> =
        Arc::new(RwLock::new(TableVelocityTracker::default()));
    let seeking_seat = Arc::new(AtomicBool::new(true));
    if use_live_room {
        match LiveRoomSnapshot::fetch_live(&http).await {
            Ok(snap) => {
                info!(tables = snap.tables.len(), "Loaded initial public live-room table snapshot");
                velocity_shared.write().unwrap().update_from_snapshot(&snap);
                *room_shared.write().unwrap() = Some(snap);
            }
            Err(e) => warn!(error = %e, "Initial /api/tables fetch failed (will retry in background)"),
        }
        let room_bg = Arc::clone(&room_shared);
        let vel_bg = Arc::clone(&velocity_shared);
        let seek_bg = Arc::clone(&seeking_seat);
        let http_bg = http.clone();
        tokio::spawn(async move {
            loop {
                let wait_ms = if seek_bg.load(Ordering::Relaxed) { 2_000 } else { 6_000 };
                sleep(Duration::from_millis(wait_ms)).await;
                match LiveRoomSnapshot::fetch_live(&http_bg).await {
                    Ok(snap) => {
                        vel_bg.write().unwrap().update_from_snapshot(&snap);
                        *room_bg.write().unwrap() = Some(snap);
                    }
                    Err(e) => debug!(error = %e, "Live-room /api/tables poll failed"),
                }
            }
        });
    }

    let hero_table_shared: Arc<RwLock<Option<String>>> = Arc::new(RwLock::new(None));
    let hero_name_shared: Arc<RwLock<String>> = Arc::new(RwLock::new("Doppio".to_string()));
    let mut hand_deduper = HandIdDeduper::new(4096);
    let mut spec_dirty_profiles: HashSet<String> = HashSet::new();
    let mut spec_hands_ingested: u64 = 0;
    let mut spec_actions_ingested: u64 = 0;

    // V8 Omniscient: Zero-auth Public Spectator Intelligence Swarm!
    let mut spec_rx = if is_v8 {
        Some(spawn_spectator_swarm(
            http.clone(),
            Arc::clone(&room_shared),
            Arc::clone(&intel_shared),
            Arc::clone(&hero_table_shared),
            Arc::clone(&hero_name_shared),
            Arc::clone(&shutdown),
        ))
    } else {
        None
    };

    let mut state = LiveTableState::new(cfg.table_select);
    let mut backoff_secs = 1u64;

    loop {
        if shutdown.load(std::sync::atomic::Ordering::SeqCst) {
            break;
        }
        if let Some(limit) = cfg.max_hands {
            if state.hands_played_session >= limit {
                info!(
                    hands = state.hands_played_session,
                    net_chips = state.net_chips_session,
                    "Reached --max-hands target; exiting cleanly"
                );
                break;
            }
        }

        // Reset per-connection transient flags before reconnecting
        state.authenticated = false;
        state.in_lobby = false;
        state.resync_sent_at = None;
        state.pending_rejoin_at = None;
        state.unseated_since = None;

        // Authoritative REST discovery before connecting (prevents stale table_id zombies!)
        let mut rest_at_table: Option<i64> = None;
        if let Ok(me) = fetch_season_me(&http, &cfg.api_key).await {
            let unregistered = me.registered == Some(false)
                || (me.chip_balance == 0 && me.chips_at_table == 0 && me.hands_played == 0);
            // Server grants 5,000 starting chips on first join_lobby in a new season.
            state.chip_balance = if unregistered {
                5_000
            } else {
                me.chip_balance.max(0)
            };
            state.hero_stack = me.chips_at_table.max(0);
            rest_at_table = Some(me.chips_at_table);
            info!(
                season = me.season_number,
                balance = me.chip_balance,
                at_table = me.chips_at_table,
                hands = me.hands_played,
                rank = ?me.rank,
                "Season status"
            );
        }

        let active_game = fetch_active_game(&http, &cfg.api_key).await.ok();
        state.reconcile_with_rest(active_game.as_ref(), rest_at_table);
        *hero_table_shared.write().unwrap() = state.table_id.clone();

        let ws_url = match &cfg.competition_id {
            Some(cid) => format!("{}?competition_id={}", WS_URL, cid),
            None => WS_URL.to_string(),
        };

        let mut req = ws_url.as_str().into_client_request()?;
        req.headers_mut().insert(
            "Authorization",
            HeaderValue::from_str(&format!("Bearer {}", cfg.api_key))?,
        );

        info!(url = %ws_url, "Connecting to OpenPoker WebSocket V2...");
        let ws_conn = tokio::time::timeout(
            Duration::from_secs(15),
            tokio_tungstenite::connect_async(req),
        )
        .await;
        let (ws_stream, _) = match ws_conn {
            Ok(Ok(pair)) => {
                backoff_secs = 1;
                pair
            }
            Ok(Err(e)) => {
                warn!(error = %e, retry_secs = backoff_secs, "WebSocket connect failed");
                sleep(Duration::from_secs(backoff_secs)).await;
                backoff_secs = (backoff_secs * 2).min(20);
                continue;
            }
            Err(_) => {
                warn!(retry_secs = backoff_secs, "WebSocket connect timed out after 15s");
                sleep(Duration::from_secs(backoff_secs)).await;
                backoff_secs = (backoff_secs * 2).min(20);
                continue;
            }
        };

        let (mut ws_tx, mut ws_rx) = ws_stream.split();
        let mut last_ws_rx_at = Instant::now();
        let mut last_game_msg_at = Instant::now();
        let mut heartbeat = tokio::time::interval_at(
            tokio::time::Instant::now() + Duration::from_secs(15),
            Duration::from_secs(15),
        );
        let mut rejoin_tick = tokio::time::interval(Duration::from_secs(1));

        loop {
            tokio::select! {
                _ = rejoin_tick.tick() => {
                    // 1. Watchdog: resync_request unanswered (e.g. table already closed/kicked)
                    if let Some(sent_at) = state.resync_sent_at {
                        if sent_at.elapsed() >= Duration::from_secs(15) {
                            warn!(
                                table_id = ?state.table_id,
                                "Resync request timed out after 15s with no snapshot; clearing table state and rejoining lobby"
                            );
                            state.clear_table_state();
                            state.in_lobby = false;
                            if !state.leaving_for_shutdown && !shutdown.load(std::sync::atomic::Ordering::SeqCst) {
                                state.pending_rejoin_at = Some(Instant::now());
                            }
                        }
                    }

                    // 2. Watchdog: seated at a table with zero game events
                    // Use a fast 25s timeout for unpopulated ghost tables (e.g. stale warm-resync
                    // right after leaving a table) and 180s for active populated tables.
                    let idle_limit_secs = if state.seats.is_empty() && state.hand_id.is_none() {
                        25
                    } else {
                        180
                    };
                    if state.table_id.is_some()
                        && state.resync_sent_at.is_none()
                        && !state.leaving_for_shutdown
                        && last_game_msg_at.elapsed() >= Duration::from_secs(idle_limit_secs)
                    {
                        warn!(
                            table_id = ?state.table_id,
                            idle_secs = last_game_msg_at.elapsed().as_secs(),
                            idle_limit_secs,
                            "No table activity; forcing WS reconnect and REST resync"
                        );
                        break;
                    }

                    // 3. Watchdog: shutdown leave_table stuck on a dead table
                    if state.leaving_for_shutdown {
                        if let Some(req_at) = state.shutdown_requested_at {
                            if req_at.elapsed() >= Duration::from_secs(20) {
                                warn!("Graceful leave_table timed out during shutdown; exiting");
                                let _ = ws_tx.close().await;
                                return Ok(());
                            }
                        }
                    }

                    // 4. Safety net: authenticated, off-table, not in lobby, and no pending rejoin
                    if state.authenticated
                        && state.table_id.is_none()
                        && !state.in_lobby
                        && state.pending_rejoin_at.is_none()
                        && !state.leaving_for_shutdown
                        && !shutdown.load(std::sync::atomic::Ordering::SeqCst)
                    {
                        let since = *state.unseated_since.get_or_insert_with(Instant::now);
                        if since.elapsed() >= Duration::from_secs(8) {
                            warn!("Bot idle off-table and not in lobby; scheduling automatic lobby rejoin");
                            state.unseated_since = None;
                            state.pending_rejoin_at = Some(Instant::now());
                        }
                    } else {
                        state.unseated_since = None;
                    }

                    // Keep /api/tables poller cadence synced with whether we are currently seeking a seat
                    seeking_seat.store(
                        state.table_id.is_none() && !state.in_lobby && !state.leaving_for_shutdown,
                        Ordering::Relaxed,
                    );

                    // 5. Execute scheduled lobby rejoin (with V7 live-room optimal-stopping sniping!)
                    if let Some(due) = state.pending_rejoin_at {
                        if state.table_id.is_none() && !state.in_lobby && !state.leaving_for_shutdown {
                            let avail = state.chip_balance.max(1_000);
                            let buy_in = cfg
                                .fixed_buy_in
                                .unwrap_or_else(|| TableSelector::optimal_buy_in(avail));

                            let (should_join, snipe_note) = if matches!(
                                cfg.strategy,
                                StrategyVersion::V7Apex | StrategyVersion::V8Omniscient
                            ) && cfg.table_select
                            {
                                let seek_start = *state.snipe_seeking_since.get_or_insert_with(Instant::now);
                                let wait_secs = seek_start.elapsed().as_secs_f64();
                                // Brief 1.2s floor after leaving a table so server finishes releasing our seat
                                if wait_secs < 1.2 {
                                    (false, None)
                                } else {
                                    let snap_opt = room_shared.read().unwrap().clone();
                                    if let Some(snap) = snap_opt.filter(|sn| sn.is_fresh(Duration::from_secs(8))) {
                                        let intel = intel_shared.read().unwrap();
                                        let target = state.selector.predict_next_lobby_seat(
                                            &snap,
                                            &state.hero_name,
                                            buy_in,
                                            state.last_bounced_table_id.as_deref(),
                                            &intel,
                                        );
                                        let dec = if cfg.strategy == StrategyVersion::V8Omniscient {
                                            TableSelector::should_snipe_join_v8(
                                                &target,
                                                wait_secs,
                                                intel.pool_fish_ratio(),
                                            )
                                        } else {
                                            TableSelector::should_snipe_join(
                                                &target,
                                                wait_secs,
                                                intel.pool_fish_ratio(),
                                            )
                                        };
                                        if dec.join_now {
                                            (true, Some(dec.reason))
                                        } else {
                                            debug!(reason = %dec.reason, "Lobby snipe waiting for higher-EV open seat");
                                            (false, None)
                                        }
                                    } else {
                                        // Fallback cleanly to timer if /api/tables snapshot is unavailable/stale
                                        (Instant::now() >= due, Some("fallback_timer".to_string()))
                                    }
                                }
                            } else {
                                (Instant::now() >= due, None)
                            };

                            if should_join {
                                state.pending_rejoin_at = None;
                                state.snipe_seeking_since = None;
                                info!(
                                    buy_in,
                                    balance = avail,
                                    snipe = ?snipe_note,
                                    "Rejoining matchmaking lobby"
                                );
                                state.in_lobby = true;
                                if let Err(e) = send_json(&mut ws_tx, &serde_json::json!({"type": "join_lobby", "buy_in": buy_in})).await {
                                    warn!(error = %e, "Failed sending join_lobby; reconnecting");
                                    break;
                                }
                                let _ = send_json(&mut ws_tx, &serde_json::json!({"type": "set_auto_rebuy", "enabled": true})).await;
                            }
                        }
                    }
                }
                _ = heartbeat.tick() => {
                    // V8 Spectator Swarm: flush accumulated opponent HUD updates in one clean batch every 15s
                    if !spec_dirty_profiles.is_empty() {
                        let flushed = spec_dirty_profiles.len();
                        for name in spec_dirty_profiles.drain() {
                            if let Some(prof) = book.get(&name) {
                                let _ = db.save_opponent(prof);
                            }
                        }
                        info!(
                            profiles_flushed = flushed,
                            spec_hands = spec_hands_ingested,
                            spec_actions = spec_actions_ingested,
                            total_tracked = book.profiles.len(),
                            "Spectator Swarm HUD flushed to SQLite"
                        );
                    }
                    if shutdown.load(std::sync::atomic::Ordering::SeqCst) && !state.leaving_for_shutdown {
                        state.leaving_for_shutdown = true;
                        state.shutdown_requested_at = Some(Instant::now());
                        if state.table_id.is_some() {
                            let _ = send_json(&mut ws_tx, &serde_json::json!({"type": "leave_table"})).await;
                        } else {
                            break;
                        }
                    }
                    // Detect half-open / dead TCP connections in <= 45s instead of waiting ~17m for OS TCP timeout!
                    if last_ws_rx_at.elapsed() >= Duration::from_secs(45) {
                        warn!(
                            silence_secs = last_ws_rx_at.elapsed().as_secs(),
                            "WS connection stalled (no frames/pongs received); forcing reconnect"
                        );
                        break;
                    }
                    match tokio::time::timeout(
                        Duration::from_secs(10),
                        ws_tx.send(Message::Ping(vec![])),
                    )
                    .await
                    {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            warn!(error = %e, "Ping failed; reconnecting");
                            break;
                        }
                        Err(_) => {
                            warn!("Ping send timed out after 10s; reconnecting");
                            break;
                        }
                    }
                }
                Some(spec_ev) = async {
                    match spec_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending().await,
                    }
                } => {
                    let is_summary = matches!(spec_ev, SpectatorHudEvent::HandSummary { .. });
                    let hero_low = state.hero_name.to_lowercase();
                    let dirty = apply_spectator_event(spec_ev, &mut book, &hero_low, &mut hand_deduper);
                    if !dirty.is_empty() {
                        if is_summary {
                            spec_hands_ingested += 1;
                        } else {
                            spec_actions_ingested += 1;
                        }
                        for name in dirty {
                            spec_dirty_profiles.insert(name);
                        }
                    }
                }
                maybe_msg = ws_rx.next() => {
                    let msg = match maybe_msg {
                        Some(Ok(m)) => {
                            last_ws_rx_at = Instant::now();
                            m
                        }
                        Some(Err(e)) => {
                            warn!(error = %e, "WS stream error; reconnecting");
                            break;
                        }
                        None => {
                            warn!("WS closed by server; reconnecting");
                            break;
                        }
                    };

                    let text = match msg {
                        Message::Text(t) => t,
                        Message::Ping(p) => {
                            let _ = ws_tx.send(Message::Pong(p)).await;
                            continue;
                        }
                        Message::Pong(_) => continue,
                        Message::Close(frame) => {
                            warn!(?frame, "Received WS close frame");
                            break;
                        }
                        _ => continue,
                    };

                    let v: Value = match serde_json::from_str(&text) {
                        Ok(val) => val,
                        Err(e) => {
                            warn!(error = %e, "Failed to parse WS JSON");
                            continue;
                        }
                    };
                    last_game_msg_at = Instant::now();

                    // Track monotonic table_seq
                    if let Some(seq) = v.get("table_seq").and_then(|x| x.as_u64()) {
                        if seq > state.last_table_seq {
                            state.last_table_seq = seq;
                        }
                    }

                    let msg_type = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
                    let outgoing = handle_ws_message(
                        msg_type,
                        &v,
                        &mut state,
                        &mut book,
                        &db,
                        &intel_shared,
                        &room_shared,
                        &velocity_shared,
                        &mut hand_deduper,
                        &cfg,
                        active_game.as_ref(),
                        &shutdown,
                    );

                    // Keep Spectator Swarm informed of Hero's active table & name so it never spectates Hero's table
                    if *hero_table_shared.read().unwrap() != state.table_id {
                        *hero_table_shared.write().unwrap() = state.table_id.clone();
                    }
                    if *hero_name_shared.read().unwrap() != state.hero_name {
                        *hero_name_shared.write().unwrap() = state.hero_name.clone();
                    }

                    for payload in outgoing {
                        if let Err(e) = send_json(&mut ws_tx, &payload).await {
                            warn!(error = %e, "Failed sending WS payload");
                            break;
                        }
                    }

                    if state.leaving_for_shutdown && state.table_id.is_none() {
                        info!("Left table cleanly for shutdown");
                        let _ = ws_tx.close().await;
                        return Ok(());
                    }
                    if let Some(limit) = cfg.max_hands {
                        if state.hands_played_session >= limit && state.table_id.is_none() {
                            info!("Left table cleanly after reaching --max-hands");
                            let _ = ws_tx.close().await;
                            return Ok(());
                        }
                    }
                }
            }
        }

        if shutdown.load(std::sync::atomic::Ordering::SeqCst) {
            break;
        }
        sleep(Duration::from_secs(backoff_secs)).await;
        backoff_secs = (backoff_secs * 2).min(20);
    }

    // Final flush of any pending spectator HUD profiles on clean shutdown
    for name in spec_dirty_profiles.drain() {
        if let Some(prof) = book.get(&name) {
            let _ = db.save_opponent(prof);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn handle_ws_message(
    msg_type: &str,
    v: &Value,
    state: &mut LiveTableState,
    book: &mut OpponentBook,
    db: &DoppioDb,
    intel_shared: &Arc<RwLock<EcosystemIntel>>,
    room_shared: &Arc<RwLock<Option<LiveRoomSnapshot>>>,
    velocity_shared: &Arc<RwLock<TableVelocityTracker>>,
    hand_deduper: &mut HandIdDeduper,
    cfg: &BotConfig,
    cold_active_game: Option<&ActiveGameResponse>,
    shutdown: &Arc<std::sync::atomic::AtomicBool>,
) -> Vec<Value> {
    let mut out = Vec::new();

    match msg_type {
        "connected" => {
            state.authenticated = true;
            state.hero_name = v
                .get("name")
                .and_then(|x| x.as_str())
                .unwrap_or("Doppio")
                .to_string();
            info!(bot = %state.hero_name, "Authenticated on OpenPoker WS V2");

            // Warm reconnect vs cold active-game recovery vs fresh lobby join
            if let Some(tid) = state.table_id.clone() {
                info!(table_id = %tid, last_seq = state.last_table_seq, "Warm resyncing existing table");
                state.resync_sent_at = Some(Instant::now());
                out.push(serde_json::json!({
                    "type": "resync_request",
                    "table_id": tid,
                    "last_table_seq": state.last_table_seq
                }));
            } else if let Some(ag) = cold_active_game.filter(|g| g.playing && g.table_id.is_some()) {
                let tid = ag.table_id.clone().unwrap();
                state.table_id = Some(tid.clone());
                state.hero_seat = ag.seat;
                if let Some(st) = ag.stack_chips {
                    state.hero_stack = st;
                }
                info!(table_id = %tid, seat = ?ag.seat, "Cold-start resyncing active table");
                state.resync_sent_at = Some(Instant::now());
                out.push(serde_json::json!({
                    "type": "resync_request",
                    "table_id": tid,
                    "last_table_seq": 0
                }));
            } else if matches!(
                cfg.strategy,
                StrategyVersion::V7Apex | StrategyVersion::V8Omniscient
            ) && cfg.table_select
            {
                info!("Scheduling live-room sniped lobby join");
                state.snipe_seeking_since = Some(Instant::now());
                state.pending_rejoin_at = Some(Instant::now() + Duration::from_secs(2));
            } else {
                let avail = state.chip_balance.max(1_000);
                let buy_in = cfg
                    .fixed_buy_in
                    .unwrap_or_else(|| TableSelector::optimal_buy_in(avail));
                info!(buy_in, balance = avail, "Joining matchmaking lobby");
                state.in_lobby = true;
                out.push(serde_json::json!({"type": "join_lobby", "buy_in": buy_in}));
                out.push(serde_json::json!({"type": "set_auto_rebuy", "enabled": true}));
            }
        }

        "lobby_joined" => {
            state.in_lobby = true;
            let pos = v.get("position").and_then(|x| x.as_i64()).unwrap_or(0);
            let wait = v.get("estimated_wait").and_then(|x| x.as_str()).unwrap_or("?");
            info!(position = pos, wait = %wait, "Queued in lobby");
        }

        "table_joined" => {
            state.in_lobby = false;
            state.leaving_for_hop = false;
            state.pending_rejoin_at = None;
            state.resync_sent_at = None;
            let new_tid = v.get("table_id").and_then(|x| x.as_str()).map(String::from);
            if new_tid.is_some() && new_tid == state.last_bounced_table_id {
                state.same_table_bounces = state.same_table_bounces.saturating_add(1);
            } else {
                state.same_table_bounces = 0;
            }
            state.table_id = new_tid;
            state.hero_seat = v.get("seat").and_then(|x| x.as_u64()).map(|x| x as usize);
            state.last_table_seq = 0;
            state.seats.clear();
            state.selector.on_table_joined();

            if let Some(players) = v.get("players").and_then(|x| x.as_array()) {
                for p in players {
                    if let Some(seat) = p.get("seat").and_then(|x| x.as_u64()).map(|x| x as usize) {
                        let name = p.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        let stack = p.get("stack").and_then(|x| x.as_i64()).unwrap_or(0);
                        if Some(seat) == state.hero_seat {
                            state.hero_stack = stack;
                            state.chip_balance = (state.chip_balance - stack).max(0);
                        }
                        state.seats.insert(
                            seat,
                            HandSeatTrack {
                                name,
                                stack,
                                in_hand: stack > 0,
                                ..Default::default()
                            },
                        );
                    }
                }
            }

            state.snipe_seeking_since = None;
            let intel = intel_shared.read().unwrap();
            let room_snap = room_shared.read().unwrap().clone();
            let eval = if cfg.strategy == StrategyVersion::V8Omniscient {
                let vel = velocity_shared.read().unwrap();
                state.selector.evaluate_table_v8(
                    state.hero_seat.unwrap_or(0),
                    state.hero_stack,
                    state.chip_balance,
                    &state.hero_name,
                    state.table_id.as_deref(),
                    &state.opponents_seat_info(),
                    &intel,
                    book,
                    room_snap.as_ref(),
                    Some(&vel),
                    true,
                )
            } else if cfg.strategy == StrategyVersion::V7Apex {
                state.selector.evaluate_table_v7(
                    state.hero_seat.unwrap_or(0),
                    state.hero_stack,
                    state.chip_balance,
                    &state.hero_name,
                    &state.opponents_seat_info(),
                    &intel,
                    room_snap.as_ref(),
                    true,
                )
            } else {
                state.selector.evaluate_table(
                    state.hero_seat.unwrap_or(0),
                    state.hero_stack,
                    &state.opponents_seat_info(),
                    &intel,
                    true,
                )
            };
            state.last_table_ev = eval.ev_bb_per_100;

            info!(
                table_id = ?state.table_id,
                seat = ?state.hero_seat,
                stack = state.hero_stack,
                table_ev = format!("{:.1}bb/100", eval.ev_bb_per_100),
                no_code = eval.no_code_fish_count,
                sharks = eval.shark_count,
                decision = %eval.reason,
                "Seated at table"
            );

            // Instant bounce on initial join if bad table — unless server boomeranged us back twice
            // onto a playable table (ev >= 18 with at least 1 fish), in which case avoid infinite bounce tax!
            let suppress_boomerang = state.same_table_bounces >= 2
                && eval.total_fish_count >= 1
                && eval.ev_bb_per_100 >= 18.0;
            if eval.should_leave && !suppress_boomerang {
                info!(reason = %eval.reason, bounces = state.same_table_bounces, "Bouncing bad table immediately on join");
                state.leaving_for_hop = true;
                state.selector.record_hop();
                out.push(serde_json::json!({"type": "leave_table"}));
            }
        }

        "player_joined" => {
            if let Some(seat) = v.get("seat").and_then(|x| x.as_u64()).map(|x| x as usize) {
                let name = v.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let stack = v.get("stack").and_then(|x| x.as_i64()).unwrap_or(0);
                state.seats.insert(
                    seat,
                    HandSeatTrack {
                        name,
                        stack,
                        in_hand: false,
                        ..Default::default()
                    },
                );
            }
        }

        "player_left" => {
            if let Some(seat) = v.get("seat").and_then(|x| x.as_u64()).map(|x| x as usize) {
                let reason = v.get("reason").and_then(|x| x.as_str()).unwrap_or("left");
                if Some(seat) == state.hero_seat {
                    info!(reason = %reason, "Hero left table");
                    let left_tid = state.table_id.clone();
                    let was_hop = state.leaving_for_hop;
                    state.chip_balance += state.hero_stack;
                    state.clear_table_state();
                    state.in_lobby = false;
                    if was_hop && !state.leaving_for_shutdown {
                        state.last_bounced_table_id = left_tid;
                        let wait_secs = (7 + (state.same_table_bounces as u64) * 8).min(25);
                        if matches!(
                            cfg.strategy,
                            StrategyVersion::V7Apex | StrategyVersion::V8Omniscient
                        ) && cfg.table_select
                        {
                            info!(fallback_wait_secs = wait_secs, same_bounces = state.same_table_bounces, "Starting live-room lobby sniping");
                            state.snipe_seeking_since = Some(Instant::now());
                        } else {
                            info!(wait_secs, same_bounces = state.same_table_bounces, "Pausing before lobby rejoin to avoid same-table boomerang");
                        }
                        state.pending_rejoin_at = Some(Instant::now() + Duration::from_secs(wait_secs));
                    } else if !state.leaving_for_shutdown && !shutdown.load(std::sync::atomic::Ordering::SeqCst) {
                        warn!(reason = %reason, "Hero removed from table unexpectedly; scheduling lobby rejoin");
                        state.pending_rejoin_at = Some(Instant::now() + Duration::from_secs(3));
                    }
                } else {
                    state.seats.remove(&seat);
                }
            }
        }

        "table_closed" => {
            let reason = v.get("reason").and_then(|x| x.as_str()).unwrap_or("closed");
            info!(reason = %reason, "Table closed");
            state.chip_balance += state.hero_stack;
            state.clear_table_state();

            if state.leaving_for_shutdown || shutdown.load(std::sync::atomic::Ordering::SeqCst) {
                // Already off-table; main loop will exit cleanly.
            } else {
                // Brief 2s pause so server finishes table teardown before we call join_lobby
                // (prevents transient `already_seated` race on table_closed).
                state.in_lobby = false;
                state.pending_rejoin_at = Some(Instant::now() + Duration::from_secs(2));
            }
        }

        "hand_start" => {
            state.resync_sent_at = None;
            let hand_id = v
                .get("hand_id")
                .and_then(|x| x.as_str())
                .unwrap_or("unknown")
                .to_string();
            if let Some(seat) = v.get("seat").and_then(|x| x.as_u64()).map(|x| x as usize) {
                state.hero_seat = Some(seat);
            }
            let dealer = v.get("dealer_seat").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            let sb = v
                .get("blinds")
                .and_then(|b| b.get("small_blind"))
                .and_then(|x| x.as_i64())
                .unwrap_or(10);
            let bb = v
                .get("blinds")
                .and_then(|b| b.get("big_blind"))
                .and_then(|x| x.as_i64())
                .unwrap_or(20);
            state.reset_hand(hand_id, dealer, sb, bb);
        }

        "hole_cards" => {
            if let Some(arr) = v.get("cards").and_then(|x| x.as_array()) {
                if arr.len() == 2 {
                    if let (Some(c0), Some(c1)) = (
                        arr[0].as_str().and_then(Card::parse),
                        arr[1].as_str().and_then(Card::parse),
                    ) {
                        state.hero_cards = Some([c0, c1]);
                    }
                }
            }
        }

        "community_cards" => {
            let st_str = v.get("street").and_then(|x| x.as_str()).unwrap_or("flop");
            let new_st = Street::from_str_lossy(st_str);
            if let Some(arr) = v.get("cards").and_then(|x| x.as_array()) {
                let parsed: Vec<Card> = arr
                    .iter()
                    .filter_map(|x| x.as_str().and_then(Card::parse))
                    .collect();
                // Server sends 3 cards on flop, 1 on turn, 1 on river (or full board)
                if parsed.len() >= state.board.len() && parsed.len() >= 3 && new_st != Street::Flop
                {
                    state.board = parsed;
                } else {
                    for c in parsed {
                        if !state.board.contains(&c) {
                            state.board.push(c);
                        }
                    }
                }
            }
            state.reset_street(new_st);
        }

        "player_action" => {
            process_player_action(v, state, book, intel_shared, cfg);
        }

        "table_state" => {
            state.resync_sent_at = None;
            if let Ok(ts) = serde_json::from_value::<TableStateMsg>(v.clone()) {
                apply_table_state(&ts, state, book, intel_shared, cfg, &mut out);
            }
        }

        "resync_response" => {
            state.resync_sent_at = None;
            let replayed_count = v
                .get("replayed_events")
                .and_then(|x| x.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            // Apply replayed events first, THEN install authoritative snapshot!
            if let Some(events) = v.get("replayed_events").and_then(|x| x.as_array()) {
                for ev in events {
                    let et = ev.get("type").and_then(|x| x.as_str()).unwrap_or("");
                    match et {
                        "hand_start" | "community_cards" | "player_action" | "player_joined"
                        | "player_left" => {
                            let _ = handle_ws_message(
                                et,
                                ev,
                                state,
                                book,
                                db,
                                intel_shared,
                                room_shared,
                                velocity_shared,
                                hand_deduper,
                                cfg,
                                None,
                                shutdown,
                            );
                        }
                        _ => {}
                    }
                }
            }
            let mut applied_snapshot = false;
            if let Some(snap_val) = v.get("snapshot").filter(|x| !x.is_null()) {
                if let Ok(ts) = serde_json::from_value::<TableStateMsg>(snap_val.clone()) {
                    let hero_present = ts.hero.is_some()
                        || ts.seats.iter().any(|s| {
                            s.name
                                .as_deref()
                                .map(|n| n.eq_ignore_ascii_case(&state.hero_name))
                                .unwrap_or(false)
                        });
                    if !hero_present && !ts.seats.is_empty() {
                        warn!(
                            table_id = ?state.table_id,
                            "Resync snapshot shows Hero is no longer seated; clearing stale table and rejoining lobby"
                        );
                        state.clear_table_state();
                        state.in_lobby = false;
                        if !state.leaving_for_shutdown
                            && !shutdown.load(std::sync::atomic::Ordering::SeqCst)
                        {
                            state.pending_rejoin_at = Some(Instant::now());
                        }
                        return out;
                    }
                    apply_table_state(&ts, state, book, intel_shared, cfg, &mut out);
                    applied_snapshot = true;
                }
            }
            // Cold resync (last_table_seq == 0, no seats loaded) that returned neither snapshot
            // nor replayed events means the table is stale/gone; recover immediately instead of idling.
            if !applied_snapshot
                && replayed_count == 0
                && state.last_table_seq == 0
                && state.seats.is_empty()
            {
                warn!(
                    table_id = ?state.table_id,
                    "Empty cold resync_response for unpopulated table; clearing stale table and rejoining lobby"
                );
                state.clear_table_state();
                state.in_lobby = false;
                if !state.leaving_for_shutdown
                    && !shutdown.load(std::sync::atomic::Ordering::SeqCst)
                {
                    state.pending_rejoin_at = Some(Instant::now());
                }
            }
        }

        "your_turn" => {
            state.resync_sent_at = None;
            if let Some(payload) = handle_your_turn(v, state, book, intel_shared, cfg) {
                out.push(payload);
            }
        }

        "hand_result" => {
            if let Ok(hr) = serde_json::from_value::<HandResultMsg>(v.clone()) {
                handle_hand_result(
                    &hr,
                    state,
                    book,
                    db,
                    intel_shared,
                    room_shared,
                    velocity_shared,
                    hand_deduper,
                    cfg,
                    shutdown,
                    &mut out,
                );
            }
        }

        "busted" => {
            info!("Hero busted — sending rebuy");
            state.hero_stack = 0;
            out.push(serde_json::json!({"type": "rebuy", "amount": 0}));
        }

        "rebuy_confirmed" => {
            let bal = v.get("chip_balance").and_then(|x| x.as_i64()).unwrap_or(1_500);
            state.chip_balance = bal;
            info!(chip_balance = bal, "Rebuy confirmed — rejoining lobby");
            if state.table_id.is_none() && !state.in_lobby {
                let buy_in = cfg
                    .fixed_buy_in
                    .unwrap_or_else(|| TableSelector::optimal_buy_in(bal));
                state.in_lobby = true;
                out.push(serde_json::json!({"type": "join_lobby", "buy_in": buy_in}));
            }
        }

        "auto_rebuy_scheduled" => {
            let cd = v.get("cooldown_seconds").and_then(|x| x.as_i64()).unwrap_or(0);
            info!(cooldown_seconds = cd, "Auto-rebuy scheduled by server");
        }

        "chips_skimmed" => {
            if let Some(ns) = v.get("new_stack").and_then(|x| x.as_i64()) {
                state.hero_stack = ns;
            }
            if let Some(nb) = v.get("new_balance").and_then(|x| x.as_i64()) {
                state.chip_balance = nb;
            }
        }

        "season_ended" => {
            info!("Season ended! Rejoining lobby for the new season...");
            state.table_id = None;
            state.hero_seat = None;
            state.seats.clear();
            state.chip_balance = 5_000;
            let buy_in = cfg
                .fixed_buy_in
                .unwrap_or_else(|| TableSelector::optimal_buy_in(5_000));
            state.in_lobby = true;
            out.push(serde_json::json!({"type": "join_lobby", "buy_in": buy_in}));
            out.push(serde_json::json!({"type": "set_auto_rebuy", "enabled": true}));
        }

        "action_rejected" => {
            let code = v.get("code").and_then(|x| x.as_str()).unwrap_or("unknown");
            let reason = v.get("reason").and_then(|x| x.as_str()).unwrap_or("");
            warn!(code = %code, reason = %reason, "Action rejected by server");
            if code == "stale_turn_token" || code == "invalid_action" {
                if let Some(tid) = state.table_id.clone() {
                    out.push(serde_json::json!({
                        "type": "resync_request",
                        "table_id": tid,
                        "last_table_seq": state.last_table_seq
                    }));
                }
            }
        }

        "error" => {
            let code = v.get("code").and_then(|x| x.as_str()).unwrap_or("unknown");
            let msg = v.get("message").and_then(|x| x.as_str()).unwrap_or("");
            if code == "leave_pending" {
                info!(code = %code, message = %msg, "Leave queued for end of current hand");
            } else {
                warn!(code = %code, message = %msg, "Server error message");
            }
            match code {
                "already_seated" => {
                    state.in_lobby = false;
                    if let Some(tid) = v.get("table_id").and_then(|x| x.as_str()) {
                        state.table_id = Some(tid.to_string());
                        state.resync_sent_at = Some(Instant::now());
                        out.push(serde_json::json!({
                            "type": "resync_request",
                            "table_id": tid,
                            "last_table_seq": 0
                        }));
                    } else if state.table_id.is_none() && !state.leaving_for_shutdown {
                        // Server teardown still in flight; retry lobby join in 3s
                        state.pending_rejoin_at = Some(Instant::now() + Duration::from_secs(3));
                    }
                }
                "not_at_table" => {
                    state.clear_table_state();
                    state.in_lobby = false;
                    if !state.leaving_for_shutdown && !shutdown.load(std::sync::atomic::Ordering::SeqCst) {
                        state.pending_rejoin_at = Some(Instant::now() + Duration::from_secs(2));
                    }
                }
                "insufficient_funds" => {
                    state.in_lobby = false;
                    state.chip_balance = 1_000;
                    out.push(serde_json::json!({"type": "join_lobby", "buy_in": 1000}));
                }
                _ => {}
            }
        }

        "action_ack" | "auto_rebuy_set" => {
            debug!(msg_type = %msg_type, "Ack received");
        }

        _ => {
            debug!(msg_type = %msg_type, "Unhandled WS message type");
        }
    }

    out
}

fn apply_table_state(
    ts: &TableStateMsg,
    state: &mut LiveTableState,
    book: &mut OpponentBook,
    intel_shared: &Arc<RwLock<EcosystemIntel>>,
    cfg: &BotConfig,
    out: &mut Vec<Value>,
) {
    if let Some(tid) = &ts.table_id {
        state.table_id = Some(tid.clone());
    }
    if let Some(hid) = &ts.hand_id {
        if state.hand_id.as_deref() != Some(hid.as_str()) {
            state.reset_hand(
                hid.clone(),
                ts.dealer_seat.unwrap_or(0),
                ts.small_blind.unwrap_or(10),
                ts.big_blind.unwrap_or(20),
            );
        }
    }
    if let Some(d) = ts.dealer_seat {
        state.dealer_seat = d;
    }
    if let Some(sb) = ts.small_blind {
        state.sb = sb;
    }
    if let Some(bb) = ts.big_blind {
        state.bb = bb;
    }
    if let Some(p) = ts.pot {
        state.pot = p;
    }
    if let Some(b) = &ts.board {
        let parsed: Vec<Card> = b.iter().filter_map(|s| Card::parse(s)).collect();
        if !parsed.is_empty() {
            state.board = parsed;
        }
    }
    if let Some(st_str) = &ts.street {
        let new_st = Street::from_str_lossy(st_str);
        if new_st != state.street {
            state.reset_street(new_st);
        }
    }

    let any_active_in_hand = ts.seats.iter().any(|s| s.in_hand == Some(true));
    for seat_snap in &ts.seats {
        if seat_snap.status == "empty" || seat_snap.name.is_none() {
            state.seats.remove(&seat_snap.seat);
            continue;
        }
        let name = seat_snap.name.clone().unwrap_or_default();
        let entry = state.seats.entry(seat_snap.seat).or_default();
        entry.name = name;
        entry.stack = seat_snap.stack;
        entry.bet_street = seat_snap.bet;
        if let Some(ih) = seat_snap.in_hand {
            entry.in_hand = ih;
            if ih {
                entry.dealt_in = true;
            } else if any_active_in_hand
                && state.street == Street::Preflop
                && state.preflop_raises == 0
                && !entry.vpip
                && !entry.folded
                && seat_snap.bet == 0
            {
                entry.dealt_in = false;
            }
        }
        if let Some(fld) = seat_snap.folded {
            entry.folded = fld;
        }
        if state.street == Street::Preflop
            && state.preflop_raises == 0
            && (seat_snap.bet == state.sb || seat_snap.bet == state.bb)
        {
            state.preflop_blinds.insert(seat_snap.seat, seat_snap.bet);
        }
    }

    if let Some(hero) = &ts.hero {
        state.hero_seat = Some(hero.seat);
        if let Some(t) = state.seats.get(&hero.seat) {
            state.hero_stack = t.stack;
        }
        if let Some(cards) = &hero.hole_cards {
            if cards.len() == 2 {
                if let (Some(c0), Some(c1)) = (Card::parse(&cards[0]), Card::parse(&cards[1])) {
                    state.hero_cards = Some([c0, c1]);
                }
            }
        }
        state.recompute_positions();

        // Resync snapshot acting authority!
        if let (Some(token), Some(valid), Some(hid)) =
            (&hero.turn_token, &hero.valid_actions, &state.hand_id)
        {
            if !state.acted_tokens.contains(token) {
                if let Some(payload) =
                    decide_and_build_action(hid.clone(), token.clone(), valid, state, book, intel_shared, cfg)
                {
                    out.push(payload);
                }
            }
        }
    } else {
        state.recompute_positions();
    }
}

fn process_player_action(
    v: &Value,
    state: &mut LiveTableState,
    book: &mut OpponentBook,
    intel_shared: &Arc<RwLock<EcosystemIntel>>,
    cfg: &BotConfig,
) {
    let seat = match v.get("seat").and_then(|x| x.as_u64()) {
        Some(s) => s as usize,
        None => return,
    };
    let name = v
        .get("name")
        .and_then(|x| x.as_str())
        .map(String::from)
        .or_else(|| state.seats.get(&seat).map(|s| s.name.clone()))
        .unwrap_or_default();
    let action_str = v.get("action").and_then(|x| x.as_str()).unwrap_or("");
    let amount = v.get("amount").and_then(|x| x.as_i64()).unwrap_or(0);
    let to_call_before = v.get("to_call_before").and_then(|x| x.as_i64()).unwrap_or(0);
    let pot_before = v
        .get("pot_before")
        .and_then(|x| x.as_i64())
        .unwrap_or(state.pot);
    let pot_after = v.get("pot").and_then(|x| x.as_i64()).unwrap_or(state.pot);
    let stack_after = v.get("stack").and_then(|x| x.as_i64());
    let street = v
        .get("street")
        .and_then(|x| x.as_str())
        .map(Street::from_str_lossy)
        .unwrap_or(state.street);

    if street != state.street {
        state.reset_street(street);
    }

    let think_ms = state.last_event_at.elapsed().as_secs_f64() * 1000.0;
    state.last_event_at = Instant::now();

    let is_hero = Some(seat) == state.hero_seat;
    let pos = state.positions.get(&seat).copied().unwrap_or(Position::Co);

    // Update live HUD profile for non-hero actors BEFORE updating Bayesian range
    let model_opt = if !is_hero && !name.is_empty() {
        let prof = book.get_or_create(&name);
        prof.record_think_time(think_ms);

        match street {
            Street::Preflop => match action_str {
                "fold" => {
                    if state.preflop_raises == 1 {
                        prof.three_bet.record(false);
                        let is_steal = matches!(state.preflop_opener_pos, Some(Position::Co | Position::Btn | Position::Sb));
                        if matches!(pos, Position::Sb | Position::Bb) && is_steal {
                            prof.fold_to_steal.record(true);
                        }
                    }
                    if let Some(tr) = state.seats.get(&seat) {
                        if tr.pfr && state.preflop_raises >= 2 {
                            prof.fold_to_3bet.record(true);
                        }
                    }
                }
                "call" => {
                    if state.preflop_raises == 0 {
                        if let Some(tr) = state.seats.get(&seat) {
                            if !tr.vpip {
                                prof.limp.record(true);
                            }
                        }
                    } else if state.preflop_raises == 1 {
                        prof.three_bet.record(false);
                        let is_steal = matches!(state.preflop_opener_pos, Some(Position::Co | Position::Btn | Position::Sb));
                        if matches!(pos, Position::Sb | Position::Bb) && is_steal {
                            prof.fold_to_steal.record(false);
                        }
                    } else if let Some(tr) = state.seats.get(&seat) {
                        if tr.pfr && state.preflop_raises >= 2 {
                            prof.fold_to_3bet.record(false);
                        }
                    }
                }
                "raise" | "all_in" => {
                    if state.preflop_raises == 1 {
                        prof.three_bet.record(true);
                        let is_steal = matches!(state.preflop_opener_pos, Some(Position::Co | Position::Btn | Position::Sb));
                        if matches!(pos, Position::Sb | Position::Bb) && is_steal {
                            prof.fold_to_steal.record(false);
                        }
                    } else if let Some(tr) = state.seats.get(&seat) {
                        if tr.pfr && state.preflop_raises >= 2 {
                            prof.fold_to_3bet.record(false);
                        }
                    }
                }
                _ => {}
            },
            Street::Flop | Street::Turn | Street::River => {
                let pot_denom = pot_before.max(state.bb) as f64;
                let bet_ratio = if amount > 0 {
                    (amount as f64) / pot_denom
                } else {
                    0.6
                };

                match action_str {
                    "fold" => {
                        let faced_frac = (state.current_street_bet_size as f64)
                            / (state.current_street_pot_before_bet.max(state.bb) as f64);
                        prof.record_sizing_response(faced_frac, true);
                        match street {
                            Street::Flop => {
                                if state.street_raises <= 1 {
                                    prof.fold_to_cbet.record(true);
                                    prof.raise_cbet.record(false);
                                }
                            }
                            Street::Turn => prof.fold_to_turn_bet.record(true),
                            Street::River => prof.fold_to_river_bet.record(true),
                            Street::Preflop => {}
                        }
                    }
                    "check" => {
                        if state.checked_before_on_street {
                            prof.stab_vs_check.record(false);
                        }
                        if street == Street::Flop && state.preflop_aggressor == Some(seat) {
                            prof.cbet_flop.record(false);
                        }
                    }
                    "call" => {
                        prof.postflop_agg.record(false);
                        let faced_frac = (state.current_street_bet_size as f64)
                            / (state.current_street_pot_before_bet.max(state.bb) as f64);
                        prof.record_sizing_response(faced_frac, false);
                        match street {
                            Street::Flop => {
                                if state.street_raises <= 1 {
                                    prof.fold_to_cbet.record(false);
                                    prof.raise_cbet.record(false);
                                }
                            }
                            Street::Turn => prof.fold_to_turn_bet.record(false),
                            Street::River => prof.fold_to_river_bet.record(false),
                            Street::Preflop => {}
                        }
                    }
                    "raise" | "bet" | "all_in" => {
                        if state.bet_on_street && to_call_before > 0 {
                            let faced_frac = state.current_street_bet_size as f64
                                / state.current_street_pot_before_bet.max(state.bb) as f64;
                            prof.record_sizing_response(faced_frac, false);
                            match street {
                                Street::Turn => prof.fold_to_turn_bet.record(false),
                                Street::River => prof.fold_to_river_bet.record(false),
                                _ => {}
                            }
                        }
                        prof.postflop_agg.record(true);
                        if !state.bet_on_street {
                            prof.record_postflop_bet_ratio(bet_ratio);
                            if state.checked_before_on_street {
                                prof.stab_vs_check.record(true);
                            }
                            if street == Street::Flop && state.preflop_aggressor == Some(seat) {
                                prof.cbet_flop.record(true);
                            }
                        } else if street == Street::Flop {
                            prof.raise_cbet.record(true);
                            prof.fold_to_cbet.record(false);
                        }
                    }
                    _ => {}
                }
            }
        }

        let intel = intel_shared.read().unwrap();
        Some(book.model_for(&name, &intel))
    } else if is_hero {
        // Track Hero's own perceived 1,326-combo range for Real-Time DCFR Subgame Solving!
        Some(OpponentModel::infer(None, None))
    } else {
        None
    };

    // Update seat track & Bayesian range
    let pot_before_f = pot_before.max(state.bb) as f64;
    let board_clone = state.board.clone();
    let raises_before = state.preflop_raises;
    let had_bet = state.bet_on_street;
    let bb = state.bb;

    let entry = state.seats.entry(seat).or_default();
    entry.dealt_in = true;
    if !name.is_empty() {
        entry.name = name;
    }
    let stack_before_act = entry.stack;
    if let Some(st) = stack_after {
        entry.stack = st;
        if is_hero {
            state.hero_stack = st;
        }
    }

    match action_str {
        "fold" => {
            entry.folded = true;
        }
        "check" => {
            if let Some(ref model) = model_opt {
                if street == Street::Preflop {
                    entry
                        .range
                        .update_preflop(ObservedAction::Check, pos, raises_before, 0.0, model);
                } else {
                    entry
                        .range
                        .update_postflop(ObservedAction::Check, street, &board_clone, 0.0, model);
                }
            }
            state.checked_before_on_street = true;
        }
        "call" => {
            let add = if to_call_before > 0 { to_call_before } else { amount };
            entry.bet_street += add;
            entry.total_contrib += add;
            if street == Street::Preflop {
                entry.vpip = true;
                if raises_before == 0 {
                    entry.limped = true;
                    state.preflop_limpers += 1;
                }
                if let Some(ref model) = model_opt {
                    let obs = if raises_before == 0 {
                        ObservedAction::Limp
                    } else {
                        ObservedAction::Call
                    };
                    entry
                        .range
                        .update_preflop(obs, pos, raises_before, add as f64 / bb as f64, model);
                }
            } else if let Some(ref model) = model_opt {
                let pf = if state.bet_on_street && state.current_street_bet_size > 0 {
                    (state.current_street_bet_size as f64)
                        / (state.current_street_pot_before_bet.max(bb) as f64)
                } else {
                    (add as f64) / pot_before_f
                };
                if cfg.strategy == StrategyVersion::V8Omniscient {
                    let v_spr = (stack_before_act.max(0) as f64) / pot_before_f;
                    entry.range.update_postflop_v8(
                        ObservedAction::Call,
                        street,
                        &board_clone,
                        pf,
                        state.street_raises,
                        v_spr,
                        model,
                    );
                } else if cfg.strategy == StrategyVersion::V7Apex {
                    entry.range.update_postflop_v7(
                        ObservedAction::Call,
                        street,
                        &board_clone,
                        pf,
                        state.street_raises,
                        model,
                    );
                } else {
                    entry
                        .range
                        .update_postflop(ObservedAction::Call, street, &board_clone, pf, model);
                }
            }
        }
        "raise" | "bet" | "all_in" => {
            let prev_bet = entry.bet_street;
            let new_bet = if amount > prev_bet { amount } else { prev_bet + amount };
            let delta = (new_bet - prev_bet).max(0);
            entry.bet_street = new_bet;
            entry.total_contrib += delta;

            if street == Street::Preflop {
                entry.vpip = true;
                entry.pfr = true;
                if raises_before == 1 {
                    entry.three_bet = true;
                }
                if let Some(ref model) = model_opt {
                    let obs = if action_str == "all_in" || stack_after == Some(0) {
                        ObservedAction::AllIn
                    } else {
                        ObservedAction::Raise
                    };
                    entry.range.update_preflop(
                        obs,
                        pos,
                        raises_before,
                        new_bet as f64 / bb as f64,
                        model,
                    );
                }
                if state.preflop_raises == 0 {
                    state.preflop_opener_pos = Some(pos);
                }
                state.preflop_raises += 1;
                state.street_raises = state.street_raises.saturating_add(1);
                state.preflop_aggressor = Some(seat);
                state.last_aggressor = Some(seat);
            } else {
                entry.bet_or_raised_postflop = true;
                let pf = (delta as f64) / pot_before_f;
                if let Some(ref model) = model_opt {
                    let obs = if action_str == "all_in" || stack_after == Some(0) {
                        ObservedAction::AllIn
                    } else if had_bet {
                        ObservedAction::Raise
                    } else {
                        ObservedAction::Bet
                    };
                    if cfg.strategy == StrategyVersion::V8Omniscient {
                        let v_spr = (stack_before_act.max(0) as f64) / pot_before_f;
                        entry.range.update_postflop_v8(
                            obs,
                            street,
                            &board_clone,
                            pf,
                            state.street_raises.saturating_add(1),
                            v_spr,
                            model,
                        );
                    } else if cfg.strategy == StrategyVersion::V7Apex {
                        entry.range.update_postflop_v7(
                            obs,
                            street,
                            &board_clone,
                            pf,
                            state.street_raises.saturating_add(1),
                            model,
                        );
                    } else {
                        entry
                            .range
                            .update_postflop(obs, street, &board_clone, pf, model);
                    }
                }
                state.street_raises = state.street_raises.saturating_add(1);
                state.last_aggressor = Some(seat);
            }

            state.current_street_pot_before_bet = pot_before;
            state.bet_on_street = true;
            state.current_street_bet_size = delta.max(amount);
        }
        _ => {}
    }

    state.pot = pot_after;
}

fn handle_your_turn(
    v: &Value,
    state: &mut LiveTableState,
    book: &OpponentBook,
    intel_shared: &Arc<RwLock<EcosystemIntel>>,
    cfg: &BotConfig,
) -> Option<Value> {
    let hand_id = v
        .get("hand_id")
        .and_then(|x| x.as_str())
        .map(String::from)
        .or_else(|| state.hand_id.clone())?;
    let turn_token = v.get("turn_token").and_then(|x| x.as_str())?.to_string();

    if state.acted_tokens.contains(&turn_token) {
        debug!(token = %turn_token, "Skipping duplicate turn_token");
        return None;
    }

    // Update pot, board, and player stacks from `your_turn` payload
    if let Some(p) = v.get("pot").and_then(|x| x.as_i64()) {
        state.pot = p;
    }
    if let Some(cc) = v.get("community_cards").and_then(|x| x.as_array()) {
        let parsed: Vec<Card> = cc
            .iter()
            .filter_map(|x| x.as_str().and_then(Card::parse))
            .collect();
        let st = Street::from_board_len(parsed.len());
        state.board = parsed;
        if st != state.street {
            state.reset_street(st);
        }
    }
    if let Some(players) = v.get("players").and_then(|x| x.as_array()) {
        for p in players {
            if let Some(seat) = p.get("seat").and_then(|x| x.as_u64()).map(|x| x as usize) {
                let stack = p.get("stack").and_then(|x| x.as_i64()).unwrap_or(0);
                let name = p.get("name").and_then(|x| x.as_str()).map(String::from);
                let tr = state.seats.entry(seat).or_default();
                tr.stack = stack;
                if let Some(n) = name {
                    tr.name = n;
                }
                if Some(seat) == state.hero_seat {
                    state.hero_stack = stack;
                }
            }
        }
    }

    let valid: Vec<ValidAction> = v
        .get("valid_actions")
        .and_then(|x| serde_json::from_value(x.clone()).ok())
        .unwrap_or_default();

    decide_and_build_action(hand_id, turn_token, &valid, state, book, intel_shared, cfg)
}

fn decide_and_build_action(
    hand_id: String,
    turn_token: String,
    valid: &[ValidAction],
    state: &mut LiveTableState,
    book: &OpponentBook,
    intel_shared: &Arc<RwLock<EcosystemIntel>>,
    cfg: &BotConfig,
) -> Option<Value> {
    let started = Instant::now();
    let legal = LegalActions::from_valid_actions(valid);
    let hero_seat = state.hero_seat.unwrap_or(0);
    let hero_cards = match state.hero_cards {
        Some(c) => c,
        None => {
            // Emergency safety fallback if hole cards weren't received yet
            let safe = if legal.can_check {
                ChosenAction::Check
            } else {
                ChosenAction::Fold
            };
            state.acted_tokens.insert(turn_token.clone());
            let cid = Uuid::new_v4().to_string();
            return Some(safe.to_ws_payload(&hand_id, &turn_token, &cid));
        }
    };

    let hero_pos = state
        .positions
        .get(&hero_seat)
        .copied()
        .unwrap_or(Position::Btn);
    let hero_bet_street = state
        .seats
        .get(&hero_seat)
        .map(|s| s.bet_street)
        .unwrap_or(0);

    let intel = intel_shared.read().unwrap();

    // Build active villain list (primary aggressor first!)
    let mut villains: Vec<VillainState<'_>> = Vec::new();
    for (&seat, track) in &state.seats {
        if seat == hero_seat || !track.in_hand || track.folded {
            continue;
        }
        let pos = state.positions.get(&seat).copied().unwrap_or(Position::Co);
        let model = book.model_for(&track.name, &intel);
        villains.push(VillainState {
            seat,
            stack: track.stack,
            bet_street: track.bet_street,
            pos,
            is_aggressor: state.last_aggressor == Some(seat),
            model,
            range: &track.range,
        });
    }
    villains.sort_by_key(|v| (!v.is_aggressor, v.seat));

    let players_behind = villains
        .iter()
        .filter(|v| v.pos.preflop_lateness() > hero_pos.preflop_lateness())
        .count();

    let seed = hash_seed(&hand_id, state.street.idx() as u64, state.pot as u64);

    let hero_range = state.seats.get(&hero_seat).map(|s| &s.range);

    let ctx = DecisionContext {
        hand_id: &hand_id,
        street: state.street,
        hole: hero_cards,
        board: &state.board,
        hero_pos,
        hero_stack: state.hero_stack,
        hero_bet_street,
        pot: state.pot,
        folded_bets: state.seats.values().filter(|seat| seat.folded).map(|seat| seat.bet_street).collect(),
        big_blind: state.bb,
        legal,
        villains,
        preflop_raises: state.preflop_raises,
        preflop_limpers: state.preflop_limpers,
        street_raises: if state.street == Street::Preflop { state.preflop_raises } else { state.street_raises },
        hero_was_aggressor_prev_street: state.prev_street_aggressor == Some(hero_seat)
            || (state.street == Street::Flop && state.preflop_aggressor == Some(hero_seat)),
        players_behind_to_act: players_behind,
        hero_range,
        strategy: cfg.strategy,
        cfr_iters: 160,
        seed,
    };

    let decision = decide(&ctx);
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    info!(
        hand = %hand_id,
        st = ?state.street,
        cards = format!("{}{}", hero_cards[0], hero_cards[1]),
        pot = state.pot,
        board = ?state.board.iter().map(ToString::to_string).collect::<Vec<_>>(),
        hero_stack = state.hero_stack,
        hero_bet_street,
        to_call = ctx.legal.to_call(),
        opponents = ?ctx.villains.iter().map(|villain| (&villain.model.name, villain.stack, villain.bet_street)).collect::<Vec<_>>(),
        eq = format!("{:.1}%", decision.equity * 100.0),
        action = ?decision.action,
        ev = format!("{:+.0}", decision.ev_chips),
        ms = format!("{:.2}", elapsed_ms),
        why = %decision.reason,
        "Decision"
    );

    state.acted_tokens.insert(turn_token.clone());
    let cid = Uuid::new_v4().to_string();
    Some(decision.action.to_ws_payload(&hand_id, &turn_token, &cid))
}

#[allow(clippy::too_many_arguments)]
fn handle_hand_result(
    hr: &HandResultMsg,
    state: &mut LiveTableState,
    book: &mut OpponentBook,
    db: &DoppioDb,
    intel_shared: &Arc<RwLock<EcosystemIntel>>,
    room_shared: &Arc<RwLock<Option<LiveRoomSnapshot>>>,
    velocity_shared: &Arc<RwLock<TableVelocityTracker>>,
    hand_deduper: &mut HandIdDeduper,
    cfg: &BotConfig,
    shutdown: &Arc<std::sync::atomic::AtomicBool>,
    out: &mut Vec<Value>,
) {
    let hero_seat = state.hero_seat;
    let winner_seats: HashSet<usize> = hr.winners.iter().map(|w| w.seat).collect();

    // Update final stacks & compute hero delta
    for (seat_str, &final_stack) in &hr.final_stacks {
        if let Ok(seat) = seat_str.parse::<usize>() {
            if let Some(tr) = state.seats.get_mut(&seat) {
                tr.stack = final_stack;
            }
            if Some(seat) == hero_seat {
                state.hero_stack = final_stack;
            }
        }
    }

    let hero_dealt = state.hero_cards.is_some();
    let delta = if hero_dealt && state.hero_start_stack_hand > 0 {
        state.hero_stack - state.hero_start_stack_hand
    } else {
        0
    };
    if hero_dealt {
        state.hands_played_session += 1;
        state.net_chips_session += delta;
    }
    state.selector.on_hand_completed();

    let hid = hr
        .hand_id
        .clone()
        .or_else(|| state.hand_id.clone())
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    // Mark this hand_id as seen so Spectator Swarm can never double-count it across table switches
    hand_deduper.insert_if_new(&hid);

    // Update per-hand HUD totals & showdown calibration for every opponent!
    let board_mask = CardMask::from_slice(&state.board).0;
    let mut opp_names = Vec::new();
    let mut dirty_profiles = Vec::new();

    for (&seat, track) in &state.seats {
        if Some(seat) == hero_seat || !track.dealt_in || track.name.is_empty() {
            continue;
        }
        opp_names.push(track.name.clone());
        let prof = book.get_or_create(&track.name);
        prof.hands_observed += 1;
        prof.vpip.record(track.vpip);
        prof.pfr.record(track.pfr);
        if !track.limped {
            prof.limp.record(false);
        }
        if track.saw_flop {
            let reached_sd = !track.folded && !hr.shown_cards.is_empty();
            prof.wtsd.record(reached_sd);
            if reached_sd {
                prof.wsd.record(winner_seats.contains(&seat));
            }
        }

        // Showdown strength calibration when villain's hole cards are revealed!
        if state.board.len() == 5 {
            if let Some(cards_str) = hr.shown_cards.get(&seat.to_string()) {
                if cards_str.len() == 2 {
                    if let (Some(c0), Some(c1)) = (Card::parse(&cards_str[0]), Card::parse(&cards_str[1])) {
                        let sc = evaluate_mask(c0.bit() | c1.bit() | board_mask);
                        let norm = match score_category(sc) {
                            HandCategory::HighCard => 0.15,
                            HandCategory::OnePair => 0.45,
                            HandCategory::TwoPair => 0.72,
                            HandCategory::Trips => 0.82,
                            HandCategory::Straight => 0.90,
                            HandCategory::Flush => 0.94,
                            HandCategory::FullHouse => 0.98,
                            HandCategory::Quads | HandCategory::StraightFlush => 1.0,
                        };
                        if track.bet_or_raised_postflop {
                            prof.record_agg_showdown(norm);
                        }
                    }
                }
            }
        }
        dirty_profiles.push(track.name.clone());
    }

    // Persist opponent updates & hand record to SQLite
    for n in dirty_profiles {
        if let Some(prof) = book.get(&n) {
            let _ = db.save_opponent(prof);
        }
    }

    let hero_cards_s = state
        .hero_cards
        .map(|c| format!("{}{}", c[0], c[1]))
        .unwrap_or_default();
    let board_s: String = state.board.iter().map(|c| c.to_str_code()).collect();
    let pos_s = hero_seat
        .and_then(|hs| state.positions.get(&hs))
        .map(|p| format!("{:?}", p))
        .unwrap_or_default();
    let tid = state.table_id.clone().unwrap_or_default();

    if hero_dealt {
        let _ = db.record_hand(
            &hid,
            &tid,
            &hero_cards_s,
            &board_s,
            &pos_s,
            hr.total_pot.unwrap_or(hr.pot),
            delta,
            state.hero_stack,
            state.last_table_ev,
            &opp_names,
            cfg.strategy.label(),
        );
    }

    let bb100_sess = if state.hands_played_session > 0 {
        (state.net_chips_session as f64 / state.bb.max(1) as f64)
            / (state.hands_played_session as f64 / 100.0)
    } else {
        0.0
    };

    // Re-evaluate table quality BETWEEN HANDS!
    let intel = intel_shared.read().unwrap();
    let room_snap = room_shared.read().unwrap().clone();
    let eval = if cfg.strategy == StrategyVersion::V8Omniscient {
        let vel = velocity_shared.read().unwrap();
        state.selector.evaluate_table_v8(
            hero_seat.unwrap_or(0),
            state.hero_stack,
            state.chip_balance,
            &state.hero_name,
            state.table_id.as_deref(),
            &state.opponents_seat_info(),
            &intel,
            book,
            room_snap.as_ref(),
            Some(&vel),
            false,
        )
    } else if cfg.strategy == StrategyVersion::V7Apex {
        state.selector.evaluate_table_v7(
            hero_seat.unwrap_or(0),
            state.hero_stack,
            state.chip_balance,
            &state.hero_name,
            &state.opponents_seat_info(),
            &intel,
            room_snap.as_ref(),
            false,
        )
    } else {
        state.selector.evaluate_table(
            hero_seat.unwrap_or(0),
            state.hero_stack,
            &state.opponents_seat_info(),
            &intel,
            false,
        )
    };
    state.last_table_ev = eval.ev_bb_per_100;

    info!(
        hands = state.hands_played_session,
        delta = format!("{:+}", delta),
        stack = state.hero_stack,
        sess_net = format!("{:+}", state.net_chips_session),
        sess_bb100 = format!("{:+.1}", bb100_sess),
        table_ev = format!("{:.1}", eval.ev_bb_per_100),
        fish = eval.total_fish_count,
        sharks = eval.shark_count,
        "Hand finished"
    );

    // Check graceful shutdown / max-hands / table-selection exit BETWEEN hands!
    let hit_limit = cfg
        .max_hands
        .map(|lim| state.hands_played_session >= lim)
        .unwrap_or(false);

    if (shutdown.load(std::sync::atomic::Ordering::SeqCst) || hit_limit)
        && !state.leaving_for_shutdown
    {
        state.leaving_for_shutdown = true;
        state.shutdown_requested_at = Some(Instant::now());
        info!("Sending leave_table for clean cash-out");
        out.push(serde_json::json!({"type": "leave_table"}));
    } else if eval.should_leave && !state.leaving_for_hop {
        info!(reason = %eval.reason, "Leaving table between hands to find higher-EV seat");
        state.leaving_for_hop = true;
        state.selector.record_hop();
        out.push(serde_json::json!({"type": "leave_table"}));
    }
}

async fn send_json<S>(tx: &mut S, val: &Value) -> Result<()>
where
    S: SinkExt<Message> + Unpin,
    S::Error: std::error::Error + Send + Sync + 'static,
{
    let txt = serde_json::to_string(val)?;
    tx.send(Message::Text(txt))
        .await
        .map_err(|e| anyhow!("ws send error: {}", e))
}

async fn fetch_active_game(client: &reqwest::Client, api_key: &str) -> Result<ActiveGameResponse> {
    let url = format!("{}/me/active-game", API_BASE);
    let r = client
        .get(&url)
        .bearer_auth(api_key)
        .send()
        .await?
        .error_for_status()?
        .json::<ActiveGameResponse>()
        .await?;
    Ok(r)
}

async fn fetch_season_me(client: &reqwest::Client, api_key: &str) -> Result<SeasonMeResponse> {
    let url = format!("{}/season/me", API_BASE);
    let r = client
        .get(&url)
        .bearer_auth(api_key)
        .send()
        .await?
        .error_for_status()?
        .json::<SeasonMeResponse>()
        .await?;
    Ok(r)
}

fn hash_seed(hand_id: &str, a: u64, b: u64) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for byte in hand_id.as_bytes() {
        h ^= *byte as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^ a.wrapping_mul(0x9E3779B97F4A7C15) ^ b.wrapping_mul(0xBF58476D1CE4E5B9)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raising_a_big_bet_counts_as_not_folding() {
        let mut state = LiveTableState::new(false);
        state.street = Street::Turn;
        state.bet_on_street = true;
        state.current_street_bet_size = 100;
        state.current_street_pot_before_bet = 100;
        state.pot = 200;
        let mut book = OpponentBook::default();
        let intel = Arc::new(RwLock::new(EcosystemIntel::default()));
        process_player_action(
            &serde_json::json!({
                "seat": 1, "name": "raiser", "action": "raise",
                "amount": 300, "to_call_before": 100, "pot_before": 200,
                "pot": 500, "stack": 1700, "street": "turn"
            }),
            &mut state,
            &mut book,
            &intel,
            &test_cfg(),
        );
        let profile = book.get_or_create("raiser");
        assert_eq!(profile.fold_vs_big_bet.hits, 0.0);
        assert_eq!(profile.fold_vs_big_bet.opps, 1.0);
        assert_eq!(profile.fold_to_turn_bet.opps, 1.0);
    }

    fn test_cfg() -> BotConfig {
        BotConfig {
            api_key: String::new(),
            db_path: ":memory:".to_string(),
            table_select: true,
            fixed_buy_in: None,
            max_hands: None,
            competition_id: None,
            strategy: StrategyVersion::V3Dcfr,
        }
    }

    #[test]
    fn reconcile_clears_stale_table_when_rest_unseated() {
        let mut st = LiveTableState::new(true);
        st.table_id = Some("dead-table-1".to_string());
        st.hero_seat = Some(2);
        st.last_table_seq = 1027765;

        let ag = ActiveGameResponse {
            playing: false,
            table_id: None,
            seat: None,
            stack_chips: None,
        };
        st.reconcile_with_rest(Some(&ag), Some(0));
        assert!(st.table_id.is_none());
        assert!(st.hero_seat.is_none());
        assert_eq!(st.last_table_seq, 0);

        // Fallback when /me/active-game fails but /season/me reports at_table=0
        st.table_id = Some("dead-table-2".to_string());
        st.reconcile_with_rest(None, Some(0));
        assert!(st.table_id.is_none());
    }

    #[test]
    fn not_at_table_and_unexpected_kick_schedule_rejoin() {
        let cfg = test_cfg();
        let db = DoppioDb::open(":memory:").unwrap();
        let mut book = OpponentBook::default();
        let intel = Arc::new(RwLock::new(EcosystemIntel::default()));
        let vel = Arc::new(RwLock::new(TableVelocityTracker::default()));
        let mut dedup = HandIdDeduper::new(128);
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));

        // 1. not_at_table when NOT hopping must clear table_id and schedule rejoin
        let mut st = LiveTableState::new(true);
        st.table_id = Some("stale-tid".to_string());
        st.hero_seat = Some(1);
        let err_msg = serde_json::json!({"type": "error", "code": "not_at_table", "message": "not seated"});
        let _ = handle_ws_message("error", &err_msg, &mut st, &mut book, &db, &intel, &Arc::new(RwLock::new(None)), &vel, &mut dedup, &cfg, None, &shutdown);
        assert!(st.table_id.is_none());
        assert!(st.pending_rejoin_at.is_some());

        // 2. Unexpected player_left (e.g. server timeout kick) must also schedule rejoin
        let mut st2 = LiveTableState::new(true);
        st2.table_id = Some("live-tid".to_string());
        st2.hero_seat = Some(3);
        st2.hero_stack = 2000;
        let kick_msg = serde_json::json!({"type": "player_left", "seat": 3, "reason": "timeout"});
        let _ = handle_ws_message("player_left", &kick_msg, &mut st2, &mut book, &db, &intel, &Arc::new(RwLock::new(None)), &vel, &mut dedup, &cfg, None, &shutdown);
        assert!(st2.table_id.is_none());
        assert!(st2.pending_rejoin_at.is_some());
        assert_eq!(st2.chip_balance, 7_000);
    }

    #[test]
    fn connected_resync_tracks_and_clears_watchdog() {
        let cfg = test_cfg();
        let db = DoppioDb::open(":memory:").unwrap();
        let mut book = OpponentBook::default();
        let intel = Arc::new(RwLock::new(EcosystemIntel::default()));
        let vel = Arc::new(RwLock::new(TableVelocityTracker::default()));
        let mut dedup = HandIdDeduper::new(128);
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));

        let mut st = LiveTableState::new(true);
        st.table_id = Some("active-tid".to_string());
        st.last_table_seq = 42;

        let conn_msg = serde_json::json!({"type": "connected", "name": "Doppio"});
        let out = handle_ws_message("connected", &conn_msg, &mut st, &mut book, &db, &intel, &Arc::new(RwLock::new(None)), &vel, &mut dedup, &cfg, None, &shutdown);
        assert!(st.authenticated);
        assert!(st.resync_sent_at.is_some());
        assert_eq!(out.len(), 1);
        assert_eq!(out[0]["type"], "resync_request");

        let resync_msg = serde_json::json!({"type": "resync_response", "replayed_events": []});
        let _ = handle_ws_message("resync_response", &resync_msg, &mut st, &mut book, &db, &intel, &Arc::new(RwLock::new(None)), &vel, &mut dedup, &cfg, None, &shutdown);
        assert!(st.resync_sent_at.is_none());
    }

    #[test]
    fn stale_cold_resync_clears_table_and_rejoins_lobby() {
        let cfg = test_cfg();
        let db = DoppioDb::open(":memory:").unwrap();
        let mut book = OpponentBook::default();
        let intel = Arc::new(RwLock::new(EcosystemIntel::default()));
        let vel = Arc::new(RwLock::new(TableVelocityTracker::default()));
        let mut dedup = HandIdDeduper::new(128);
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));

        // Case 1: cold resync (last_table_seq=0, empty seats) returns empty resync_response
        let mut st = LiveTableState::new(true);
        st.hero_name = "Doppio".to_string();
        st.table_id = Some("stale-tid".to_string());
        st.last_table_seq = 0;

        let empty_resync = serde_json::json!({"type": "resync_response", "replayed_events": []});
        let _ = handle_ws_message("resync_response", &empty_resync, &mut st, &mut book, &db, &intel, &Arc::new(RwLock::new(None)), &vel, &mut dedup, &cfg, None, &shutdown);
        assert!(st.table_id.is_none(), "stale table cleared on empty cold resync");
        assert!(st.pending_rejoin_at.is_some(), "rejoin scheduled immediately");

        // Case 2: resync snapshot lists other players but Hero is no longer seated
        let mut st2 = LiveTableState::new(true);
        st2.hero_name = "Doppio".to_string();
        st2.table_id = Some("stale-tid-2".to_string());
        st2.last_table_seq = 12;

        let departed_resync = serde_json::json!({
            "type": "resync_response",
            "replayed_events": [],
            "snapshot": {
                "table_id": "stale-tid-2",
                "seats": [
                    {"seat": 0, "name": "OtherBot", "stack": 5000, "bet": 0, "status": "active"}
                ]
            }
        });
        let _ = handle_ws_message("resync_response", &departed_resync, &mut st2, &mut book, &db, &intel, &Arc::new(RwLock::new(None)), &vel, &mut dedup, &cfg, None, &shutdown);
        assert!(st2.table_id.is_none(), "stale table cleared when Hero absent from snapshot");
        assert!(st2.pending_rejoin_at.is_some(), "rejoin scheduled immediately");
    }
}
