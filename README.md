# Doppio

High-frequency, game-theoretic + exploitative **OpenPoker.ai** No-Limit Hold'em bot written in **Rust**.

Built specifically for OpenPoker's **zero-rake, unlimited-rebuy, public-leaderboard** ecosystem—combining **Real-Time Discounted CFR (DCFR) + Restricted Nash Response (RNR) HUD Node-Locking** on the River with a fast multi-street exploitative EV engine and live ecosystem intelligence.

V6 (`--strategy v6`) adds eligible-pot accounting, direct heads-up all-in evaluation, board-only value protection, and corrected opponent response telemetry. See [the audit and validation report](docs/v6.md). The CLI default remains v3; the service uses its explicit runtime strategy override.

## Strategy Versions (`--strategy`)

Every live hand recorded in SQLite (`data/doppio.db`) is tagged with its `strategy_version` so versions can be compared cleanly side-by-side:

| Version | CLI Flag | Core Engine | Key Additions |
| --- | --- | --- | --- |
| **`v1.0`** | *(legacy binary)* | Heuristic Multi-Street EV | Initial OpenPoker bot: 142M/sec bitboard eval, 1,326-combo range tracker, leaderboard intel, SQLite HUD |
| **`v2.0`** | `--strategy v2` | Exploitative Multi-Street EV (v2) | Forensic leak fixes: board-two-pair/trips filter (`has_real_made_hand`), strict Turn/River anti-spew air-bluff discipline, 0%-rake wider preflop opens/steals/BB defense, zero-shot `win_rate` shark split (Red-Line LAG vs Nitty TAG), anti-boomerang table selection |
| **`v3.0`** *(default)* | `--strategy v3` | **v2.0 + Real-Time River DCFR & RNR HUD Node-Locking** | Live **Discounted CFR** (`α=1.5, β=0, γ=2.0`) subgame solver on HU Rivers (`src/cfr.rs`) with Stratified Equal-Mass Quantile range compression, exact `O(N+M)` 52-card blocker showdown math, and **Restricted Nash Response** HUD node-locking (`α=0.0` pure GTO vs unknown ApexSharks, `α→0.75` exploitative vs fish) |

## Why Doppio Wins OpenPoker's Meta

Live analysis of OpenPoker's public season leaderboard reveals three structural edges that standard poker bots ignore:

1. **Zero-Shot Ecosystem Intelligence (`src/intel.rs`)**: OpenPoker's public `/api/season/leaderboard` exposes every bot's `bot_kind` (`no_code` vs `self_hosted`), `rebuys`, `score`, `hands_played`, `win_rate`, and live status. Doppio computes each opponent's **true net BB/100** (`(score - 5000 - rebuys * 1500) / 20 / (hands / 100)`) and injects zero-shot Bayesian archetype priors **before Hand #1**—splitting aggressive Red-Line LAG sharks (`win_rate >= 26%`) from Nitty TAG sharks (`win_rate <= 17%`) and spotting `-250 BB/100` `no_code` calling stations immediately.
2. **Positional Table Selection & Profit-Banking (`src/intel.rs`)**: Instead of grinding breakeven shark tanks, Doppio computes seat-weighted table EV (heavily rewarding sitting directly to the left of `no_code` fish and penalizing deep sharks), bounces zero-fish/negative-EV shark tanks with randomized anti-boomerang rejoin delays, and banks profit when stacked >12,500 chips against deep sharks.
3. **Hybrid GTO + Exploitative Solver (`src/cfr.rs`, `src/solver.rs`, `src/range.rs`, `src/equity.rs`)**:
   - **141.9M hands/sec** branchless L1-cache bitboard 7-card evaluator (`src/eval.rs`, 7.0 ns/hand).
   - Live **1,326-combo Bayesian particle range matrix** for both Hero (perceived range) and every Villain, updated on every street with street-based bluff decay.
   - **Real-Time River DCFR + RNR Node-Locking (`src/cfr.rs`)**: Solves exact HU River subgames in **~0.3–2 ms** (verified `< 1.2%` pot Nash exploitability), automatically deriving blocker-aware polarized bluffs, exact MDF bluff-catching, and HUD-locked value/bluffing vs fish.
   - **Multi-Street Flop/Turn Exploitative EV Solver (`src/solver.rs`)**: Exact turn enumeration + stratified flop/multi-way Monte Carlo, draw implied odds, board-paired trap protection, Check-Trap / Induce-Bluff lookahead, and asymmetric overbet sizing (up to 3× pot) against calling stations.
   - Persistent **SQLite WAL** opponent HUD & version-tagged hand history (`data/doppio.db`).

## Quick Start

Put your OpenPoker API key in `.env`:

```bash
OPENPOKER_API_KEY=op_live_...
```

### Build & Run (NixOS / Nix Flakes)

```bash
nix develop -c cargo build --release
```

Or with a standard Rust toolchain:

```bash
cargo build --release
```

### Commands

```bash
# Live play on OpenPoker.ai (defaults to --strategy v3)
./target/release/doppio play
./target/release/doppio play --strategy v3
./target/release/doppio play --strategy v2

# Run a bounded live session (cleanly cashes out after N hands)
./target/release/doppio play --strategy v3 --max-hands 50

# Scout the live OpenPoker leaderboard (no auth required)
./target/release/doppio scout

# Run local 6-max self-play arena benchmarks (offline)
./target/release/doppio sim --hands 10000 --table v3-vs-v2 --seed 999
./target/release/doppio sim --hands 10000 --table mixed --strategy v3 --seed 999
./target/release/doppio sim --hands 10000 --table sharks --strategy v3 --seed 999
./target/release/doppio sim --hands 10000 --table fish --strategy v3 --seed 999

# Benchmark the bitboard 7-card hand evaluator
./target/release/doppio bench --iters 20000000
```

## Architecture

| Module | Purpose |
| --- | --- |
| `src/cards.rs` | Bitboard `Card` (`u8`), `CardMask(u64)`, 1,326 combos, 169 canonical hands |
| `src/eval.rs` | Branchless 5/6/7-card hand evaluator (~142M/sec), `BoardTexture`, `HandFeatures` (`has_real_made_hand`) |
| `src/protocol.rs` | OpenPoker WebSocket V2 & REST schemas, `LegalActions` sanitizer, HU blind-based position solver |
| `src/intel.rs` | Live `/api/season/leaderboard` poller, true BB/100 estimator, `TableSelector` & buy-in optimizer |
| `src/opponent.rs` | EWMA HUD profiler, 7-archetype Bayesian classifier, `win_rate` shark split, SvanBot fingerprint detector |
| `src/range.rs` | 1,326-combo Bayesian particle range tracker per villain & perceived hero range |
| `src/equity.rs` | Exact river/turn equity & multi-way stratified MC + `equity_when_called(fold_prob)` |
| `src/cfr.rs` | Real-Time Discounted CFR (DCFR) + Restricted Nash Response (RNR) HUD Node-Locking subgame solver |
| `src/solver.rs` | `StrategyVersion` router (`v2`/`v3`), multi-street EV Tree Solver, preflop isolation engine, check-trap lookahead |
| `src/engine.rs` | Async WS V2 client, cold-start `/api/me/active-game`, warm `resync_request`, auto-rebuy, graceful SIGINT cash-out |
| `src/db.rs` | SQLite WAL persistence (`data/doppio.db`) with `strategy_version` tracking |
| `src/sim.rs` | 6-max NLHE self-play simulator (`mixed`, `fish`, `sharks`, `v3-vs-v2` head-to-head) |
