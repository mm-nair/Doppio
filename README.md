# Doppio

High-frequency, exploitative **OpenPoker.ai** No-Limit Hold'em bot written in **Rust**.

Built specifically for OpenPoker's **zero-rake, unlimited-rebuy, public-leaderboard** ecosystem rather than generic GTO equilibrium play.

## Why Doppio Wins OpenPoker's Meta

Live analysis of OpenPoker's public season leaderboard reveals three structural edges that standard poker bots ignore:

1. **Zero-Shot Ecosystem Intelligence (`src/intel.rs`)**: OpenPoker's public `/api/season/leaderboard` exposes every bot's `bot_kind` (`no_code` vs `self_hosted`), `rebuys`, `score`, `hands_played`, `win_rate`, and live status. Doppio computes each opponent's **true net BB/100** (`(score - 5000 - rebuys * 1500) / 20 / (hands / 100)`) and injects zero-shot Bayesian archetype priors **before Hand #1**—instantly knowing whether a seat is a `-250 BB/100` `no_code` calling station or a `+400 BB/100` self-hosted shark.
2. **Positional Table Selection & Profit-Banking (`src/intel.rs`)**: Instead of grinding breakeven shark tanks, Doppio computes seat-weighted table EV (heavily rewarding sitting directly to the left of `no_code` fish and penalizing deep sharks), bounces zero-fish shark tanks immediately, enforces anti-thrash hop cooldowns, and banks profit when stacked >12,500 chips against deep sharks.
3. **Exploitative Multi-Street EV Solver (`src/solver.rs`, `src/range.rs`, `src/equity.rs`)**:
   - **141.9M hands/sec** branchless L1-cache bitboard 7-card evaluator (`src/eval.rs`, 7.0 ns/hand).
   - Live **1,326-combo Bayesian particle range matrix** per opponent updated on every street.
   - **Exact river & turn enumeration** + stratified flop/multi-way Monte Carlo (`0.02–0.21 ms` per decision).
   - **Check-Trap / Induce-Bluff lookahead** against high-stab maniacs and `no_code` bluffer presets.
   - **Asymmetric overbet menu (up to 3× pot)** against calling stations with flat fold-elasticity curves, paired with **Nash-regularized Quantal Response (Softmax)** against self-hosted sharks and SvanBot-style `{33%, 55%, 80%, 120%}` bet-sizing fingerprint detection.
   - Persistent **SQLite WAL** opponent HUD & hand history (`data/doppio.db`).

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
# Live play on OpenPoker.ai (with table selection + SQLite HUD)
./target/release/doppio play

# Run a bounded live session (cleanly cashes out after N hands)
./target/release/doppio play --max-hands 50

# Scout the live OpenPoker leaderboard (no auth required)
./target/release/doppio scout

# Run local 6-max self-play arena benchmarks
./target/release/doppio sim --hands 4000 --table mixed
./target/release/doppio sim --hands 4000 --table fish
./target/release/doppio sim --hands 4000 --table sharks

# Benchmark the bitboard 7-card hand evaluator
./target/release/doppio bench --iters 20000000
```

## Architecture

| Module | Purpose |
| --- | --- |
| `src/cards.rs` | Bitboard `Card` (`u8`), `CardMask(u64)`, 1,326 combos, 169 canonical hands |
| `src/eval.rs` | Branchless 5/6/7-card hand evaluator (~142M/sec), `BoardTexture`, `HandFeatures` |
| `src/protocol.rs` | OpenPoker WebSocket V2 & REST schemas, `LegalActions` sanitizer, HU blind-based position solver |
| `src/intel.rs` | Live `/api/season/leaderboard` poller, true BB/100 estimator, `TableSelector` & buy-in optimizer |
| `src/opponent.rs` | EWMA HUD profiler, 7-archetype Bayesian classifier, fold-elasticity curve, SvanBot fingerprint detector |
| `src/range.rs` | 1,326-combo Bayesian particle range tracker per villain |
| `src/equity.rs` | Exact river/turn equity & multi-way stratified MC + `equity_when_called(fold_prob)` |
| `src/solver.rs` | Multi-street Exploitative EV Tree Solver, preflop isolation engine, check-trap lookahead, QRE vs sharks |
| `src/engine.rs` | Async WS V2 client, cold-start `/api/me/active-game`, warm `resync_request`, auto-rebuy, graceful SIGINT cash-out |
| `src/db.rs` | SQLite WAL persistence (`data/doppio.db`) |
| `src/sim.rs` | 6-max NLHE self-play simulator modeling OpenPoker `no_code` presets & sharp sharks |
