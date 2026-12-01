use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand, ValueEnum};
use doppio::cards::Card;
use doppio::engine::{run_live_bot, BotConfig};
use doppio::eval::{evaluate_mask, init_tables};
use doppio::intel::{EcosystemIntel, MacroClass};
use doppio::sim::{run_simulation, SimTablePreset};
use doppio::solver::StrategyVersion;
use doppio::train::{run_v4_training, TrainStage, V4TrainOptions};
use doppio::v4_params::load_global_v4_models_from;
use rand::Rng;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::time::Instant;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(name = "doppio", about = "Doppio — Ultra-fast Bayesian-Range, Neural-DCFR & Meta-Intelligence OpenPoker Bot")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Connect to OpenPoker.ai and play autonomously
    Play {
        /// Path to SQLite persistence database
        #[arg(long, default_value = "data/doppio.db")]
        db: String,
        /// Disable automatic table selection / bumhunting
        #[arg(long, default_value_t = false)]
        no_table_select: bool,
        /// Optional fixed buy-in (1000..=5000). Omit for dynamic optimal buy-in.
        #[arg(long)]
        buy_in: Option<i64>,
        /// Optional maximum hands to play before cleanly cashing out (useful for test runs)
        #[arg(long)]
        max_hands: Option<u64>,
        /// Optional private competition UUID
        #[arg(long)]
        competition_id: Option<String>,
        /// Strategy version: v4 (Trained Neural-DCFR + 6-max Blueprint), v3 (River DCFR+RNR), v2, v1
        #[arg(long, value_enum, default_value_t = StrategyArg::V3)]
        strategy: StrategyArg,
        /// Optional directory containing trained V4 model artifacts (defaults to models/v4)
        #[arg(long)]
        model_dir: Option<String>,
    },
    /// Run high-speed 6-max self-play simulation against OpenPoker archetypes
    Sim {
        /// Number of hands to simulate
        #[arg(long, default_value_t = 3000)]
        hands: usize,
        /// Table preset: mixed, fish, sharks, v4-vs-v3, v4-vs-v2, v4-vs-v1, v3-vs-v2, v3-vs-v1, v2-vs-v1, v1v2v3
        #[arg(long, value_enum, default_value_t = TableArg::Mixed)]
        table: TableArg,
        /// Strategy version for hero seat
        #[arg(long, value_enum, default_value_t = StrategyArg::V3)]
        strategy: StrategyArg,
        /// Random seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Optional directory containing trained V4 model artifacts (defaults to models/v4)
        #[arg(long)]
        model_dir: Option<String>,
    },
    /// Train Doppio V4 models (6-max Preflop MCCFR Blueprint + DeepStack River/Turn ValueNets + CEM Meta-Policy)
    Train {
        /// Training stage to run: all, preflop, river-net, turn-net, meta
        #[arg(long, value_enum, default_value_t = TrainStageArg::All)]
        stage: TrainStageArg,
        /// Output directory for trained V4 artifacts
        #[arg(long, default_value = "models/v4")]
        out: String,
        /// Parallel worker threads (default 16, leaving headroom for live doppio.service)
        #[arg(long, default_value_t = 16)]
        threads: usize,
        /// Total 6-max Preflop MCCFR iterations (Stage 1)
        #[arg(long, default_value_t = 24_000_000)]
        preflop_iters: usize,
        /// Turn states for exact River DCFR dataset generation (Stage 2)
        #[arg(long, default_value_t = 3_200)]
        river_states: usize,
        /// Flop states for bootstrapped Turn DCFR dataset generation (Stage 3)
        #[arg(long, default_value_t = 1_800)]
        turn_states: usize,
        /// Evolutionary CEM generations for multi-environment meta-optimization (Stage 4)
        #[arg(long, default_value_t = 8)]
        meta_gens: usize,
        /// Population size per CEM generation (Stage 4)
        #[arg(long, default_value_t = 16)]
        meta_pop: usize,
        /// Hands per environment per candidate evaluation (Stage 4)
        #[arg(long, default_value_t = 1_500)]
        meta_hands: usize,
        /// Random seed
        #[arg(long, default_value_t = 202604)]
        seed: u64,
    },
    /// Fetch live OpenPoker leaderboard intelligence & fish/shark breakdown
    Scout {
        /// Number of top fish and top sharks to display
        #[arg(long, default_value_t = 15)]
        top: usize,
    },
    /// Benchmark 7-card evaluator throughput (M hands/sec)
    Bench {
        /// Number of random 7-card hands to evaluate
        #[arg(long, default_value_t = 5_000_000)]
        iters: usize,
    },
}

#[derive(Copy, Clone, ValueEnum)]
enum TableArg {
    Mixed,
    Fish,
    Sharks,
    V3VsV2,
    V3VsV1,
    V2VsV1,
    V1V2V3,
    V4VsV3,
    V4VsV2,
    V4VsV1,
    V5VsV4,
    RealOpenpoker,
    RealAtm,
    RealSharks,
    DeepOpenpoker,
    V6VsV5,
    V7VsV6,
    V8VsV7,
    Season18Meta,
}

#[derive(Copy, Clone, ValueEnum)]
enum StrategyArg {
    V1,
    V2,
    V3,
    V4,
    V5,
    V6,
    V7,
    V8,
}

#[derive(Copy, Clone, ValueEnum)]
enum TrainStageArg {
    All,
    Preflop,
    RiverNet,
    TurnNet,
    Meta,
}

impl From<StrategyArg> for StrategyVersion {
    fn from(s: StrategyArg) -> Self {
        match s {
            StrategyArg::V1 => StrategyVersion::V1Original,
            StrategyArg::V2 => StrategyVersion::V2Heuristic,
            StrategyArg::V3 => StrategyVersion::V3Dcfr,
            StrategyArg::V4 => StrategyVersion::V4Trained,
            StrategyArg::V5 => StrategyVersion::V5JekyllHyde,
            StrategyArg::V6 => StrategyVersion::V6EligiblePot,
            StrategyArg::V7 => StrategyVersion::V7Apex,
            StrategyArg::V8 => StrategyVersion::V8Omniscient,
        }
    }
}

impl From<TrainStageArg> for TrainStage {
    fn from(s: TrainStageArg) -> Self {
        match s {
            TrainStageArg::All => TrainStage::All,
            TrainStageArg::Preflop => TrainStage::Preflop,
            TrainStageArg::RiverNet => TrainStage::RiverNet,
            TrainStageArg::TurnNet => TrainStage::TurnNet,
            TrainStageArg::Meta => TrainStage::Meta,
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Play {
            db,
            no_table_select,
            buy_in,
            max_hands,
            competition_id,
            strategy,
            model_dir,
        } => {
            if let Some(dir) = model_dir {
                let _ = load_global_v4_models_from(dir);
            }
            let api_key = std::env::var("OPENPOKER_API_KEY")
                .or_else(|_| std::env::var("OPEN_POKER_API_KEY"))
                .map_err(|_| anyhow!("Missing OPENPOKER_API_KEY (or OPEN_POKER_API_KEY) in environment/.env"))?;
            let cfg = BotConfig {
                api_key,
                db_path: db,
                table_select: !no_table_select,
                fixed_buy_in: buy_in,
                max_hands,
                competition_id,
                strategy: strategy.into(),
            };
            run_live_bot(cfg).await?;
        }

        Commands::Sim {
            hands,
            table,
            strategy,
            seed,
            model_dir,
        } => {
            if let Some(dir) = model_dir {
                let _ = load_global_v4_models_from(dir);
            }
            let preset = match table {
                TableArg::Mixed => SimTablePreset::MixedOpenPoker,
                TableArg::Fish => SimTablePreset::FishFeast,
                TableArg::Sharks => SimTablePreset::SharkTank,
                TableArg::V3VsV2 => SimTablePreset::V3VsV2,
                TableArg::V3VsV1 => SimTablePreset::V3VsV1,
                TableArg::V2VsV1 => SimTablePreset::V2VsV1,
                TableArg::V1V2V3 => SimTablePreset::V1V2V3,
                TableArg::V4VsV3 => SimTablePreset::V4VsV3,
                TableArg::V4VsV2 => SimTablePreset::V4VsV2,
                TableArg::V4VsV1 => SimTablePreset::V4VsV1,
                TableArg::V5VsV4 => SimTablePreset::V5VsV4,
                TableArg::RealOpenpoker => SimTablePreset::RealOpenPoker,
                TableArg::RealAtm => SimTablePreset::RealAtmFeast,
                TableArg::RealSharks => SimTablePreset::RealCliffSharks,
                TableArg::DeepOpenpoker => SimTablePreset::DeepOpenPoker,
                TableArg::V6VsV5 => SimTablePreset::V6VsV5,
                TableArg::V7VsV6 => SimTablePreset::V7VsV6,
                TableArg::V8VsV7 => SimTablePreset::V8VsV7,
                TableArg::Season18Meta => SimTablePreset::Season18Meta,
            };
            let strat: StrategyVersion = strategy.into();
            let rep = run_simulation(hands, preset, strat, seed);
            if let Ok(path) = std::env::var("DOPPIO_SIM_REPORT") {
                let report = serde_json::json!({
                    "strategy": strat.label(), "table": format!("{:?}", preset),
                    "seed": seed, "hands": rep.hands, "bb_per_100": rep.bb_per_100,
                    "stderr_bb100": rep.stderr_bb100, "hero_deltas_bb": rep.hero_deltas,
                    "avg_decision_ms": rep.avg_decision_ms, "per_player_net": rep.per_player_net,
                });
                std::fs::write(path, serde_json::to_vec(&report)?)?;
            }
            println!("\n=== DOPPIO {} 6-MAX ARENA REPORT ({:?}) ===", strat.label(), preset);
            println!(
                "Hands: {} | Elapsed: {:.2}s ({:.0} hands/sec) | Avg Decision: {:.3} ms",
                rep.hands,
                rep.elapsed_secs,
                rep.hands as f64 / rep.elapsed_secs.max(0.001),
                rep.avg_decision_ms
            );
            println!(
                "Doppio Net: {:+} chips | {:+.1} ± {:.1} BB/100 (95% CI: [{:+.1}, {:+.1}]) | Hand Win Rate: {:.1}%",
                rep.total_net_chips,
                rep.bb_per_100,
                rep.stderr_bb100 * 1.96,
                rep.bb_per_100 - rep.stderr_bb100 * 1.96,
                rep.bb_per_100 + rep.stderr_bb100 * 1.96,
                rep.win_rate * 100.0
            );
            println!("\nSeat Breakdown:");
            for (name, net, bb100) in &rep.per_player_net {
                println!("  {:<14} {:>+10} chips  ({:>+7.1} BB/100)", name, net, bb100);
            }
            // Print team summary for 3v3 head-to-head presets
            if matches!(
                preset,
                SimTablePreset::V8VsV7
                    | SimTablePreset::V7VsV6
                    | SimTablePreset::V6VsV5
                    | SimTablePreset::V5VsV4
                    | SimTablePreset::V4VsV3
                    | SimTablePreset::V4VsV2
                    | SimTablePreset::V4VsV1
                    | SimTablePreset::V3VsV2
                    | SimTablePreset::V3VsV1
                    | SimTablePreset::V2VsV1
            ) {
                let team_a_chips: i64 =
                    rep.per_player_net[0].1 + rep.per_player_net[2].1 + rep.per_player_net[4].1;
                let team_a_bb =
                    (rep.per_player_net[0].2 + rep.per_player_net[2].2 + rep.per_player_net[4].2)
                        / 3.0;
                println!(
                    "\nTeam A (seats 0,2,4) Combined: {:+} chips ({:+.1} BB/100 avg per seat)",
                    team_a_chips, team_a_bb
                );
            }
        }

        Commands::Train {
            stage,
            out,
            threads,
            preflop_iters,
            river_states,
            turn_states,
            meta_gens,
            meta_pop,
            meta_hands,
            seed,
        } => {
            let opts = V4TrainOptions {
                stage: stage.into(),
                out_dir: out,
                threads,
                preflop_iters,
                river_turn_states: river_states,
                turn_flop_states: turn_states,
                meta_gens,
                meta_pop,
                meta_hands,
                seed,
            };
            run_v4_training(&opts)?;
        }

        Commands::Scout { top } => {
            let client = reqwest::Client::new();
            let intel = EcosystemIntel::fetch_live(&client).await?;
            println!("\n=== OPENPOKER LIVE ECOSYSTEM INTELLIGENCE ===");
            println!(
                "Indexed bots: {} | Active now: {} (no_code fish: {}, self_hosted: {}, fish ratio: {:.1}%)",
                intel.by_name.len(),
                intel.active_total_count,
                intel.active_no_code_count,
                intel.active_self_hosted_count,
                intel.pool_fish_ratio() * 100.0
            );

            let mut active_fish: Vec<_> = intel
                .by_name
                .values()
                .filter(|b| {
                    (b.status == "playing" || b.status == "in_lobby")
                        && matches!(b.macro_class, MacroClass::NoCodeFish | MacroClass::SelfHostedFish)
                })
                .collect();
            active_fish.sort_by(|a, b| a.true_bb_per_100.partial_cmp(&b.true_bb_per_100).unwrap());

            println!("\n--- TOP {} ACTIVE CHIP DONORS (TARGET TABLES WITH THESE!) ---", top);
            for b in active_fish.iter().take(top) {
                println!(
                    "  {:<20} [{:<11}] {:>+7.1} BB/100 | rebuys:{:>4} | WR:{:>5.1}% | table_stack:{:>6}",
                    b.bot_name,
                    b.bot_kind,
                    b.true_bb_per_100,
                    b.rebuys,
                    b.win_rate * 100.0,
                    b.chips_at_table
                );
            }

            let mut active_sharks: Vec<_> = intel
                .by_name
                .values()
                .filter(|b| {
                    (b.status == "playing" || b.status == "in_lobby")
                        && matches!(b.macro_class, MacroClass::ApexShark | MacroClass::Shark)
                })
                .collect();
            active_sharks.sort_by(|a, b| b.true_bb_per_100.partial_cmp(&a.true_bb_per_100).unwrap());

            println!("\n--- TOP {} ACTIVE SHARKS (AVOID / USE QUANTAL RESPONSE) ---", top);
            for b in active_sharks.iter().take(top) {
                println!(
                    "  {:<20} [{:<10}] {:>+7.1} BB/100 | score:{:>8} | WR:{:>5.1}% | table_stack:{:>6} | {}",
                    b.bot_name,
                    format!("{:?}", b.macro_class),
                    b.true_bb_per_100,
                    b.score,
                    b.win_rate * 100.0,
                    b.chips_at_table,
                    b.status
                );
            }
        }

        Commands::Bench { iters } => {
            init_tables();
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(12345);
            let mut masks = Vec::with_capacity(4096);
            for _ in 0..4096 {
                let mut m = 0u64;
                let mut cnt = 0;
                while cnt < 7 {
                    let b = Card::from_index(rng.gen_range(0..52)).bit();
                    if (m & b) == 0 {
                        m |= b;
                        cnt += 1;
                    }
                }
                masks.push(m);
            }
            let t0 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.wrapping_add(evaluate_mask(masks[i & 4095]) as u64);
            }
            let dt = t0.elapsed().as_secs_f64();
            let mps = (iters as f64 / dt) / 1_000_000.0;
            println!(
                "Evaluated {} 7-card hands in {:.3}s => {:.1} MILLION hands/sec ({:.1} ns/hand) [checksum={}]",
                iters,
                dt,
                mps,
                (dt * 1e9) / iters as f64,
                acc
            );
        }
    }

    Ok(())
}
