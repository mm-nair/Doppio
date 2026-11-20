use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand, ValueEnum};
use doppio::cards::Card;
use doppio::engine::{run_live_bot, BotConfig};
use doppio::eval::{evaluate_mask, init_tables};
use doppio::intel::{EcosystemIntel, MacroClass};
use doppio::sim::{run_simulation, SimTablePreset};
use doppio::solver::StrategyVersion;
use rand::Rng;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::time::Instant;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(name = "doppio", about = "Doppio — Ultra-fast Bayesian-Range & Meta-Intelligence OpenPoker Bot")]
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
        /// Strategy version: v3 (DCFR+RNR, default) or v2 (heuristic EV)
        #[arg(long, value_enum, default_value_t = StrategyArg::V3)]
        strategy: StrategyArg,
    },
    /// Run high-speed 6-max self-play simulation against OpenPoker archetypes
    Sim {
        /// Number of hands to simulate
        #[arg(long, default_value_t = 3000)]
        hands: usize,
        /// Table preset: mixed, fish, sharks, v3-vs-v2
        #[arg(long, value_enum, default_value_t = TableArg::Mixed)]
        table: TableArg,
        /// Strategy version for hero seat: v3 (DCFR+RNR) or v2 (heuristic EV)
        #[arg(long, value_enum, default_value_t = StrategyArg::V3)]
        strategy: StrategyArg,
        /// Random seed
        #[arg(long, default_value_t = 42)]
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
}

#[derive(Copy, Clone, ValueEnum)]
enum StrategyArg {
    V1,
    V2,
    V3,
}

impl From<StrategyArg> for StrategyVersion {
    fn from(s: StrategyArg) -> Self {
        match s {
            StrategyArg::V1 => StrategyVersion::V1Original,
            StrategyArg::V2 => StrategyVersion::V2Heuristic,
            StrategyArg::V3 => StrategyVersion::V3Dcfr,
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
        } => {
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

        Commands::Sim { hands, table, strategy, seed } => {
            let preset = match table {
                TableArg::Mixed => SimTablePreset::MixedOpenPoker,
                TableArg::Fish => SimTablePreset::FishFeast,
                TableArg::Sharks => SimTablePreset::SharkTank,
                TableArg::V3VsV2 => SimTablePreset::V3VsV2,
                TableArg::V3VsV1 => SimTablePreset::V3VsV1,
                TableArg::V2VsV1 => SimTablePreset::V2VsV1,
                TableArg::V1V2V3 => SimTablePreset::V1V2V3,
            };
            let strat: StrategyVersion = strategy.into();
            let rep = run_simulation(hands, preset, strat, seed);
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
