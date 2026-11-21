use crate::blueprint::{train_preflop_blueprint, PreflopBlueprint, PreflopSpot};
use crate::cards::{Card, Combo};
use crate::cfr_v4::{generate_river_value_dataset, generate_turn_value_dataset};
use crate::nn::{TrainConfig, ValueNet};
use crate::sim::{run_simulation_with_v4_models, SimTablePreset};
use crate::solver::StrategyVersion;
use crate::v4_params::{
    set_global_v4_models, V4MetaParams, V4Models, V4_PARAM_DIM,
};
use anyhow::Result;
use rand::Rng;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TrainStage {
    All,
    Preflop,
    RiverNet,
    TurnNet,
    Meta,
}

#[derive(Clone, Debug)]
pub struct V4TrainOptions {
    pub stage: TrainStage,
    pub out_dir: String,
    pub threads: usize,
    pub preflop_iters: usize,
    pub river_turn_states: usize,
    pub turn_flop_states: usize,
    pub meta_gens: usize,
    pub meta_pop: usize,
    pub meta_hands: usize,
    pub seed: u64,
}

impl Default for V4TrainOptions {
    fn default() -> Self {
        Self {
            stage: TrainStage::All,
            out_dir: crate::v4_params::DEFAULT_V4_MODEL_DIR.to_string(),
            threads: 16,
            preflop_iters: 24_000_000,
            river_turn_states: 3_200,
            turn_flop_states: 1_800,
            meta_gens: 8,
            meta_pop: 16,
            meta_hands: 1_500,
            seed: 202604,
        }
    }
}

pub fn run_v4_training(opts: &V4TrainOptions) -> Result<()> {
    crate::eval::init_tables();
    let out_dir = Path::new(&opts.out_dir);
    std::fs::create_dir_all(out_dir)?;

    let t_all = Instant::now();
    println!("=========================================================================");
    println!("  DOPPIO V4 MULTI-STAGE TRAINING PIPELINE (PURE RUST, {} THREADS)", opts.threads);
    println!("  Output dir: {}", out_dir.display());
    println!("=========================================================================");

    // Load any pre-existing artifacts in `out_dir` so individual stages can run independently!
    let mut bundle = V4Models::load_from_dir(out_dir);

    // -------------------------------------------------------------------------
    // STAGE 1: 6-Max Zero-Rake Preflop Equilibrium Blueprint (Parallel MCCFR)
    // -------------------------------------------------------------------------
    if matches!(opts.stage, TrainStage::All | TrainStage::Preflop) {
        println!(
            "\n[Stage 1/4] Training 6-Max Zero-Rake Preflop Blueprint ({} MCCFR iters on {} threads)...",
            opts.preflop_iters, opts.threads
        );
        let t0 = Instant::now();
        let bp = train_preflop_blueprint(opts.preflop_iters, opts.threads, opts.seed);
        let dt = t0.elapsed().as_secs_f64();
        let bp_path = out_dir.join("preflop_blueprint.json");
        bp.save_json(&bp_path)?;
        println!(
            "  Done in {:.2}s ({:.2}M iters/sec) -> saved {}",
            dt,
            (bp.total_iters as f64 / dt.max(1e-3)) / 1e6,
            bp_path.display()
        );
        print_preflop_diagnostics(&bp);
        bundle.preflop = Some(Arc::new(bp));
    }

    // -------------------------------------------------------------------------
    // STAGE 2: Exact River DCFR -> DeepStack/ReBeL RiverValueNet (for Turn DCFR)
    // -------------------------------------------------------------------------
    if matches!(opts.stage, TrainStage::All | TrainStage::RiverNet) {
        println!(
            "\n[Stage 2/4] Generating Exact River DCFR Dataset ({} Turn states x 6 rivers on {} threads)...",
            opts.river_turn_states, opts.threads
        );
        let t0 = Instant::now();
        let samples = generate_river_value_dataset(
            opts.river_turn_states,
            6,
            opts.threads,
            opts.seed ^ 0x1111_2222,
        );
        println!(
            "  Generated {} combo-level River DCFR targets in {:.2}s",
            samples.len(),
            t0.elapsed().as_secs_f64()
        );

        let t1 = Instant::now();
        let cfg = TrainConfig {
            epochs: 60,
            batch_size: 1024,
            lr: 3e-3,
            weight_decay: 1e-4,
            huber_delta: 0.25,
            threads: opts.threads,
            seed: opts.seed ^ 0x3333_4444,
        };
        let river_net = ValueNet::train("river_value_net_v4", &samples, &cfg);
        let rpath = out_dir.join("river_value_net.json");
        river_net.save_json(&rpath)?;
        println!(
            "  Trained RiverValueNet in {:.2}s | Val RMSE: {:.4} | Val R^2: {:.4} -> saved {}",
            t1.elapsed().as_secs_f64(),
            river_net.val_rmse,
            river_net.val_r2,
            rpath.display()
        );
        bundle.river_net = Some(Arc::new(river_net));
    }

    // -------------------------------------------------------------------------
    // STAGE 3: Bootstrapped Turn DCFR + RiverValueNet -> TurnValueNet (for Flop DCFR)
    // -------------------------------------------------------------------------
    if matches!(opts.stage, TrainStage::All | TrainStage::TurnNet) {
        let rnet = bundle
            .river_net
            .clone()
            .ok_or_else(|| anyhow::anyhow!("Stage 3 requires trained river_value_net.json first!"))?;

        println!(
            "\n[Stage 3/4] Bootstrapping Turn DCFR + RiverValueNet Dataset ({} Flop states x 4 turns on {} threads)...",
            opts.turn_flop_states, opts.threads
        );
        let t0 = Instant::now();
        let samples = generate_turn_value_dataset(
            &rnet,
            opts.turn_flop_states,
            4,
            opts.threads,
            opts.seed ^ 0x5555_6666,
        );
        println!(
            "  Generated {} combo-level Bootstrapped Turn DCFR targets in {:.2}s",
            samples.len(),
            t0.elapsed().as_secs_f64()
        );

        let t1 = Instant::now();
        let cfg = TrainConfig {
            epochs: 60,
            batch_size: 1024,
            lr: 3e-3,
            weight_decay: 1e-4,
            huber_delta: 0.25,
            threads: opts.threads,
            seed: opts.seed ^ 0x7777_8888,
        };
        let turn_net = ValueNet::train("turn_value_net_v4", &samples, &cfg);
        let tpath = out_dir.join("turn_value_net.json");
        turn_net.save_json(&tpath)?;
        println!(
            "  Trained TurnValueNet in {:.2}s | Val RMSE: {:.4} | Val R^2: {:.4} -> saved {}",
            t1.elapsed().as_secs_f64(),
            turn_net.val_rmse,
            turn_net.val_r2,
            tpath.display()
        );
        bundle.turn_net = Some(Arc::new(turn_net));
    }

    // -------------------------------------------------------------------------
    // STAGE 4: Parallel Evolutionary (CEM) Self-Play Meta-Optimization!
    // -------------------------------------------------------------------------
    if matches!(opts.stage, TrainStage::All | TrainStage::Meta) {
        println!(
            "\n[Stage 4/4] Running Parallel CEM Self-Play Meta-Optimization ({} gens x {} pop x {} hands/env on {} threads)...",
            opts.meta_gens, opts.meta_pop, opts.meta_hands, opts.threads
        );
        let t0 = Instant::now();
        let best_params = optimize_meta_params(&bundle, opts);
        let ppath = out_dir.join("meta_params.json");
        best_params.save_json(&ppath)?;
        bundle.params = best_params;
        println!(
            "  Completed Stage 4 Meta-Optimization in {:.2}s -> saved {}",
            t0.elapsed().as_secs_f64(),
            ppath.display()
        );
    }

    // Update global bundle in memory for any subsequent in-process calls
    set_global_v4_models(Arc::new(bundle.clone()));
    println!(
        "\n=========================================================================\n  DOPPIO V4 TRAINING COMPLETE in {:.1}s\n  Bundle: {}\n=========================================================================",
        t_all.elapsed().as_secs_f64(),
        bundle.summary_line()
    );
    Ok(())
}

fn print_preflop_diagnostics(bp: &PreflopBlueprint) {
    let probe = |s1: &str, s2: &str| {
        Combo::new(Card::parse(s1).unwrap(), Card::parse(s2).unwrap()).class169()
    };
    let hands = [
        ("AA ", probe("As", "Ah")),
        ("AKs", probe("As", "Ks")),
        ("A5s", probe("As", "5s")),
        ("JTs", probe("Js", "Ts")),
        ("77 ", probe("7s", "7h")),
        ("KJo", probe("Ks", "Jd")),
        ("72o", probe("7s", "2d")),
    ];
    println!("  Preflop Blueprint Diagnostic (Raise% = R_small + R_big | Call%):");
    println!("    Hand | UTG RFI | BTN RFI | SB RFI  | BB vs BTN (C/3B) | vs 3B IP (C/4B)");
    for (lbl, c) in hands {
        let u = bp.lookup(PreflopSpot::Rfi { pos_idx: 0, short_stack: false }, c);
        let b = bp.lookup(PreflopSpot::Rfi { pos_idx: 3, short_stack: false }, c);
        let sb = bp.lookup(PreflopSpot::Rfi { pos_idx: 4, short_stack: false }, c);
        let bb = bp.lookup(
            PreflopSpot::VsOpen {
                hero_pos_idx: 5,
                opener_bucket: 2,
                short_stack: false,
            },
            c,
        );
        let v3 = bp.lookup(
            PreflopSpot::Vs3Bet {
                in_pos: true,
                short_stack: false,
            },
            c,
        );
        println!(
            "    {}  |  {:5.1}% |  {:5.1}% | {:5.1}%  | {:5.1}% / {:5.1}%   | {:5.1}% / {:5.1}%",
            lbl,
            (u[2] + u[3]) * 100.0,
            (b[2] + b[3]) * 100.0,
            (sb[2] + sb[3]) * 100.0,
            bb[1] * 100.0,
            (bb[2] + bb[3]) * 100.0,
            v3[1] * 100.0,
            (v3[2] + v3[3]) * 100.0,
        );
    }
}

#[derive(Clone, Debug)]
struct CandidateEval {
    params: V4MetaParams,
    fitness: f64,
    v4_vs_v3: f64,
    sharks: f64,
    mixed: f64,
    fish: f64,
}

fn evaluate_candidate(
    base_models: &V4Models,
    params: V4MetaParams,
    hands: usize,
    seed: u64,
) -> CandidateEval {
    let mut m = base_models.clone();
    m.params = params.clone();

    // 1. Head-to-head V4 vs V3 (3x V4 seats [0,2,4] vs 3x V3 seats [1,3,5]) -> exact average V4 BB/100!
    let rep_h2h = run_simulation_with_v4_models(
        hands,
        SimTablePreset::V4VsV3,
        StrategyVersion::V4Trained,
        seed ^ 0x1001,
        Some(&m),
    );
    let v4_bb_avg = (rep_h2h.per_player_net[0].2
        + rep_h2h.per_player_net[2].2
        + rep_h2h.per_player_net[4].2)
        / 3.0;

    // 2. SharkTank (1x V4 vs 5x Sharp Sharks)
    let rep_sharks = run_simulation_with_v4_models(
        hands,
        SimTablePreset::SharkTank,
        StrategyVersion::V4Trained,
        seed ^ 0x2002,
        Some(&m),
    );
    let sharks_bb = rep_sharks.bb_per_100;

    // 3. MixedOpenPoker (target OpenPoker live table!)
    let rep_mixed = run_simulation_with_v4_models(
        hands,
        SimTablePreset::MixedOpenPoker,
        StrategyVersion::V4Trained,
        seed ^ 0x3003,
        Some(&m),
    );
    let mixed_bb = rep_mixed.bb_per_100;

    // 4. FishFeast (pure ATM table)
    let rep_fish = run_simulation_with_v4_models(
        hands,
        SimTablePreset::FishFeast,
        StrategyVersion::V4Trained,
        seed ^ 0x4004,
        Some(&m),
    );
    let fish_bb = rep_fish.bb_per_100;

    // Balanced multi-environment composite fitness:
    // heavily rewards beating V3 head-to-head + crushing SharkTank + maximizing Mixed/Fish EV!
    let fitness = 0.34 * v4_vs_v3_score(v4_bb_avg)
        + 0.24 * sharks_bb
        + 0.26 * (mixed_bb * 0.55)
        + 0.16 * (fish_bb * 0.45);

    CandidateEval {
        params,
        fitness,
        v4_vs_v3: v4_bb_avg,
        sharks: sharks_bb,
        mixed: mixed_bb,
        fish: fish_bb,
    }
}

#[inline]
fn v4_vs_v3_score(v4_bb_avg: f64) -> f64 {
    // 1 BB/100 head-to-head against V3 is worth 2x because it's zero-sum against a strong CFR bot
    v4_bb_avg * 1.5
}

fn optimize_meta_params(base_models: &V4Models, opts: &V4TrainOptions) -> V4MetaParams {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(opts.seed ^ 0xCAFE_BABE_4444);
    let mut mean = V4MetaParams::default().to_vec();
    let mut std = [0.0f64; V4_PARAM_DIM];
    for i in 0..V4_PARAM_DIM {
        let span = V4MetaParams::BOUNDS[i].1 - V4MetaParams::BOUNDS[i].0;
        std[i] = span * 0.16;
    }

    let pop_size = opts.meta_pop.max(6);
    let elite_k = (pop_size / 4).max(3);
    let best_ever = evaluate_candidate(
        base_models,
        V4MetaParams::default(),
        opts.meta_hands,
        opts.seed ^ 0xA000,
    );
    println!(
        "  Gen 0 (default V4): fitness={:+.1} | V4vV3={:+.1} | Sharks={:+.1} | Mixed={:+.1} | Fish={:+.1}",
        best_ever.fitness, best_ever.v4_vs_v3, best_ever.sharks, best_ever.mixed, best_ever.fish
    );

    let mut best_params = best_ever.params.clone();

    for gen in 1..=opts.meta_gens {
        // Common Random Numbers (CRN) per generation so all candidates face IDENTICAL hand deals!
        // Rotating seed across generations prevents overfitting to a single seed!
        let gen_seed = opts.seed.wrapping_add((gen as u64).wrapping_mul(1_000_003));

        let mut candidates: Vec<V4MetaParams> = Vec::with_capacity(pop_size);
        // Candidate 0 = current best elitist anchor; Candidate 1 = current CEM mean
        candidates.push(best_params.clone());
        candidates.push(V4MetaParams::from_vec(&mean));
        while candidates.len() < pop_size {
            let mut v = [0.0f64; V4_PARAM_DIM];
            for i in 0..V4_PARAM_DIM {
                let u1 = rng.gen::<f64>().clamp(1e-9, 1.0);
                let u2 = rng.gen::<f64>();
                let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                v[i] = (mean[i] + z * std[i])
                    .clamp(V4MetaParams::BOUNDS[i].0, V4MetaParams::BOUNDS[i].1);
            }
            candidates.push(V4MetaParams::from_vec(&v));
        }

        // Evaluate entire population concurrently across `opts.threads` workers!
        let chunk_sz = (candidates.len() + opts.threads.max(1) - 1) / opts.threads.max(1);
        let mut evals: Vec<CandidateEval> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk in candidates.chunks(chunk_sz) {
                handles.push(s.spawn(move || {
                    chunk
                        .iter()
                        .map(|p| evaluate_candidate(base_models, p.clone(), opts.meta_hands, gen_seed))
                        .collect::<Vec<_>>()
                }));
            }
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });

        evals.sort_by(|a, b| {
            b.fitness
                .partial_cmp(&a.fitness)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Update best_params if top candidate beat the elitist anchor on this generation's CRN deals!
        if evals[0].fitness > evals.iter().find(|e| e.params.to_vec() == best_params.to_vec()).map(|e| e.fitness).unwrap_or(f64::NEG_INFINITY) {
            best_params = evals[0].params.clone();
        }

        // Cross-Entropy Method (CEM) smoothed mean & std update from top-`elite_k` elites
        let elites = &evals[..elite_k.min(evals.len())];
        let mut new_mean = [0.0f64; V4_PARAM_DIM];
        for e in elites {
            let v = e.params.to_vec();
            for i in 0..V4_PARAM_DIM {
                new_mean[i] += v[i];
            }
        }
        for i in 0..V4_PARAM_DIM {
            new_mean[i] /= elites.len() as f64;
        }
        let mut new_std = [0.0f64; V4_PARAM_DIM];
        for e in elites {
            let v = e.params.to_vec();
            for i in 0..V4_PARAM_DIM {
                let d = v[i] - new_mean[i];
                new_std[i] += d * d;
            }
        }
        let alpha_smooth = 0.65;
        let decay = 0.90f64.powi(gen as i32);
        for i in 0..V4_PARAM_DIM {
            let span = V4MetaParams::BOUNDS[i].1 - V4MetaParams::BOUNDS[i].0;
            let emp_s = (new_std[i] / elites.len() as f64).sqrt();
            mean[i] = alpha_smooth * new_mean[i] + (1.0 - alpha_smooth) * mean[i];
            std[i] = (alpha_smooth * emp_s + (1.0 - alpha_smooth) * std[i] * decay)
                .clamp(span * 0.02, span * 0.22);
        }

        println!(
            "  Gen {}/{}: top_fit={:+.1} | V4vV3={:+.1} | Sharks={:+.1} | Mixed={:+.1} | Fish={:+.1}",
            gen,
            opts.meta_gens,
            evals[0].fitness,
            evals[0].v4_vs_v3,
            evals[0].sharks,
            evals[0].mixed,
            evals[0].fish,
        );
    }

    // Final tie-break check on a larger held-out verification seed between `best_params`, `mean`, and `default`!
    let verify_hands = (opts.meta_hands * 2).max(3_000);
    let verify_seed = opts.seed ^ 0x9999_AAAA_5555;
    let finalists = vec![
        ("default", V4MetaParams::default()),
        ("cem_best", best_params),
        ("cem_mean", V4MetaParams::from_vec(&mean)),
    ];
    let verified: Vec<(&str, CandidateEval)> = std::thread::scope(|s| {
        let handles: Vec<_> = finalists
            .into_iter()
            .map(|(tag, p)| {
                s.spawn(move || (tag, evaluate_candidate(base_models, p, verify_hands, verify_seed)))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!("  Held-out Finalist Selection ({} hands/env, unseen seed):", verify_hands);
    for (tag, ev) in &verified {
        println!(
            "    {:<10}: fit={:+.1} | V4vV3={:+.1} | Sharks={:+.1} | Mixed={:+.1} | Fish={:+.1}",
            tag, ev.fitness, ev.v4_vs_v3, ev.sharks, ev.mixed, ev.fish
        );
    }
    verified
        .into_iter()
        .max_by(|a, b| {
            a.1.fitness
                .partial_cmp(&b.1.fitness)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(_, ev)| ev.params)
        .unwrap_or_default()
}
