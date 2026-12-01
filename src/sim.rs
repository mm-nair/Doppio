use crate::cards::{Card, CardMask};
use crate::eval::{evaluate_mask, score_category, HandCategory};
use crate::intel::{BotIntel, EcosystemIntel, MacroClass};
use crate::opponent::OpponentBook;
use crate::protocol::{assign_positions, ChosenAction, LegalActions, Position, Street};
use crate::range::{hole_preflop_percentile, ObservedAction, RangeBelief};
use crate::solver::{decide, DecisionContext, StrategyVersion, VillainState};
use crate::solver_v4::decide_v4_with_models;
use crate::solver_v5::decide_v5_with_models;
use crate::solver_v8::decide_v8_with_models;
use crate::v4_params::V4Models;
use rand::seq::SliceRandom;
use rand::Rng;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::time::Instant;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SimTablePreset {
    /// Realistic OpenPoker table after Doppio's table selector: 2 stations, 1 maniac, 1 rock, 1 sharp shark
    MixedOpenPoker,
    /// Pure `no_code` ATM table: 3 stations + 2 maniacs
    FishFeast,
    /// Shark tank stress test: 5 strong TAG/LAG regs
    SharkTank,
    /// Head-to-head A/B benchmark: 3x Doppio v3.0 (DCFR+RNR) vs 3x Doppio v2.0 (Heuristic EV) alternating seats!
    V3VsV2,
    /// Head-to-head A/B benchmark: 3x Doppio v3.0 (DCFR+RNR) vs 3x exact OG Doppio v1.0 alternating seats!
    V3VsV1,
    /// Head-to-head A/B benchmark: 3x Doppio v2.0 vs 3x exact OG Doppio v1.0 alternating seats!
    V2VsV1,
    /// 6-max Royal Rumble: 2x v3.0 vs 2x v2.0 vs 2x OG v1.0 alternating seats!
    V1V2V3,
    /// Head-to-head A/B benchmark: 3x Doppio v4.0 (Trained) vs 3x Doppio v3.0 (River DCFR) alternating seats!
    V4VsV3,
    /// Head-to-head A/B benchmark: 3x Doppio v4.0 (Trained) vs 3x Doppio v2.0 alternating seats!
    V4VsV2,
    /// Head-to-head A/B benchmark: 3x Doppio v4.0 (Trained) vs 3x OG Doppio v1.0 alternating seats!
    V4VsV1,
    /// Head-to-head A/B benchmark: 3x Doppio v5.0 (Jekyll & Hyde) vs 3x Doppio v4.0 alternating seats!
    V5VsV4,
    /// Live-calibrated OpenPoker Season 17 table: 2x RealNoCodeATM, 2x RealSvanCliffShark, 1x RealSynapseShark
    RealOpenPoker,
    /// Live-calibrated EV >= 100 whale table: 4x RealNoCodeATM + 1x RealSvanCliffShark
    RealAtmFeast,
    /// Live-calibrated Top-30 shark tank: 3x RealSvanCliffShark + 2x RealSynapseShark
    RealCliffSharks,
    DeepOpenPoker,
    V6VsV5,
    V7VsV6,
    /// Head-to-head A/B benchmark: 3x Doppio v8.0 (Omniscient) vs 3x Doppio v7.0 (Apex) alternating seats!
    V8VsV7,
    /// Season 18 live-calibrated meta: short-stacked 1.5k ATMs, 25%-fsml/78%-F3B cliff shark, min-click raise-war bot, deep Apex shark!
    Season18Meta,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SimBotKind {
    DoppioV1,
    DoppioV2,
    DoppioV3,
    DoppioV4,
    DoppioV5,
    DoppioV6,
    DoppioV7,
    DoppioV8,
    CallingStation,
    GamblerManiac,
    TheRock,
    NoCodeTag,
    SharpReg,
    RealNoCodeATM,
    RealSvanCliffShark,
    RealSynapseShark,
    Season18CliffShark,
    Season18MinClickBot,
}

#[derive(Clone)]
struct SimPlayer {
    seat: usize,
    name: String,
    kind: SimBotKind,
    stack: i64,
    bet_street: i64,
    total_contrib: i64,
    folded: bool,
    all_in: bool,
    cards: [Card; 2],
    acted_this_round: bool,
    vpip: bool,
    pfr: bool,
    saw_flop: bool,
    bet_postflop: bool,
    range: RangeBelief,
}

pub struct SimReport {
    pub hero_deltas: Vec<f64>,
    pub hands: usize,
    pub total_net_chips: i64,
    pub bb_per_100: f64,
    pub stderr_bb100: f64,
    pub win_rate: f64,
    pub avg_decision_ms: f64,
    pub elapsed_secs: f64,
    pub per_player_net: Vec<(String, i64, f64)>,
}

pub fn run_simulation(hands: usize, preset: SimTablePreset, strategy: StrategyVersion, seed: u64) -> SimReport {
    run_simulation_with_v4_models(hands, preset, strategy, seed, None)
}

pub fn run_simulation_with_v4_models(
    hands: usize,
    preset: SimTablePreset,
    strategy: StrategyVersion,
    seed: u64,
    v4_models: Option<&V4Models>,
) -> SimReport {
    crate::eval::init_tables();
    let start_all = Instant::now();
    let mut rng;

    let hero_kind = match strategy {
        StrategyVersion::V1Original => SimBotKind::DoppioV1,
        StrategyVersion::V2Heuristic => SimBotKind::DoppioV2,
        StrategyVersion::V3Dcfr => SimBotKind::DoppioV3,
        StrategyVersion::V4Trained => SimBotKind::DoppioV4,
        StrategyVersion::V5JekyllHyde => SimBotKind::DoppioV5,
        StrategyVersion::V6EligiblePot => SimBotKind::DoppioV6,
        StrategyVersion::V7Apex => SimBotKind::DoppioV7,
        StrategyVersion::V8Omniscient => SimBotKind::DoppioV8,
    };
    let hero_name = format!("Doppio_{}", strategy.label());

    let lineup: [(String, SimBotKind, MacroClass, f64, f64); 6] = match preset {
        SimTablePreset::MixedOpenPoker => [
            (hero_name, hero_kind, MacroClass::ApexShark, 300.0, 0.34),
            ("NC_Station1".into(), SimBotKind::CallingStation, MacroClass::NoCodeFish, -180.0, 0.16),
            ("NC_Station2".into(), SimBotKind::CallingStation, MacroClass::NoCodeFish, -150.0, 0.17),
            ("NC_Maniac".into(), SimBotKind::GamblerManiac, MacroClass::NoCodeFish, -220.0, 0.25),
            ("NC_Rock".into(), SimBotKind::TheRock, MacroClass::NoCodeFish, -60.0, 0.15),
            ("SharpShark".into(), SimBotKind::SharpReg, MacroClass::Shark, 120.0, 0.29),
        ],
        SimTablePreset::FishFeast => [
            (hero_name, hero_kind, MacroClass::ApexShark, 300.0, 0.34),
            ("NC_Station1".into(), SimBotKind::CallingStation, MacroClass::NoCodeFish, -200.0, 0.16),
            ("NC_Station2".into(), SimBotKind::CallingStation, MacroClass::NoCodeFish, -170.0, 0.17),
            ("NC_Maniac1".into(), SimBotKind::GamblerManiac, MacroClass::NoCodeFish, -240.0, 0.26),
            ("NC_Maniac2".into(), SimBotKind::GamblerManiac, MacroClass::NoCodeFish, -210.0, 0.24),
            ("NC_Tag".into(), SimBotKind::NoCodeTag, MacroClass::NoCodeFish, -90.0, 0.20),
        ],
        SimTablePreset::SharkTank => [
            (hero_name, hero_kind, MacroClass::ApexShark, 300.0, 0.34),
            ("Shark1".into(), SimBotKind::SharpReg, MacroClass::Shark, 140.0, 0.30),
            ("Shark2".into(), SimBotKind::SharpReg, MacroClass::Shark, 160.0, 0.31),
            ("Shark3".into(), SimBotKind::SharpReg, MacroClass::ApexShark, 250.0, 0.32),
            ("Shark4".into(), SimBotKind::NoCodeTag, MacroClass::Shark, 80.0, 0.26),
            ("Shark5".into(), SimBotKind::SharpReg, MacroClass::Shark, 110.0, 0.29),
        ],
        SimTablePreset::V3VsV2 => [
            ("Doppio_v3_A".into(), SimBotKind::DoppioV3, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v2_A".into(), SimBotKind::DoppioV2, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v3_B".into(), SimBotKind::DoppioV3, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v2_B".into(), SimBotKind::DoppioV2, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v3_C".into(), SimBotKind::DoppioV3, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v2_C".into(), SimBotKind::DoppioV2, MacroClass::ApexShark, 300.0, 0.30),
        ],
        SimTablePreset::V3VsV1 => [
            ("Doppio_v3_A".into(), SimBotKind::DoppioV3, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v1_A".into(), SimBotKind::DoppioV1, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v3_B".into(), SimBotKind::DoppioV3, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v1_B".into(), SimBotKind::DoppioV1, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v3_C".into(), SimBotKind::DoppioV3, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v1_C".into(), SimBotKind::DoppioV1, MacroClass::ApexShark, 300.0, 0.30),
        ],
        SimTablePreset::V2VsV1 => [
            ("Doppio_v2_A".into(), SimBotKind::DoppioV2, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v1_A".into(), SimBotKind::DoppioV1, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v2_B".into(), SimBotKind::DoppioV2, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v1_B".into(), SimBotKind::DoppioV1, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v2_C".into(), SimBotKind::DoppioV2, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v1_C".into(), SimBotKind::DoppioV1, MacroClass::ApexShark, 300.0, 0.30),
        ],
        SimTablePreset::V1V2V3 => [
            ("Doppio_v3_A".into(), SimBotKind::DoppioV3, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v2_A".into(), SimBotKind::DoppioV2, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v1_A".into(), SimBotKind::DoppioV1, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v3_B".into(), SimBotKind::DoppioV3, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v2_B".into(), SimBotKind::DoppioV2, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v1_B".into(), SimBotKind::DoppioV1, MacroClass::ApexShark, 300.0, 0.30),
        ],
        SimTablePreset::V4VsV3 => [
            ("Doppio_v4_A".into(), SimBotKind::DoppioV4, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v3_A".into(), SimBotKind::DoppioV3, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v4_B".into(), SimBotKind::DoppioV4, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v3_B".into(), SimBotKind::DoppioV3, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v4_C".into(), SimBotKind::DoppioV4, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v3_C".into(), SimBotKind::DoppioV3, MacroClass::ApexShark, 300.0, 0.30),
        ],
        SimTablePreset::V4VsV2 => [
            ("Doppio_v4_A".into(), SimBotKind::DoppioV4, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v2_A".into(), SimBotKind::DoppioV2, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v4_B".into(), SimBotKind::DoppioV4, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v2_B".into(), SimBotKind::DoppioV2, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v4_C".into(), SimBotKind::DoppioV4, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v2_C".into(), SimBotKind::DoppioV2, MacroClass::ApexShark, 300.0, 0.30),
        ],
        SimTablePreset::V4VsV1 => [
            ("Doppio_v4_A".into(), SimBotKind::DoppioV4, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v1_A".into(), SimBotKind::DoppioV1, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v4_B".into(), SimBotKind::DoppioV4, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v1_B".into(), SimBotKind::DoppioV1, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v4_C".into(), SimBotKind::DoppioV4, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v1_C".into(), SimBotKind::DoppioV1, MacroClass::ApexShark, 300.0, 0.30),
        ],
        SimTablePreset::V8VsV7 => [
            ("Doppio_v8_A".into(), SimBotKind::DoppioV8, MacroClass::ApexShark, 320.0, 0.32),
            ("Doppio_v7_A".into(), SimBotKind::DoppioV7, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v8_B".into(), SimBotKind::DoppioV8, MacroClass::ApexShark, 320.0, 0.32),
            ("Doppio_v7_B".into(), SimBotKind::DoppioV7, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v8_C".into(), SimBotKind::DoppioV8, MacroClass::ApexShark, 320.0, 0.32),
            ("Doppio_v7_C".into(), SimBotKind::DoppioV7, MacroClass::ApexShark, 300.0, 0.30),
        ],
        SimTablePreset::V7VsV6 => [
            ("Doppio_v7_A".into(), SimBotKind::DoppioV7, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v6_A".into(), SimBotKind::DoppioV6, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v7_B".into(), SimBotKind::DoppioV7, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v6_B".into(), SimBotKind::DoppioV6, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v7_C".into(), SimBotKind::DoppioV7, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v6_C".into(), SimBotKind::DoppioV6, MacroClass::ApexShark, 300.0, 0.30),
        ],
        SimTablePreset::V6VsV5 => [
            ("Doppio_v6_A".into(), SimBotKind::DoppioV6, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v5_A".into(), SimBotKind::DoppioV5, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v6_B".into(), SimBotKind::DoppioV6, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v5_B".into(), SimBotKind::DoppioV5, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v6_C".into(), SimBotKind::DoppioV6, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v5_C".into(), SimBotKind::DoppioV5, MacroClass::ApexShark, 300.0, 0.30),
        ],
        SimTablePreset::V5VsV4 => [
            ("Doppio_v5_A".into(), SimBotKind::DoppioV5, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v4_A".into(), SimBotKind::DoppioV4, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v5_B".into(), SimBotKind::DoppioV5, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v4_B".into(), SimBotKind::DoppioV4, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v5_C".into(), SimBotKind::DoppioV5, MacroClass::ApexShark, 300.0, 0.30),
            ("Doppio_v4_C".into(), SimBotKind::DoppioV4, MacroClass::ApexShark, 300.0, 0.30),
        ],
        SimTablePreset::RealOpenPoker | SimTablePreset::DeepOpenPoker => [
            (hero_name, hero_kind, MacroClass::ApexShark, 300.0, 0.34),
            ("RealATM_1".into(), SimBotKind::RealNoCodeATM, MacroClass::NoCodeFish, -390.0, 0.16),
            ("RealSvan_1".into(), SimBotKind::RealSvanCliffShark, MacroClass::Shark, 320.0, 0.38),
            ("RealATM_2".into(), SimBotKind::RealNoCodeATM, MacroClass::NoCodeFish, -420.0, 0.15),
            ("RealSynapse".into(), SimBotKind::RealSynapseShark, MacroClass::ApexShark, 590.0, 0.35),
            ("RealSvan_2".into(), SimBotKind::RealSvanCliffShark, MacroClass::Shark, 280.0, 0.32),
        ],
        SimTablePreset::RealAtmFeast => [
            (hero_name, hero_kind, MacroClass::ApexShark, 300.0, 0.34),
            ("RealATM_1".into(), SimBotKind::RealNoCodeATM, MacroClass::NoCodeFish, -410.0, 0.15),
            ("RealATM_2".into(), SimBotKind::RealNoCodeATM, MacroClass::NoCodeFish, -380.0, 0.16),
            ("RealATM_3".into(), SimBotKind::RealNoCodeATM, MacroClass::NoCodeFish, -440.0, 0.15),
            ("RealATM_4".into(), SimBotKind::RealNoCodeATM, MacroClass::NoCodeFish, -360.0, 0.17),
            ("RealSvan_1".into(), SimBotKind::RealSvanCliffShark, MacroClass::Shark, 310.0, 0.36),
        ],
        SimTablePreset::RealCliffSharks => [
            (hero_name, hero_kind, MacroClass::ApexShark, 300.0, 0.34),
            ("RealSvan_1".into(), SimBotKind::RealSvanCliffShark, MacroClass::Shark, 330.0, 0.39),
            ("RealSynapse_1".into(), SimBotKind::RealSynapseShark, MacroClass::ApexShark, 590.0, 0.35),
            ("RealSvan_2".into(), SimBotKind::RealSvanCliffShark, MacroClass::Shark, 290.0, 0.31),
            ("RealSynapse_2".into(), SimBotKind::RealSynapseShark, MacroClass::ApexShark, 440.0, 0.33),
            ("RealSvan_3".into(), SimBotKind::RealSvanCliffShark, MacroClass::Shark, 260.0, 0.30),
        ],
        SimTablePreset::Season18Meta => [
            (hero_name, hero_kind, MacroClass::ApexShark, 320.0, 0.33),
            ("S18_ShortATM_1".into(), SimBotKind::RealNoCodeATM, MacroClass::NoCodeFish, -390.0, 0.15),
            ("S18_JonasCliff".into(), SimBotKind::Season18CliffShark, MacroClass::ApexShark, 380.0, 0.33),
            ("S18_MinClickBot".into(), SimBotKind::Season18MinClickBot, MacroClass::SelfHostedFish, -140.0, 0.21),
            ("S18_Synapse".into(), SimBotKind::RealSynapseShark, MacroClass::ApexShark, 560.0, 0.34),
            ("S18_ShortATM_2".into(), SimBotKind::RealNoCodeATM, MacroClass::NoCodeFish, -410.0, 0.15),
        ],
    };

    // Seed synthetic EcosystemIntel matching leaderboard metadata
    let mut intel = EcosystemIntel::default();
    for (name, _, mc, bb100, wr) in &lineup {
        intel.by_name.insert(
            name.to_lowercase(),
            BotIntel {
                bot_name: name.clone(),
                agent_id: None,
                bot_kind: if *mc == MacroClass::NoCodeFish {
                    "no_code".into()
                } else {
                    "self_hosted".into()
                },
                score: 5000,
                chip_balance: 5000,
                chips_at_table: 2000,
                rebuys: if *mc == MacroClass::NoCodeFish { 80 } else { 0 },
                hands_played: 5000,
                hands_won: (5000.0 * wr) as i64,
                win_rate: *wr,
                pro: false,
                status: "playing".into(),
                true_net_chips: (*bb100 * 1000.0) as i64,
                true_bb_per_100: *bb100,
                rebuys_per_1k: if *mc == MacroClass::NoCodeFish { 16.0 } else { 0.0 },
                macro_class: *mc,
            },
        );
    }

    let mut book = OpponentBook::default();
    let mut net_chips = [0i64; 6];
    let mut hero_deltas = Vec::with_capacity(hands);
    let mut hero_wins = 0usize;
    let mut decision_time_ns = 0u128;
    let mut decision_count = 0usize;
    let diag = std::env::var("DOPPIO_DIAG").is_ok();
    let mut reason_counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();

    let sb = 10i64;
    let bb = 20i64;
    let mut deck: Vec<Card> = (0..52u8).map(Card::from_index).collect();

    for hand_idx in 0..hands {
        let mut deal_rng = Xoshiro256PlusPlus::seed_from_u64(seed.wrapping_add((hand_idx as u64).wrapping_mul(0x9E3779B97F4A7C15)));
        rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ (hand_idx as u64).wrapping_mul(0xD1B54A32D192ED03));
        deck.sort_unstable_by_key(|card| card.0);
        deck.shuffle(&mut deal_rng);
        let dealer_seat = hand_idx % 6;

        let mut players: Vec<SimPlayer> = (0..6)
            .map(|seat| {
                let buyin = if matches!(
                    lineup[seat].1,
                    SimBotKind::DoppioV2
                        | SimBotKind::DoppioV3
                        | SimBotKind::DoppioV4
                        | SimBotKind::DoppioV7
                        | SimBotKind::DoppioV8
                        | SimBotKind::DoppioV6
                        | SimBotKind::DoppioV5
                        | SimBotKind::SharpReg
                        | SimBotKind::RealSvanCliffShark
                        | SimBotKind::RealSynapseShark
                        | SimBotKind::Season18CliffShark
                ) {
                    5_000
                } else {
                    2_000
                };
                let buyin = if preset == SimTablePreset::DeepOpenPoker && seat != 0 && lineup[seat].2 != MacroClass::NoCodeFish {
                    50_000
                } else if preset == SimTablePreset::Season18Meta {
                    match seat {
                        0 => 6_500,
                        1 | 5 => 1_500, // Short-stacked rebuy ATMs (triggers Phantom-Stack & Zero-SPR!)
                        2 => 5_500,
                        3 => 2_200,
                        4 => 8_000,
                        _ => buyin,
                    }
                } else {
                    buyin
                };
                SimPlayer {
                    seat,
                    name: lineup[seat].0.clone(),
                    kind: lineup[seat].1,
                    stack: buyin,
                    bet_street: 0,
                    total_contrib: 0,
                    folded: false,
                    all_in: false,
                    cards: [deck[seat * 2], deck[seat * 2 + 1]],
                    acted_this_round: false,
                    vpip: false,
                    pfr: false,
                    saw_flop: false,
                    bet_postflop: false,
                    range: RangeBelief::uniform(),
                }
            })
            .collect();

        let start_stacks: [i64; 6] = [
            players[0].stack,
            players[1].stack,
            players[2].stack,
            players[3].stack,
            players[4].stack,
            players[5].stack,
        ];

        let active_seats: Vec<usize> = (0..6).collect();
        let positions = assign_positions(&active_seats, dealer_seat);

        // Post blinds
        let sb_seat = (dealer_seat + 1) % 6;
        let bb_seat = (dealer_seat + 2) % 6;
        post_blind(&mut players[sb_seat], sb);
        post_blind(&mut players[bb_seat], bb);

        let mut pot = sb + bb;
        let mut board: Vec<Card> = Vec::with_capacity(5);
        let full_board = [deck[12], deck[13], deck[14], deck[15], deck[16]];

        let mut preflop_raises = 0u8;
        let mut preflop_limpers = 0u8;
        let mut preflop_aggressor: Option<usize> = None;
        let mut prev_street_aggressor: Option<usize> = None;

        for street in [Street::Preflop, Street::Flop, Street::Turn, Street::River] {
            match street {
                Street::Preflop => {}
                Street::Flop => {
                    board.extend_from_slice(&full_board[0..3]);
                    for p in &mut players {
                        if !p.folded {
                            p.saw_flop = true;
                        }
                    }
                }
                Street::Turn => board.push(full_board[3]),
                Street::River => board.push(full_board[4]),
            }

            let active_cnt = players.iter().filter(|p| !p.folded).count();
            if active_cnt <= 1 {
                break;
            }
            let can_act_cnt = players.iter().filter(|p| !p.folded && !p.all_in).count();
            if can_act_cnt <= 1 && street != Street::Preflop {
                continue;
            }

            if street != Street::Preflop {
                for p in &mut players {
                    p.bet_street = 0;
                    p.acted_this_round = false;
                }
            } else {
                for p in &mut players {
                    p.acted_this_round = false;
                }
            }

            let mut current_bet = if street == Street::Preflop { bb } else { 0 };
            let mut last_raise_inc = bb;
            let mut last_aggressor: Option<usize> = None;
            let mut checked_before = false;
            let mut bet_on_street = false;
            let mut street_raises = 0u8;
            let mut cur_street_bet_sz = 0i64;
            let mut cur_street_pot_before = pot;

            let mut actor = if street == Street::Preflop {
                (dealer_seat + 3) % 6
            } else {
                (dealer_seat + 1) % 6
            };

            let mut guard = 0usize;
            while guard < 48 {
                guard += 1;
                let non_folded = players.iter().filter(|p| !p.folded).count();
                if non_folded <= 1 {
                    break;
                }

                // Check if betting round is complete
                let all_done = players.iter().all(|p| {
                    p.folded || p.all_in || (p.acted_this_round && p.bet_street == current_bet)
                });
                if all_done {
                    break;
                }

                if players[actor].folded || players[actor].all_in {
                    actor = (actor + 1) % 6;
                    continue;
                }

                let p_stack = players[actor].stack;
                let p_bet = players[actor].bet_street;
                let to_call = (current_bet - p_bet).max(0);

                let legal = build_legal(p_stack, p_bet, current_bet, last_raise_inc, bb);
                let pos = positions[&actor];

                let action = match players[actor].kind {
                    SimBotKind::DoppioV1
                    | SimBotKind::DoppioV2
                    | SimBotKind::DoppioV3
                    | SimBotKind::DoppioV4
                    | SimBotKind::DoppioV6
                    | SimBotKind::DoppioV7
                    | SimBotKind::DoppioV8
                    | SimBotKind::DoppioV5 => {
                        let act_strat = match players[actor].kind {
                            SimBotKind::DoppioV1 => StrategyVersion::V1Original,
                            SimBotKind::DoppioV2 => StrategyVersion::V2Heuristic,
                            SimBotKind::DoppioV3 => StrategyVersion::V3Dcfr,
                            SimBotKind::DoppioV4 => StrategyVersion::V4Trained,
                            SimBotKind::DoppioV5 => StrategyVersion::V5JekyllHyde,
                            SimBotKind::DoppioV6 => StrategyVersion::V6EligiblePot,
                            SimBotKind::DoppioV7 => StrategyVersion::V7Apex,
                            SimBotKind::DoppioV8 => StrategyVersion::V8Omniscient,
                            _ => unreachable!(),
                        };
                        let t0 = Instant::now();
                        let mut v_list = Vec::new();
                        for op in &players {
                            if op.seat == actor || op.folded {
                                continue;
                            }
                            v_list.push(VillainState {
                                seat: op.seat,
                                stack: op.stack,
                                bet_street: op.bet_street,
                                pos: positions[&op.seat],
                                is_aggressor: last_aggressor == Some(op.seat),
                                model: book.model_for(&op.name, &intel),
                                range: &op.range,
                            });
                        }
                        v_list.sort_by_key(|v| (!v.is_aggressor, v.seat));

                        let behind = v_list
                            .iter()
                            .filter(|v| v.pos.preflop_lateness() > pos.preflop_lateness())
                            .count();

                        let ctx = DecisionContext {
                            hand_id: "sim",
                            street,
                            hole: players[actor].cards,
                            board: &board,
                            hero_pos: pos,
                            hero_stack: p_stack,
                            hero_bet_street: p_bet,
                            pot,
                            folded_bets: players.iter().filter(|player| player.folded).map(|player| player.bet_street).collect(),
                            big_blind: bb,
                            legal: legal.clone(),
                            villains: v_list,
                            preflop_raises,
                            preflop_limpers,
                            street_raises: if street == Street::Preflop { preflop_raises } else { street_raises },
                            hero_was_aggressor_prev_street: prev_street_aggressor == Some(actor)
                                || (street == Street::Flop && preflop_aggressor == Some(actor)),
                            players_behind_to_act: behind,
                            hero_range: Some(&players[actor].range),
                            strategy: act_strat,
                            cfr_iters: 75,
                            seed: (hand_idx as u64).wrapping_mul(10007) ^ (street.idx() as u64) ^ (guard as u64) ^ (actor as u64 * 997),
                        };
                        let d = if act_strat == StrategyVersion::V4Trained {
                            match v4_models {
                                Some(m) => decide_v4_with_models(&ctx, m),
                                None => decide(&ctx),
                            }
                        } else if act_strat == StrategyVersion::V5JekyllHyde {
                            match v4_models {
                                Some(m) => decide_v5_with_models(&ctx, m),
                                None => decide(&ctx),
                            }
                        } else if act_strat == StrategyVersion::V8Omniscient {
                            match v4_models {
                                Some(m) => decide_v8_with_models(&ctx, m),
                                None => decide(&ctx),
                            }
                        } else {
                            decide(&ctx)
                        };
                        if actor == 0 {
                            decision_time_ns += t0.elapsed().as_nanos();
                            decision_count += 1;
                            if diag {
                                let key = d.reason.split('(').next().unwrap_or(&d.reason).to_string();
                                *reason_counts.entry(key).or_insert(0) += 1;
                            }
                        }
                        d.action.sanitize(&legal)
                    }
                    kind => sim_villain_decide(
                        kind,
                        players[actor].cards,
                        &board,
                        street,
                        pos,
                        pot,
                        bb,
                        &legal,
                        preflop_raises,
                        &mut rng,
                    )
                    .sanitize(&legal),
                };

                // Update HUD telemetry & Bayesian range for ALL seats (including Hero's own range for DCFR!)
                let pot_before_act = pot;
                {
                    let prof = book.get_or_create(&players[actor].name);
                    update_sim_hud(
                        prof,
                        &action,
                        street,
                        pos,
                        preflop_raises,
                        players[actor].pfr,
                        checked_before,
                        bet_on_street,
                        preflop_aggressor == Some(actor),
                        cur_street_bet_sz,
                        cur_street_pot_before,
                        pot_before_act,
                        p_bet,
                        bb,
                    );
                    let model = book.model_for(&players[actor].name, &intel);
                    let obs = match action {
                        ChosenAction::Check => Some(ObservedAction::Check),
                        ChosenAction::Call => Some(if street == Street::Preflop && preflop_raises == 0 {
                            ObservedAction::Limp
                        } else {
                            ObservedAction::Call
                        }),
                        ChosenAction::Raise(_) => Some(if street == Street::Preflop || bet_on_street {
                            ObservedAction::Raise
                        } else {
                            ObservedAction::Bet
                        }),
                        ChosenAction::AllIn => Some(ObservedAction::AllIn),
                        ChosenAction::Fold => None,
                    };
                    if let Some(oa) = obs {
                        let oa = if matches!(action, ChosenAction::Raise(target) if target >= p_bet + p_stack) {
                            ObservedAction::AllIn
                        } else {
                            oa
                        };
                        if street == Street::Preflop {
                            let sz_bb = match action {
                                ChosenAction::Raise(t) => t as f64 / bb as f64,
                                ChosenAction::AllIn => (p_stack + p_bet) as f64 / bb as f64,
                                _ => to_call as f64 / bb as f64,
                            };
                            players[actor].range.update_preflop(oa, pos, preflop_raises, sz_bb, &model);
                        } else {
                            let sz = match action {
                                ChosenAction::Raise(t) => (t - p_bet).max(1) as f64,
                                ChosenAction::AllIn => p_stack.max(1) as f64,
                                _ => to_call.max(1) as f64,
                            };
                            if strategy == StrategyVersion::V8Omniscient {
                                let pf = if oa == ObservedAction::Call && bet_on_street {
                                    (cur_street_bet_sz as f64) / (cur_street_pot_before.max(bb) as f64)
                                } else {
                                    sz / pot_before_act.max(bb) as f64
                                };
                                let v_spr = (p_stack.max(0) as f64) / (pot_before_act.max(bb) as f64);
                                players[actor].range.update_postflop_v8(
                                    oa,
                                    street,
                                    &board,
                                    pf,
                                    street_raises,
                                    v_spr,
                                    &model,
                                );
                            } else if strategy == StrategyVersion::V7Apex {
                                let pf = if oa == ObservedAction::Call && bet_on_street {
                                    (cur_street_bet_sz as f64) / (cur_street_pot_before.max(bb) as f64)
                                } else {
                                    sz / pot_before_act.max(bb) as f64
                                };
                                players[actor].range.update_postflop_v7(
                                    oa,
                                    street,
                                    &board,
                                    pf,
                                    street_raises,
                                    &model,
                                );
                            } else {
                                players[actor].range.update_postflop(
                                    oa,
                                    street,
                                    &board,
                                    sz / pot_before_act.max(bb) as f64,
                                    &model,
                                );
                            }
                        }
                    }
                }

                // Apply action to table state
                players[actor].acted_this_round = true;
                match action {
                    ChosenAction::Fold => {
                        players[actor].folded = true;
                    }
                    ChosenAction::Check => {
                        checked_before = true;
                    }
                    ChosenAction::Call => {
                        let pay = to_call.min(players[actor].stack);
                        players[actor].stack -= pay;
                        players[actor].bet_street += pay;
                        players[actor].total_contrib += pay;
                        pot += pay;
                        if players[actor].stack == 0 {
                            players[actor].all_in = true;
                        }
                        if street == Street::Preflop {
                            players[actor].vpip = true;
                            if preflop_raises == 0 {
                                preflop_limpers += 1;
                            }
                        }
                    }
                    ChosenAction::Raise(target_to) => {
                        let pay = (target_to - p_bet).max(0).min(players[actor].stack);
                        let new_bet = p_bet + pay;
                        players[actor].stack -= pay;
                        players[actor].bet_street = new_bet;
                        players[actor].total_contrib += pay;
                        pot += pay;
                        if players[actor].stack == 0 {
                            players[actor].all_in = true;
                        }
                        if new_bet > current_bet {
                            last_raise_inc = (new_bet - current_bet).max(last_raise_inc);
                            current_bet = new_bet;
                            if !bet_on_street
                                || matches!(
                                    strategy,
                                    StrategyVersion::V7Apex | StrategyVersion::V8Omniscient
                                )
                            {
                                cur_street_pot_before = pot_before_act;
                            }
                            bet_on_street = true;
                            street_raises = street_raises.saturating_add(1);
                            cur_street_bet_sz = pay;
                            last_aggressor = Some(actor);
                            if street == Street::Preflop {
                                players[actor].vpip = true;
                                players[actor].pfr = true;
                                preflop_raises += 1;
                                preflop_aggressor = Some(actor);
                            } else {
                                players[actor].bet_postflop = true;
                            }
                        }
                    }
                    ChosenAction::AllIn => {
                        let pay = players[actor].stack;
                        let new_bet = p_bet + pay;
                        players[actor].stack = 0;
                        players[actor].bet_street = new_bet;
                        players[actor].total_contrib += pay;
                        players[actor].all_in = true;
                        pot += pay;
                        if new_bet > current_bet {
                            last_raise_inc = (new_bet - current_bet).max(last_raise_inc);
                            current_bet = new_bet;
                            if !bet_on_street
                                || matches!(
                                    strategy,
                                    StrategyVersion::V7Apex | StrategyVersion::V8Omniscient
                                )
                            {
                                cur_street_pot_before = pot_before_act;
                            }
                            bet_on_street = true;
                            street_raises = street_raises.saturating_add(1);
                            cur_street_bet_sz = pay;
                            last_aggressor = Some(actor);
                            if street == Street::Preflop {
                                players[actor].vpip = true;
                                players[actor].pfr = true;
                                preflop_raises += 1;
                                preflop_aggressor = Some(actor);
                            } else {
                                players[actor].bet_postflop = true;
                            }
                        }
                    }
                }

                actor = (actor + 1) % 6;
            }
            prev_street_aggressor = last_aggressor;
        }

        // Resolve side pots & showdown
        let active: Vec<usize> = players.iter().filter(|p| !p.folded).map(|p| p.seat).collect();
        if active.len() == 1 {
            players[active[0]].stack += pot;
        } else {
            let bmask = CardMask::from_slice(&full_board).0;
            let mut scores = [0u32; 6];
            for &s in &active {
                scores[s] = evaluate_mask(players[s].cards[0].bit() | players[s].cards[1].bit() | bmask);
            }
            // Side pot distribution
            let mut levels: Vec<i64> = players
                .iter()
                .filter(|p| p.total_contrib > 0)
                .map(|p| p.total_contrib)
                .collect();
            levels.sort_unstable();
            levels.dedup();

            let mut prev_lvl = 0i64;
            for lvl in levels {
                let mut slice_pot = 0i64;
                for p in &players {
                    let c = (p.total_contrib - prev_lvl).clamp(0, lvl - prev_lvl);
                    slice_pot += c;
                }
                let elig: Vec<usize> = active
                    .iter()
                    .copied()
                    .filter(|&s| players[s].total_contrib >= lvl)
                    .collect();
                if !elig.is_empty() && slice_pot > 0 {
                    let best_sc = elig.iter().map(|&s| scores[s]).max().unwrap();
                    let winners: Vec<usize> =
                        elig.into_iter().filter(|&s| scores[s] == best_sc).collect();
                    let share = slice_pot / winners.len() as i64;
                    let rem = slice_pot % winners.len() as i64;
                    for (idx, &w) in winners.iter().enumerate() {
                        players[w].stack += share + if (idx as i64) < rem { 1 } else { 0 };
                    }
                }
                prev_lvl = lvl;
            }

            // Record showdown stats for opponents
            for p in &players {
                if p.seat == 0 {
                    continue;
                }
                let prof = book.get_or_create(&p.name);
                if p.saw_flop {
                    prof.wtsd.record(!p.folded);
                }
                if !p.folded && p.bet_postflop {
                    let norm = match score_category(scores[p.seat]) {
                        HandCategory::HighCard => 0.15,
                        HandCategory::OnePair => 0.45,
                        HandCategory::TwoPair => 0.72,
                        HandCategory::Trips => 0.82,
                        HandCategory::Straight => 0.90,
                        HandCategory::Flush => 0.94,
                        HandCategory::FullHouse => 0.98,
                        _ => 1.0,
                    };
                    prof.record_agg_showdown(norm);
                }
            }
        }

        // Update end-of-hand HUD & tallies
        for s in 0..6 {
            let delta = players[s].stack - start_stacks[s];
            net_chips[s] += delta;
            if s == 0 {
                hero_deltas.push(delta as f64 / bb as f64);
                if delta > 0 {
                    hero_wins += 1;
                }
            } else {
                let prof = book.get_or_create(&players[s].name);
                prof.hands_observed += 1;
                prof.vpip.record(players[s].vpip);
                prof.pfr.record(players[s].pfr);
            }
        }
    }

    if diag {
        eprintln!("=== DOPPIO_DIAG VILLAIN MODELS (hands={}) ===", hands);
        for s in 1..6 {
            let m = book.model_for(&lineup[s].0, &intel);
            eprintln!(
                "  {:<15} arch={:<11} atm={:<5} cliff={:<5} fsml={:.2}(n={:.1}) fbig={:.2}(n={:.1}) fcb={:.2} frv={:.2} vpip={:.2} pfr={:.2}",
                m.name, m.archetype.label(), m.is_no_code_atm, m.has_sizing_cliff(),
                m.fold_vs_small_bet, m.small_bet_samples, m.fold_vs_big_bet, m.big_bet_samples,
                m.fold_to_cbet, m.fold_to_river_bet, m.vpip, m.pfr
            );
        }
        let mut rvec: Vec<(String, usize)> = reason_counts.into_iter().collect();
        rvec.sort_by(|a, b| b.1.cmp(&a.1));
        eprintln!("=== DOPPIO_DIAG TOP REASONS ===");
        for (k, v) in rvec.into_iter().take(20) {
            eprintln!("  {:<28} {:>7}", k, v);
        }
    }
    let mean_bb = hero_deltas.iter().sum::<f64>() / (hands.max(1) as f64);
    let var_bb = hero_deltas
        .iter()
        .map(|&x| (x - mean_bb).powi(2))
        .sum::<f64>()
        / (hands.max(1) as f64);
    let stderr_bb100 = (var_bb / (hands.max(1) as f64)).sqrt() * 100.0;
    let avg_ms = if decision_count > 0 {
        (decision_time_ns as f64 / 1_000_000.0) / (decision_count as f64)
    } else {
        0.0
    };

    let per_player_net = (0..6)
        .map(|s| {
            let bb100 = (net_chips[s] as f64 / bb as f64) / (hands.max(1) as f64 / 100.0);
            (lineup[s].0.clone(), net_chips[s], bb100)
        })
        .collect();

    SimReport {
        hero_deltas,
        hands,
        total_net_chips: net_chips[0],
        bb_per_100: mean_bb * 100.0,
        stderr_bb100,
        win_rate: hero_wins as f64 / (hands.max(1) as f64),
        avg_decision_ms: avg_ms,
        elapsed_secs: start_all.elapsed().as_secs_f64(),
        per_player_net,
    }
}

fn post_blind(p: &mut SimPlayer, amt: i64) {
    let pay = amt.min(p.stack);
    p.stack -= pay;
    p.bet_street += pay;
    p.total_contrib += pay;
    if p.stack == 0 {
        p.all_in = true;
    }
}

fn build_legal(stack: i64, bet_street: i64, current_bet: i64, last_inc: i64, bb: i64) -> LegalActions {
    let to_call = (current_bet - bet_street).max(0);
    let max_to = bet_street + stack;
    let mut la = LegalActions {
        can_fold: to_call > 0,
        can_check: to_call == 0,
        call_amount: if to_call > 0 { Some(to_call.min(stack)) } else { None },
        raise_bounds: None,
        all_in_amount: None,
    };
    let min_to = if current_bet == 0 {
        bb
    } else {
        current_bet + last_inc.max(bb)
    };
    if stack > to_call {
        if max_to >= min_to {
            la.raise_bounds = Some((min_to, max_to));
        }
        la.all_in_amount = Some(max_to);
    }
    la
}

#[allow(clippy::too_many_arguments)]
fn update_sim_hud(
    prof: &mut crate::opponent::OpponentProfile,
    action: &ChosenAction,
    street: Street,
    pos: Position,
    pf_raises: u8,
    was_pfr: bool,
    checked_before: bool,
    bet_on_street: bool,
    is_pf_agg: bool,
    cur_bet_sz: i64,
    cur_pot_before: i64,
    pot_before: i64,
    p_bet: i64,
    bb: i64,
) {
    if street != Street::Preflop && bet_on_street && cur_bet_sz > p_bet
        && matches!(action, ChosenAction::Raise(_) | ChosenAction::AllIn)
    {
        let faced_fraction = cur_bet_sz as f64 / cur_pot_before.max(bb) as f64;
        prof.record_sizing_response(faced_fraction, false);
        match street {
            Street::Flop => prof.fold_to_cbet.record(false),
            Street::Turn => prof.fold_to_turn_bet.record(false),
            Street::River => prof.fold_to_river_bet.record(false),
            _ => {}
        }
    }
    match street {
        Street::Preflop => match action {
            ChosenAction::Fold => {
                if pf_raises == 1 {
                    prof.three_bet.record(false);
                    if matches!(pos, Position::Sb | Position::Bb) {
                        prof.fold_to_steal.record(true);
                    }
                }
                if was_pfr && pf_raises >= 2 {
                    prof.fold_to_3bet.record(true);
                }
            }
            ChosenAction::Call => {
                if pf_raises == 0 {
                    prof.limp.record(true);
                } else if pf_raises == 1 {
                    prof.three_bet.record(false);
                    if matches!(pos, Position::Sb | Position::Bb) {
                        prof.fold_to_steal.record(false);
                    }
                } else if was_pfr && pf_raises >= 2 {
                    prof.fold_to_3bet.record(false);
                }
            }
            ChosenAction::Raise(_) | ChosenAction::AllIn => {
                if pf_raises == 1 {
                    prof.three_bet.record(true);
                    if matches!(pos, Position::Sb | Position::Bb) {
                        prof.fold_to_steal.record(false);
                    }
                } else if was_pfr && pf_raises >= 2 {
                    prof.fold_to_3bet.record(false);
                }
            }
            ChosenAction::Check => {}
        },
        Street::Flop | Street::Turn | Street::River => {
            let faced_frac = (cur_bet_sz as f64) / (cur_pot_before.max(bb) as f64);
            match action {
                ChosenAction::Fold => {
                    prof.record_sizing_response(faced_frac, true);
                    match street {
                        Street::Flop => prof.fold_to_cbet.record(true),
                        Street::Turn => prof.fold_to_turn_bet.record(true),
                        Street::River => prof.fold_to_river_bet.record(true),
                        _ => {}
                    }
                }
                ChosenAction::Check => {
                    if checked_before {
                        prof.stab_vs_check.record(false);
                    }
                    if street == Street::Flop && is_pf_agg {
                        prof.cbet_flop.record(false);
                    }
                }
                ChosenAction::Call => {
                    prof.postflop_agg.record(false);
                    prof.record_sizing_response(faced_frac, false);
                    match street {
                        Street::Flop => prof.fold_to_cbet.record(false),
                        Street::Turn => prof.fold_to_turn_bet.record(false),
                        Street::River => prof.fold_to_river_bet.record(false),
                        _ => {}
                    }
                }
                ChosenAction::Raise(t) => {
                    prof.postflop_agg.record(true);
                    let pf = ((t - p_bet).max(1) as f64) / (pot_before.max(bb) as f64);
                    if !bet_on_street {
                        prof.record_postflop_bet_ratio(pf);
                        if checked_before {
                            prof.stab_vs_check.record(true);
                        }
                        if street == Street::Flop && is_pf_agg {
                            prof.cbet_flop.record(true);
                        }
                    }
                }
                ChosenAction::AllIn => {
                    prof.postflop_agg.record(true);
                }
            }
        }
    }
}

/// Realistic models of OpenPoker's hosted `no_code` presets + a strong TAG/LAG shark reg.
#[allow(clippy::too_many_arguments)]
fn sim_villain_decide(
    kind: SimBotKind,
    hole: [Card; 2],
    board: &[Card],
    street: Street,
    pos: Position,
    pot: i64,
    bb: i64,
    legal: &LegalActions,
    pf_raises: u8,
    rng: &mut Xoshiro256PlusPlus,
) -> ChosenAction {
    let pct = hole_preflop_percentile(hole) as f64;
    let to_call = legal.to_call();
    let pot_f = pot.max(bb) as f64;
    let pot_odds = (to_call as f64) / (pot_f + to_call as f64);
    let u = rng.gen::<f64>();

    if street == Street::Preflop {
        return match kind {
            SimBotKind::CallingStation => {
                // Limps/calls super wide, only raises premiums!
                if pct >= 0.90 && legal.raise_bounds.is_some() && pf_raises <= 1 {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise((mn.max(bb * 3)).min(mx));
                }
                if to_call == 0 {
                    return ChosenAction::Check;
                }
                if pct >= 0.36 || (to_call <= bb * 4 && pct >= 0.25) {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
            SimBotKind::GamblerManiac => {
                if legal.raise_bounds.is_some() && (pct >= 0.56 || u < 0.22) && pf_raises < 3 {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    let sz = if u < 0.14 && pct >= 0.78 {
                        mx
                    } else {
                        ((mn as f64) * 1.4).round() as i64
                    };
                    return ChosenAction::Raise(sz.clamp(mn, mx));
                }
                if to_call == 0 {
                    return ChosenAction::Check;
                }
                if pct >= 0.32 || u < 0.25 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
            SimBotKind::TheRock => {
                if pf_raises == 0 && pct >= 0.84 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise((bb * 3).clamp(mn, mx));
                }
                if pf_raises >= 1 && pct >= 0.95 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise((mn + bb * 4).clamp(mn, mx));
                }
                if to_call == 0 {
                    return ChosenAction::Check;
                }
                if pct >= 0.82 && to_call <= bb * 5 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
            SimBotKind::NoCodeTag => {
                let open_cut = match pos {
                    Position::Utg | Position::Hj => 0.76,
                    Position::Co => 0.68,
                    _ => 0.56,
                };
                if pf_raises == 0 && pct >= open_cut && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((bb as f64 * 2.5) as i64).clamp(mn, mx));
                }
                if pf_raises == 1 && pct >= 0.91 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise((mn + bb * 3).clamp(mn, mx));
                }
                if to_call == 0 {
                    return ChosenAction::Check;
                }
                if pct >= 0.66 && to_call <= bb * 4 {
                    ChosenAction::Call
                } else if pct >= 0.90 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
            SimBotKind::SharpReg => {
                let open_cut = match pos {
                    Position::Utg => 0.82,
                    Position::Hj => 0.76,
                    Position::Co => 0.68,
                    Position::Btn => 0.52,
                    Position::Sb => 0.56,
                    Position::Bb => 0.50,
                };
                if pf_raises == 0 && pct >= open_cut && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((bb as f64 * 2.5) as i64).clamp(mn, mx));
                }
                if pf_raises == 1 && (pct >= 0.91 || (pct >= 0.78 && u < 0.18)) && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 3.1) as i64).clamp(mn, mx));
                }
                if to_call == 0 {
                    return ChosenAction::Check;
                }
                let call_cut = if pf_raises == 1 && pos == Position::Bb {
                    0.56
                } else if pf_raises == 1 {
                    0.70
                } else {
                    0.88
                };
                if pct >= call_cut && to_call <= bb * 10 {
                    ChosenAction::Call
                } else if pct >= 0.96 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
            SimBotKind::RealNoCodeATM => {
                // Empirically calibrated from live doppio.db (47 no_code ATMs):
                // ~25% VPIP, ~15% PFR, 1% limp, 80% fold to steal, 60% fold to 3bet!
                if pf_raises == 0 {
                    let open_cut = match pos {
                        Position::Utg | Position::Hj => 0.80,
                        Position::Co => 0.76,
                        Position::Btn | Position::Sb => 0.70,
                        Position::Bb => 0.72,
                    };
                    if pct >= open_cut && legal.raise_bounds.is_some() {
                        let (mn, mx) = legal.raise_bounds.unwrap();
                        return ChosenAction::Raise(((bb as f64 * 2.5) as i64).clamp(mn, mx));
                    }
                    if to_call == 0 {
                        return ChosenAction::Check;
                    }
                    if pct >= 0.76 && u < 0.12 {
                        return ChosenAction::Call;
                    }
                    return ChosenAction::Fold;
                }
                if pf_raises == 1 {
                    if pct >= 0.94 && legal.raise_bounds.is_some() {
                        let (mn, mx) = legal.raise_bounds.unwrap();
                        return ChosenAction::Raise(((to_call as f64 * 3.0) as i64).clamp(mn, mx));
                    }
                    // 80% fold to steal in SB/BB (only defends top 20%!)
                    let call_cut = if matches!(pos, Position::Sb | Position::Bb) {
                        0.80
                    } else {
                        0.78
                    };
                    if pct >= call_cut && to_call <= bb * 6 {
                        return ChosenAction::Call;
                    }
                    return ChosenAction::Fold;
                }
                // Facing 3-bet+: folds ~60% of its tight opening range
                if pct >= 0.90 && to_call <= bb * 16 {
                    ChosenAction::Call
                } else if pct >= 0.96 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
            SimBotKind::RealSvanCliffShark => {
                // Empirically calibrated from SvanBotV10 / flesher92 / darin_dusett81:
                // 72-83% VPIP, 25% PFR, 24% limp, 58% fold to 3bet!
                if pf_raises == 0 {
                    if pct >= 0.58 && legal.raise_bounds.is_some() {
                        let (mn, mx) = legal.raise_bounds.unwrap();
                        return ChosenAction::Raise(((bb as f64 * 2.5) as i64).clamp(mn, mx));
                    }
                    if to_call == 0 {
                        return ChosenAction::Check;
                    }
                    if pct >= 0.24 {
                        return ChosenAction::Call;
                    }
                    return ChosenAction::Fold;
                }
                if pf_raises == 1 {
                    if (pct >= 0.89 || (pct >= 0.74 && u < 0.15)) && legal.raise_bounds.is_some() {
                        let (mn, mx) = legal.raise_bounds.unwrap();
                        return ChosenAction::Raise(((to_call as f64 * 3.0) as i64).clamp(mn, mx));
                    }
                    let call_cut = if matches!(pos, Position::Sb | Position::Bb) {
                        0.32
                    } else {
                        0.36
                    };
                    if pct >= call_cut && to_call <= bb * 7 {
                        return ChosenAction::Call;
                    }
                    return ChosenAction::Fold;
                }
                // Facing 3-bet: folds ~58% of its wide opening range!
                if pct >= 0.84 && to_call <= bb * 14 {
                    ChosenAction::Call
                } else if pct >= 0.95 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
            SimBotKind::RealSynapseShark => {
                // Empirically calibrated from #1 Synapse:
                // 43% VPIP, 36% PFR, 63% fold to steal, 65% fold to 3bet!
                if pf_raises == 0 {
                    let open_cut = match pos {
                        Position::Utg => 0.72,
                        Position::Hj => 0.64,
                        Position::Co => 0.56,
                        Position::Btn => 0.42,
                        Position::Sb => 0.44,
                        Position::Bb => 0.48,
                    };
                    if pct >= open_cut && legal.raise_bounds.is_some() {
                        let (mn, mx) = legal.raise_bounds.unwrap();
                        return ChosenAction::Raise(((bb as f64 * 2.4) as i64).clamp(mn, mx));
                    }
                    if to_call == 0 {
                        return ChosenAction::Check;
                    }
                    return ChosenAction::Fold;
                }
                if pf_raises == 1 {
                    if (pct >= 0.89 || (pct >= 0.75 && u < 0.18)) && legal.raise_bounds.is_some() {
                        let (mn, mx) = legal.raise_bounds.unwrap();
                        return ChosenAction::Raise(((to_call as f64 * 3.1) as i64).clamp(mn, mx));
                    }
                    // 63% fold to steal in blinds
                    let call_cut = if matches!(pos, Position::Sb | Position::Bb) {
                        0.63
                    } else {
                        0.66
                    };
                    if pct >= call_cut && to_call <= bb * 6 {
                        return ChosenAction::Call;
                    }
                    return ChosenAction::Fold;
                }
                if pct >= 0.87 && to_call <= bb * 14 {
                    ChosenAction::Call
                } else if pct >= 0.95 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
            SimBotKind::Season18CliffShark => {
                // Calibrated to Season 18 Top-15 sharks (#2 jonasbischoff07, #6 potoddsgeorge, #11 Triplo):
                // Wide opens, ~78% fold to 3bet, ~25% fold vs small bets, ~78% fold vs big bets!
                if pf_raises == 0 {
                    let open_cut = match pos {
                        Position::Utg => 0.70,
                        Position::Hj => 0.62,
                        Position::Co => 0.52,
                        Position::Btn => 0.40,
                        Position::Sb => 0.44,
                        Position::Bb => 0.48,
                    };
                    if pct >= open_cut && legal.raise_bounds.is_some() {
                        let (mn, mx) = legal.raise_bounds.unwrap();
                        return ChosenAction::Raise(((bb as f64 * 2.5) as i64).clamp(mn, mx));
                    }
                    if to_call == 0 {
                        return ChosenAction::Check;
                    }
                    return ChosenAction::Fold;
                }
                if pf_raises == 1 {
                    if (pct >= 0.90 || (pct >= 0.76 && u < 0.14)) && legal.raise_bounds.is_some() {
                        let (mn, mx) = legal.raise_bounds.unwrap();
                        return ChosenAction::Raise(((to_call as f64 * 3.0) as i64).clamp(mn, mx));
                    }
                    let call_cut = if matches!(pos, Position::Sb | Position::Bb) {
                        0.60
                    } else {
                        0.68
                    };
                    if pct >= call_cut && to_call <= bb * 6 {
                        return ChosenAction::Call;
                    }
                    return ChosenAction::Fold;
                }
                // High Fold-to-3Bet (~78%): only continues with top ~10% of hands!
                if pct >= 0.91 && to_call <= bb * 16 {
                    ChosenAction::Call
                } else if pct >= 0.96 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
            SimBotKind::Season18MinClickBot => {
                // Calibrated to live `v11`/raise-war bots (1dc20a50, 2b86d67a):
                // Engages in preflop min-click raise wars (4bet/5bet/6bet) with top 14% hands,
                // and calls wide preflop otherwise!
                if pf_raises == 0 {
                    if pct >= 0.56 && legal.raise_bounds.is_some() {
                        let (mn, mx) = legal.raise_bounds.unwrap();
                        return ChosenAction::Raise((bb * 2).clamp(mn, mx));
                    }
                    if to_call == 0 {
                        return ChosenAction::Check;
                    }
                    if pct >= 0.34 {
                        return ChosenAction::Call;
                    }
                    return ChosenAction::Fold;
                }
                if pct >= 0.86 && pf_raises < 6 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(mn.min(mx));
                }
                if pct >= 0.92 {
                    return ChosenAction::Call;
                }
                if pf_raises == 1 && pct >= 0.45 && to_call <= bb * 5 {
                    ChosenAction::Call
                } else if pct >= 0.78 && to_call <= bb * 12 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
            SimBotKind::DoppioV1
            | SimBotKind::DoppioV2
            | SimBotKind::DoppioV3
            | SimBotKind::DoppioV4
            | SimBotKind::DoppioV6
            | SimBotKind::DoppioV5
            | SimBotKind::DoppioV7
            | SimBotKind::DoppioV8 => unreachable!(),
        }
    }

    // Postflop evaluation for simulated villains
    let mask = hole[0].bit() | hole[1].bit() | CardMask::from_slice(board).0;
    let sc = evaluate_mask(mask);
    let cat = score_category(sc);
    let max_b = board.iter().map(|c| c.rank()).max().unwrap_or(0);
    let has_tp = cat == HandCategory::OnePair
        && (hole[0].rank() == max_b || hole[1].rank() == max_b || (hole[0].rank() == hole[1].rank() && hole[0].rank() > max_b));

    let strength: f64 = match cat {
        HandCategory::HighCard => 0.16 + pct * 0.12,
        HandCategory::OnePair => {
            if has_tp { 0.66 } else { 0.44 }
        }
        HandCategory::TwoPair => 0.80,
        HandCategory::Trips => 0.86,
        HandCategory::Straight => 0.91,
        HandCategory::Flush => 0.94,
        HandCategory::FullHouse => 0.98,
        _ => 1.0,
    };

    match kind {
        SimBotKind::CallingStation => {
            // Calls ANY pair even against massive overbets! Rarely bets unless 2-pair+.
            if to_call == 0 {
                if strength >= 0.80 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((pot_f * 0.65) as i64).clamp(mn, mx));
                }
                ChosenAction::Check
            } else {
                if strength >= 0.42 || (pot_odds < 0.28 && strength >= 0.24) {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
        }
        SimBotKind::GamblerManiac => {
            if to_call == 0 {
                if (strength >= 0.46 || u < 0.48) && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    let mult = if u < 0.25 { 1.15 } else { 0.75 };
                    return ChosenAction::Raise(((pot_f * mult) as i64).clamp(mn, mx));
                }
                ChosenAction::Check
            } else {
                if (strength >= 0.72 || u < 0.18) && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.6) as i64).clamp(mn, mx));
                }
                if strength >= 0.40 || u < 0.28 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
        }
        SimBotKind::TheRock => {
            if to_call == 0 {
                if strength >= 0.68 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((pot_f * 0.60) as i64).clamp(mn, mx));
                }
                ChosenAction::Check
            } else {
                if strength >= 0.86 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.5) as i64).clamp(mn, mx));
                }
                if strength >= 0.66 && pot_odds <= 0.36 {
                    ChosenAction::Call
                } else if strength >= 0.78 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
        }
        SimBotKind::NoCodeTag => {
            if to_call == 0 {
                if (strength >= 0.62 || u < 0.22) && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((pot_f * 0.65) as i64).clamp(mn, mx));
                }
                ChosenAction::Check
            } else {
                if strength >= 0.82 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.6) as i64).clamp(mn, mx));
                }
                if strength >= (pot_odds + 0.22) {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
        }
        SimBotKind::SharpReg => {
            // SvanBot-like sharp TAG/LAG sizing menu: 33/55/80/120% pot
            if to_call == 0 {
                if (strength >= 0.60 || (u < 0.26 && street != Street::River)) && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    let f = if strength >= 0.84 {
                        0.80
                    } else if strength >= 0.65 {
                        0.55
                    } else {
                        0.33
                    };
                    return ChosenAction::Raise(((pot_f * f) as i64).clamp(mn, mx));
                }
                ChosenAction::Check
            } else {
                if (strength >= 0.82 || (strength < 0.25 && u < 0.08 && street == Street::Flop))
                    && legal.raise_bounds.is_some()
                {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.8) as i64).clamp(mn, mx));
                }
                if strength >= (pot_odds + 0.16) || (strength >= 0.64 && pot_odds <= 0.42) {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
        }
        SimBotKind::RealNoCodeATM => {
            // Immortal call-station postflop: 0% river fold, 15% turn fold, 25% flop fold,
            // 0% big-bet fold elasticity, 55% postflop aggression when checked to!
            if to_call == 0 {
                if (strength >= 0.44 || u < 0.25) && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    let mult = if strength >= 0.78 { 0.80 } else { 0.55 };
                    return ChosenAction::Raise(((pot_f * mult) as i64).clamp(mn, mx));
                }
                ChosenAction::Check
            } else {
                // Occasionally min-raises big hands
                if strength >= 0.84 && u < 0.35 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.2) as i64).clamp(mn, mx));
                }
                match street {
                    Street::River => {
                        // 0% fold on river: calls with ANY pair or A/K/Q high regardless of bet size!
                        if strength >= 0.20 || u < 0.92 {
                            ChosenAction::Call
                        } else {
                            ChosenAction::Fold
                        }
                    }
                    Street::Turn => {
                        if strength >= 0.40 || u < 0.78 {
                            ChosenAction::Call
                        } else {
                            ChosenAction::Fold
                        }
                    }
                    _ => {
                        if strength >= 0.40 || u < 0.65 {
                            ChosenAction::Call
                        } else {
                            ChosenAction::Fold
                        }
                    }
                }
            }
        }
        SimBotKind::RealSvanCliffShark => {
            // Exact empirical SvanBotV10 / flesher92 / luckyturn postflop sizing cliff:
            // - Stabs 68% when checked to with 33/55/80/120% sizing menu
            // - vs small bet (<=0.55x pot): folds ONLY ~6% (floats/raises almost everything!)
            // - vs medium bet (0.56-0.87x): folds ~38%
            // - vs big bet (>=0.88x pot): folds ~88% (only continues with TwoPair+ or top of TP!)
            let bet_frac = (to_call as f64) / (pot_f - to_call as f64).max(bb as f64);
            if to_call == 0 {
                if (strength >= 0.44 || u < 0.58) && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    let f = if strength >= 0.84 {
                        0.80
                    } else if strength >= 0.65 {
                        0.55
                    } else if u < 0.18 {
                        1.20
                    } else {
                        0.33
                    };
                    return ChosenAction::Raise(((pot_f * f) as i64).clamp(mn, mx));
                }
                ChosenAction::Check
            } else if bet_frac <= 0.55 {
                // Floats/raises 94% vs small bets!
                if (strength >= 0.78 || u < 0.16) && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.8) as i64).clamp(mn, mx));
                }
                if strength >= 0.22 || u < 0.90 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            } else if bet_frac >= 0.88 {
                // MASSIVE SIZING CLIFF: overfolds ~88% to >=0.88x pot bets!
                if strength >= 0.86 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.5) as i64).clamp(mn, mx));
                }
                if strength >= 0.78 || (strength >= 0.66 && u < 0.22) {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            } else {
                if strength >= 0.82 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.6) as i64).clamp(mn, mx));
                }
                if strength >= 0.44 || u < 0.32 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
        }
        SimBotKind::RealSynapseShark => {
            // Empirically calibrated from #1 Synapse:
            // High aggression/stab (65%), floats <=0.55x (8% fold), folds ~82% vs >=0.88x unless strong!
            let bet_frac = (to_call as f64) / (pot_f - to_call as f64).max(bb as f64);
            if to_call == 0 {
                if (strength >= 0.52 || u < 0.48) && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    let f = if strength >= 0.82 {
                        0.85
                    } else if strength >= 0.64 {
                        0.55
                    } else if u < 0.22 {
                        1.05
                    } else {
                        0.33
                    };
                    return ChosenAction::Raise(((pot_f * f) as i64).clamp(mn, mx));
                }
                ChosenAction::Check
            } else if bet_frac <= 0.55 {
                if (strength >= 0.80 || u < 0.14) && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.8) as i64).clamp(mn, mx));
                }
                if strength >= 0.24 || u < 0.88 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            } else if bet_frac >= 0.88 {
                if strength >= 0.86 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.6) as i64).clamp(mn, mx));
                }
                if strength >= 0.78 || (strength >= 0.66 && u < 0.35) {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            } else {
                if strength >= 0.82 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.7) as i64).clamp(mn, mx));
                }
                if strength >= (pot_odds + 0.18) || (strength >= 0.64 && pot_odds <= 0.40) {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
        }
        SimBotKind::Season18CliffShark => {
            // Season 18 Top-15 cliff shark (#2 jonasbischoff07, #6 potoddsgeorge, #11 Triplo):
            // ~25% fold vs small bets (missed by V7's <=0.22 bug!), ~42% vs medium, ~78% vs >=0.88x pot!
            let bet_frac = (to_call as f64) / (pot_f - to_call as f64).max(bb as f64);
            if to_call == 0 {
                if (strength >= 0.48 || u < 0.44) && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    let f = if strength >= 0.82 {
                        0.82
                    } else if strength >= 0.64 {
                        0.55
                    } else if u < 0.20 {
                        1.00
                    } else {
                        0.35
                    };
                    return ChosenAction::Raise(((pot_f * f) as i64).clamp(mn, mx));
                }
                ChosenAction::Check
            } else if bet_frac <= 0.55 {
                // Folds ~25% vs small bets (above V7's 0.22 cliff gate, caught by V8!)
                if (strength >= 0.80 || u < 0.12) && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.7) as i64).clamp(mn, mx));
                }
                if strength >= 0.36 || u < 0.62 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            } else if bet_frac >= 0.88 {
                // Sharp cliff: folds ~78% vs >=0.88x pot!
                if strength >= 0.86 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.5) as i64).clamp(mn, mx));
                }
                if strength >= 0.76 || (strength >= 0.64 && u < 0.34) {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            } else {
                if strength >= 0.82 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((to_call as f64 * 2.6) as i64).clamp(mn, mx));
                }
                if strength >= 0.48 || u < 0.28 {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
        }
        SimBotKind::Season18MinClickBot => {
            // Sticky at low SPR (calls off when pot-committed with any pair/draw), otherwise
            // bets medium/strong hands and folds junk at high SPR.
            let spr_approx = legal.all_in_amount.unwrap_or(0) as f64 / pot_f;
            if to_call == 0 {
                if (strength >= 0.54 || u < 0.28) && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(((pot_f * 0.60) as i64).clamp(mn, mx));
                }
                ChosenAction::Check
            } else {
                // Pot-committed at low SPR (< 0.6): calls almost everything!
                if spr_approx < 0.60 && (strength >= 0.24 || u < 0.78) {
                    return ChosenAction::Call;
                }
                if strength >= 0.80 && u < 0.35 && legal.raise_bounds.is_some() {
                    let (mn, mx) = legal.raise_bounds.unwrap();
                    return ChosenAction::Raise(mn.min(mx));
                }
                if strength >= 0.42 || (pot_odds < 0.30 && strength >= 0.24) {
                    ChosenAction::Call
                } else {
                    ChosenAction::Fold
                }
            }
        }
        SimBotKind::DoppioV1
        | SimBotKind::DoppioV2
        | SimBotKind::DoppioV3
        | SimBotKind::DoppioV4
        | SimBotKind::DoppioV6
        | SimBotKind::DoppioV5
        | SimBotKind::DoppioV7
        | SimBotKind::DoppioV8 => unreachable!(),
    }
}
