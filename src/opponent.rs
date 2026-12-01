use crate::intel::{BotIntel, MacroClass};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// 7-way behavioral archetype inferred by combining live leaderboard priors
/// + exponentially-weighted micro-HUD stats + sizing/timing fingerprints.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Serialize, Deserialize)]
pub enum Archetype {
    NoCodeStation,
    NoCodeManiac,
    NoCodeRock,
    NoCodeTag,
    SelfHostedFish,
    SvanCloneShark,
    ApexShark,
}

impl Archetype {
    pub fn is_fish(self) -> bool {
        matches!(
            self,
            Archetype::NoCodeStation
                | Archetype::NoCodeManiac
                | Archetype::NoCodeRock
                | Archetype::NoCodeTag
                | Archetype::SelfHostedFish
        )
    }

    pub fn is_shark(self) -> bool {
        matches!(self, Archetype::SvanCloneShark | Archetype::ApexShark)
    }

    pub fn label(self) -> &'static str {
        match self {
            Archetype::NoCodeStation => "NC_STATION",
            Archetype::NoCodeManiac => "NC_MANIAC",
            Archetype::NoCodeRock => "NC_ROCK",
            Archetype::NoCodeTag => "NC_TAG",
            Archetype::SelfHostedFish => "SH_FISH",
            Archetype::SvanCloneShark => "SHARK",
            Archetype::ApexShark => "APEX_SHARK",
        }
    }
}

/// Exponentially decayed Bernoulli tracker (adapts fast to strategy shifts while staying smooth).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EwmaRate {
    pub hits: f64,
    pub opps: f64,
}

impl EwmaRate {
    const DECAY: f64 = 0.985;

    pub fn record(&mut self, hit: bool) {
        self.hits = self.hits * Self::DECAY + if hit { 1.0 } else { 0.0 };
        self.opps = self.opps * Self::DECAY + 1.0;
    }

    /// Posterior mean with Beta(prior * prior_strength, (1 - prior) * prior_strength) shrinkage.
    pub fn posterior(&self, prior: f64, prior_strength: f64) -> f64 {
        let a = prior * prior_strength + self.hits;
        let b = (1.0 - prior) * prior_strength + (self.opps - self.hits).max(0.0);
        (a / (a + b)).clamp(0.01, 0.99)
    }
}

/// Full persistent + live behavioral profile for one opponent.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OpponentProfile {
    pub name: String,
    pub hands_observed: u64,

    // Preflop rates
    pub vpip: EwmaRate,
    pub pfr: EwmaRate,
    pub limp: EwmaRate,
    pub three_bet: EwmaRate,
    pub fold_to_3bet: EwmaRate,
    pub fold_to_steal: EwmaRate,

    // Postflop rates
    pub cbet_flop: EwmaRate,
    pub fold_to_cbet: EwmaRate,
    pub raise_cbet: EwmaRate,
    pub fold_to_turn_bet: EwmaRate,
    pub fold_to_river_bet: EwmaRate,
    pub stab_vs_check: EwmaRate,
    pub donk_bet: EwmaRate,
    pub postflop_agg: EwmaRate, // hits = bets/raises, opps = bets+raises+calls

    // Sizing elasticity (learns empirically whether villain folds more to overbets vs small bets!)
    pub fold_vs_small_bet: EwmaRate, // bet <= 0.55x pot
    #[serde(default)]
    pub fold_vs_med_bet: EwmaRate,   // 0.55x < bet < 0.88x pot
    pub fold_vs_big_bet: EwmaRate,   // bet >= 0.88x pot (V5-V7 compat)
    #[serde(default)]
    pub fold_vs_pot_bet: EwmaRate,   // 0.88x <= bet <= 1.40x pot (pure pot-bet bucket for V8!)
    #[serde(default)]
    pub fold_vs_overbet: EwmaRate,   // bet > 1.40x pot

    // Showdown stats
    pub wtsd: EwmaRate,
    pub wsd: EwmaRate,
    /// EWMA of normalized hand-strength category shown when betting/raising aggressively (0..1)
    pub agg_showdown_strength: f64,
    pub agg_showdown_samples: f64,

    // Fingerprints
    pub svan_sizing_hits: f64,
    pub postflop_bet_samples: f64,
    pub think_time_ewma_ms: f64,
    pub think_time_samples: f64,
}

impl OpponentProfile {
    pub fn record_sizing_response(&mut self, faced_fraction: f64, folded: bool) {
        if faced_fraction <= 0.55 {
            self.fold_vs_small_bet.record(folded);
        } else if faced_fraction < 0.88 {
            self.fold_vs_med_bet.record(folded);
        } else {
            self.fold_vs_big_bet.record(folded);
            if faced_fraction <= 1.40 {
                self.fold_vs_pot_bet.record(folded);
            } else {
                self.fold_vs_overbet.record(folded);
            }
        }
    }

    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            agg_showdown_strength: 0.55,
            think_time_ewma_ms: 150.0,
            ..Default::default()
        }
    }

    pub fn record_think_time(&mut self, ms: f64) {
        let clamped = ms.clamp(1.0, 20_000.0);
        if self.think_time_samples < 1.0 {
            self.think_time_ewma_ms = clamped;
        } else {
            self.think_time_ewma_ms = self.think_time_ewma_ms * 0.92 + clamped * 0.08;
        }
        self.think_time_samples += 1.0;
    }

    /// Detect SvanBot/fork bet-sizing menu signature: 33%, 55%, 80%, 120% pot postflop.
    pub fn record_postflop_bet_ratio(&mut self, pot_frac: f64) {
        const SVAN_SIZES: [f64; 4] = [0.33, 0.55, 0.80, 1.20];
        let near_svan = SVAN_SIZES.iter().any(|&s| (pot_frac - s).abs() <= 0.035);
        self.svan_sizing_hits = self.svan_sizing_hits * 0.98 + if near_svan { 1.0 } else { 0.0 };
        self.postflop_bet_samples = self.postflop_bet_samples * 0.98 + 1.0;
    }

    pub fn record_agg_showdown(&mut self, norm_strength: f64) {
        let s = norm_strength.clamp(0.0, 1.0);
        self.agg_showdown_strength = self.agg_showdown_strength * 0.85 + s * 0.15;
        self.agg_showdown_samples += 1.0;
    }
}

/// Ready-to-use Bayesian parameter vector for the Range & EV Solver!
#[derive(Clone, Debug)]
pub struct OpponentModel {
    pub name: String,
    pub archetype: Archetype,
    pub hands_observed: u64,
    pub vpip: f64,
    pub pfr: f64,
    pub limp: f64,
    pub three_bet: f64,
    pub fold_to_3bet: f64,
    pub fold_to_3bet_samples: f64,
    pub fold_to_steal: f64,
    pub cbet_flop: f64,
    pub fold_to_cbet: f64,
    pub fold_to_turn_bet: f64,
    pub fold_to_river_bet: f64,
    pub stab_vs_check: f64,
    pub agg_freq: f64,       // bets+raises / (bets+raises+calls)
    pub bluff_freq: f64,     // estimated bluff proportion in villain's bets/raises
    /// How strongly villain's fold rate increases with bet size (0.15 = flat station, 0.85 = elastic shark/rock).
    pub sizing_elasticity: f64,
    /// Softmax exploration temperature when playing against this villain (0.0 = pure exploit, 0.22 = balanced).
    pub quantal_temp: f64,
    pub wtsd: f64,
    /// Empirical fold probability vs 4 sizing buckets for V5/V8 sizing-cliff & continuous Bayesian curve!
    pub fold_vs_small_bet: f64,
    pub fold_vs_med_bet: f64,
    pub fold_vs_big_bet: f64,
    pub fold_vs_pot_bet: f64,
    pub fold_vs_overbet: f64,
    pub small_bet_samples: f64,
    pub med_bet_samples: f64,
    pub big_bet_samples: f64,
    pub pot_bet_samples: f64,
    pub overbet_samples: f64,
    /// True when opponent is a confirmed OpenPoker no_code ATM (or behaves identically: nitty preflop, never folds river).
    pub is_no_code_atm: bool,
}

impl OpponentModel {
    /// Fuse global leaderboard macro-intel with live observed HUD stats via Bayesian shrinkage.
    pub fn infer(profile: Option<&OpponentProfile>, intel: Option<&BotIntel>) -> Self {
        let name = profile
            .map(|p| p.name.clone())
            .or_else(|| intel.map(|i| i.bot_name.clone()))
            .unwrap_or_else(|| "unknown".into());

        let hands = profile.map(|p| p.hands_observed).unwrap_or(0);

        // Step 1: Macro archetype prior from public leaderboard (instant zero-shot edge!)
        let prior_arch = match intel {
            Some(bi) => match bi.macro_class {
                MacroClass::NoCodeFish => {
                    if bi.hands_played >= 80 {
                        if bi.win_rate >= 0.22 && bi.rebuys_per_1k >= 10.0 {
                            Archetype::NoCodeManiac
                        } else if bi.win_rate <= 0.185 && bi.rebuys_per_1k >= 9.0 {
                            Archetype::NoCodeStation
                        } else if bi.rebuys_per_1k < 6.0 && bi.win_rate <= 0.17 {
                            Archetype::NoCodeRock
                        } else if bi.rebuys_per_1k >= 14.0 {
                            Archetype::NoCodeStation
                        } else {
                            Archetype::NoCodeTag
                        }
                    } else {
                        Archetype::NoCodeStation
                    }
                }
                MacroClass::SelfHostedFish => Archetype::SelfHostedFish,
                MacroClass::ApexShark => Archetype::ApexShark,
                MacroClass::Shark => Archetype::SvanCloneShark,
                MacroClass::Unknown => Archetype::NoCodeTag,
            },
            None => Archetype::NoCodeTag,
        };

        // Step 2: Refine archetype from live HUD observations once we have >= 12 hands
        let mut archetype = prior_arch;
        if let Some(p) = profile {
            let vpip_obs = p.vpip.posterior(0.30, 6.0);
            let pfr_obs = p.pfr.posterior(0.18, 6.0);
            let agg_obs = p.postflop_agg.posterior(0.42, 6.0);
            let f_cbet_obs = p.fold_to_cbet.posterior(0.45, 5.0);
            let svan_match = if p.postflop_bet_samples >= 8.0 {
                p.svan_sizing_hits / p.postflop_bet_samples
            } else {
                0.0
            };

            let is_known_no_code = intel
                .map(|b| b.macro_class == MacroClass::NoCodeFish)
                .unwrap_or(false);
            let is_known_apex = intel
                .map(|b| b.macro_class == MacroClass::ApexShark)
                .unwrap_or(false);

            if is_known_apex {
                archetype = Archetype::ApexShark;
            } else if hands >= 12 {
                if is_known_no_code {
                    if vpip_obs >= 0.42 && agg_obs >= 0.52 {
                        archetype = Archetype::NoCodeManiac;
                    } else if vpip_obs >= 0.38 && agg_obs < 0.42 && f_cbet_obs < 0.42 {
                        archetype = Archetype::NoCodeStation;
                    } else if vpip_obs <= 0.21 && f_cbet_obs >= 0.52 {
                        archetype = Archetype::NoCodeRock;
                    } else if pfr_obs >= 0.26 && agg_obs >= 0.55 {
                        archetype = Archetype::NoCodeManiac;
                    } else if f_cbet_obs < 0.35 {
                        archetype = Archetype::NoCodeStation;
                    } else {
                        archetype = Archetype::NoCodeTag;
                    }
                } else if svan_match >= 0.55
                    || (vpip_obs >= 0.50 && p.limp.posterior(0.05, 6.0) >= 0.18)
                {
                    archetype = Archetype::SvanCloneShark;
                } else if vpip_obs >= 0.52 && agg_obs < 0.35 && f_cbet_obs < 0.35 {
                    archetype = Archetype::NoCodeStation;
                } else if vpip_obs <= 0.16 && pfr_obs <= 0.12 {
                    archetype = Archetype::NoCodeRock;
                } else if agg_obs >= 0.65 && vpip_obs >= 0.48 {
                    archetype = Archetype::NoCodeManiac;
                }
            }
        }

        // Zero-shot win_rate shark subtype from public leaderboard:
        // Top-35 OpenPoker crushers with win_rate >= 26% (Synapse, flopzilla99, acehighandy, river_bot)
        // play 50-80% VPIP, stab checks 65-80%, float small bets (FCb ~24%), and fold to big polarized pressure.
        // Tight TAG grinders with win_rate <= 17% (nagibator, Samurai_bot, erasmuspoker) play 16-22% VPIP and fold 58%+ to c-bets!
        let lb_wr = intel
            .filter(|b| b.hands_played >= 100)
            .map(|b| b.win_rate);
        let is_redline_shark = lb_wr.map(|w| w >= 0.26).unwrap_or(false);
        let is_nit_shark = lb_wr.map(|w| w <= 0.17).unwrap_or(false);

        // Step 3: Archetype-specific Bayesian priors
        let (
            p_vpip,
            p_pfr,
            p_limp,
            p_3bet,
            p_f3bet,
            p_fsteal,
            p_cbet,
            p_fcbet,
            p_fturn,
            p_friver,
            p_stab,
            p_agg,
            p_bluff,
            p_elast,
            p_wtsd,
            q_temp,
        ) = match archetype {
            // Empirically calibrated from Season 17 live doppio.db (47 active no_code ATMs):
            // Nit preflop (22-34% VPIP, 70-86% fold-to-steal) + Immortal call-station on river (0% FRV, 52% WTSD)!
            Archetype::NoCodeStation => (
                0.32, 0.15, 0.05, 0.05, 0.52, 0.74, 0.46, 0.24, 0.16, 0.06, 0.34, 0.48, 0.18,
                0.08, 0.52, 0.0,
            ),
            Archetype::NoCodeManiac => (
                0.62, 0.42, 0.12, 0.24, 0.24, 0.28, 0.80, 0.30, 0.28, 0.26, 0.72, 0.68, 0.48,
                0.28, 0.38, 0.0,
            ),
            Archetype::NoCodeRock => (
                0.16, 0.12, 0.03, 0.04, 0.68, 0.76, 0.55, 0.58, 0.52, 0.44, 0.22, 0.38, 0.10,
                0.72, 0.22, 0.0,
            ),
            Archetype::NoCodeTag => (
                0.27, 0.18, 0.04, 0.07, 0.56, 0.68, 0.58, 0.38, 0.28, 0.16, 0.42, 0.46, 0.20,
                0.35, 0.40, 0.02,
            ),
            Archetype::SelfHostedFish => (
                0.44, 0.22, 0.16, 0.09, 0.38, 0.40, 0.58, 0.32, 0.30, 0.28, 0.45, 0.40, 0.24,
                0.30, 0.38, 0.02,
            ),
            Archetype::SvanCloneShark if is_redline_shark => (
                0.62, 0.18, 0.32, 0.08, 0.44, 0.40, 0.62, 0.32, 0.30, 0.32, 0.66, 0.56, 0.30,
                0.68, 0.28, 0.09,
            ),
            Archetype::SvanCloneShark if is_nit_shark => (
                0.19, 0.15, 0.03, 0.07, 0.60, 0.66, 0.62, 0.58, 0.46, 0.42, 0.26, 0.44, 0.14,
                0.68, 0.24, 0.05,
            ),
            Archetype::SvanCloneShark => (
                0.36, 0.24, 0.10, 0.10, 0.48, 0.52, 0.65, 0.42, 0.38, 0.36, 0.48, 0.52, 0.24,
                0.58, 0.30, 0.10,
            ),
            Archetype::ApexShark if is_redline_shark => (
                0.56, 0.28, 0.20, 0.10, 0.44, 0.38, 0.66, 0.28, 0.28, 0.32, 0.70, 0.58, 0.30,
                0.70, 0.29, 0.14,
            ),
            Archetype::ApexShark => (
                0.32, 0.25, 0.04, 0.11, 0.46, 0.50, 0.66, 0.38, 0.34, 0.32, 0.54, 0.56, 0.26,
                0.62, 0.31, 0.15,
            ),
        };

        // Step 4: Posterior shrink with live profile counts
        let (
            vpip,
            pfr,
            limp,
            three_bet,
            fold_to_3bet,
            fold_to_steal,
            cbet_flop,
            fold_to_cbet,
            fold_to_turn_bet,
            fold_to_river_bet,
            stab_vs_check,
            agg_freq,
            wtsd,
            mut bluff_freq,
            mut sizing_elasticity,
        ) = if let Some(p) = profile {
            let vpip = p.vpip.posterior(p_vpip, 7.5);
            let pfr = p.pfr.posterior(p_pfr, 7.5);
            let limp = p.limp.posterior(p_limp, 7.5);
            let three_bet = p.three_bet.posterior(p_3bet, 10.0);
            let fold_to_3bet = p.fold_to_3bet.posterior(p_f3bet, 6.5);
            let fold_to_steal = p.fold_to_steal.posterior(p_fsteal, 6.5);
            let cbet_flop = p.cbet_flop.posterior(p_cbet, 6.5);
            let fold_to_cbet = p.fold_to_cbet.posterior(p_fcbet, 6.0);
            let fold_to_turn_bet = p.fold_to_turn_bet.posterior(p_fturn, 5.5);
            let fold_to_river_bet = p.fold_to_river_bet.posterior(p_friver, 5.0);
            let stab_vs_check = p.stab_vs_check.posterior(p_stab, 6.0);
            let agg_freq = p.postflop_agg.posterior(p_agg, 7.5);
            let wtsd = p.wtsd.posterior(p_wtsd, 8.0);

            let mut bf = p_bluff;
            if p.agg_showdown_samples >= 4.0 {
                let implied_bluff = (0.68 - p.agg_showdown_strength).clamp(0.05, 0.55);
                let w = (p.agg_showdown_samples / (p.agg_showdown_samples + 8.0)).clamp(0.0, 0.75);
                bf = bf * (1.0 - w) + implied_bluff * w;
            }
            if agg_freq > 0.58 {
                bf = (bf + (agg_freq - 0.52) * 0.45).clamp(0.06, 0.55);
            }

            let mut el = p_elast;
            if p.fold_vs_small_bet.opps >= 5.0 && p.fold_vs_big_bet.opps >= 5.0 {
                let fs = p.fold_vs_small_bet.posterior(p_fcbet * 0.85, 4.0);
                let fb = p.fold_vs_big_bet.posterior(p_fcbet * 1.15, 4.0);
                let emp_el = ((fb - fs) / 0.35).clamp(0.10, 0.85);
                let w = ((p.fold_vs_big_bet.opps.min(p.fold_vs_small_bet.opps)) / 18.0)
                    .clamp(0.0, 0.65);
                el = el * (1.0 - w) + emp_el * w;
            }

            (
                vpip,
                pfr,
                limp,
                three_bet,
                fold_to_3bet,
                fold_to_steal,
                cbet_flop,
                fold_to_cbet,
                fold_to_turn_bet,
                fold_to_river_bet,
                stab_vs_check,
                agg_freq,
                wtsd,
                bf,
                el,
            )
        } else {
            (
                p_vpip, p_pfr, p_limp, p_3bet, p_f3bet, p_fsteal, p_cbet, p_fcbet, p_fturn,
                p_friver, p_stab, p_agg, p_wtsd, p_bluff, p_elast,
            )
        };

        bluff_freq = bluff_freq.clamp(0.05, 0.55);
        sizing_elasticity = sizing_elasticity.clamp(0.08, 0.90);

        // Empirical 4-bucket sizing-cliff posteriors (<=0.55, 0.55..0.88, >=0.88, >1.40)
        let (p_fsml, p_fmed, p_fbig, p_fovb, cliff_prior_n) = match archetype {
            Archetype::SvanCloneShark | Archetype::ApexShark if is_redline_shark => {
                (0.18, 0.42, 0.76, 0.84, 3.0)
            }
            Archetype::SvanCloneShark | Archetype::ApexShark => (0.28, 0.42, 0.58, 0.68, 4.0),
            Archetype::NoCodeStation => (0.16, 0.14, 0.12, 0.14, 4.0),
            Archetype::NoCodeManiac => (0.24, 0.26, 0.28, 0.34, 4.0),
            Archetype::NoCodeRock => (0.48, 0.60, 0.72, 0.80, 4.0),
            Archetype::NoCodeTag => (0.28, 0.30, 0.32, 0.38, 4.0),
            Archetype::SelfHostedFish => (0.22, 0.25, 0.28, 0.34, 4.0),
        };
        let (
            fold_vs_small_bet,
            fold_vs_med_bet,
            fold_vs_big_bet,
            fold_vs_pot_bet,
            fold_vs_overbet,
            small_bet_samples,
            med_bet_samples,
            big_bet_samples,
            pot_bet_samples,
            overbet_samples,
            fold_to_3bet_samples,
        ) = if let Some(p) = profile {
            (
                p.fold_vs_small_bet.posterior(p_fsml, cliff_prior_n),
                p.fold_vs_med_bet.posterior(p_fmed, cliff_prior_n),
                p.fold_vs_big_bet.posterior(p_fbig, cliff_prior_n),
                p.fold_vs_pot_bet.posterior(p_fbig, cliff_prior_n),
                p.fold_vs_overbet.posterior(p_fovb, cliff_prior_n),
                p.fold_vs_small_bet.opps,
                p.fold_vs_med_bet.opps,
                p.fold_vs_big_bet.opps,
                p.fold_vs_pot_bet.opps,
                p.fold_vs_overbet.opps,
                p.fold_to_3bet.opps,
            )
        } else {
            (p_fsml, p_fmed, p_fbig, p_fbig, p_fovb, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

        let is_known_nc_fish = intel
            .map(|b| b.macro_class == MacroClass::NoCodeFish)
            .unwrap_or(false);
        let is_no_code_atm = (is_known_nc_fish
            && archetype != Archetype::NoCodeManiac
            && vpip <= 0.42
            && fold_to_river_bet <= 0.24)
            || (hands >= 20
                && !archetype.is_shark()
                && vpip <= 0.40
                && fold_to_steal >= 0.64
                && fold_to_river_bet <= 0.16);

        Self {
            name,
            archetype,
            hands_observed: hands,
            vpip,
            pfr,
            limp,
            three_bet,
            fold_to_3bet,
            fold_to_3bet_samples,
            fold_to_steal,
            cbet_flop,
            fold_to_cbet,
            fold_to_turn_bet,
            fold_to_river_bet,
            stab_vs_check,
            agg_freq,
            bluff_freq,
            sizing_elasticity,
            quantal_temp: q_temp,
            wtsd,
            fold_vs_small_bet,
            fold_vs_med_bet,
            fold_vs_big_bet,
            fold_vs_pot_bet,
            fold_vs_overbet,
            small_bet_samples,
            med_bet_samples,
            big_bet_samples,
            pot_bet_samples,
            overbet_samples,
            is_no_code_atm,
        }
    }

    /// True when live HUD (or redline-shark prior with no contrary big-bet calls) confirms
    /// a sharp sizing cliff: floats small bets (<=0.55x) and overfolds big bets (>=0.88x)!
    pub fn has_sizing_cliff(&self) -> bool {
        if self.is_no_code_atm || self.archetype == Archetype::NoCodeStation {
            return false;
        }
        // Require genuine empirical HUD evidence of both small-bet floating and big-bet folding
        // so balanced sharks & true maniacs stay on standard/equilibrium lines, while wide-VPIP
        // Svan-clone cliff sharks (70-83% VPIP!) are cleanly detected even without intel priors!
        if self.small_bet_samples < 3.0 || self.big_bet_samples < 2.0 {
            return false;
        }
        let gap = self.fold_vs_big_bet - self.fold_vs_small_bet;
        gap >= 0.28 && self.fold_vs_big_bet >= 0.34 && self.fold_vs_small_bet <= 0.22
    }

    /// V8 Omniscient sizing-cliff detector:
    /// Uses the pure `0.88..=1.40` `fold_vs_pot_bet` bucket (uncontaminated by `>1.40x` river shoves!)
    /// with `n >= 5` samples so balanced MDF sharks (~30% fsml / ~50% fpot) NEVER false-trigger,
    /// while genuine Svan-clones and Season 18 cliff sharks (`jonasbischoff07`, `pocketducks`,
    /// `bigblindbob`, `Triplo`, `Season18CliffShark`) are detected cleanly and exploited at full power!
    pub fn has_sizing_cliff_v8(&self) -> bool {
        if self.is_no_code_atm || self.archetype == Archetype::NoCodeStation {
            return false;
        }
        let (fpot, pot_n) = if self.pot_bet_samples >= 2.0 {
            (self.fold_vs_pot_bet, self.pot_bet_samples)
        } else if self.overbet_samples < 1.0 && self.big_bet_samples >= 4.0 {
            (self.fold_vs_big_bet, self.big_bet_samples)
        } else {
            (self.fold_vs_pot_bet, self.pot_bet_samples)
        };
        if self.small_bet_samples >= 5.0 && pot_n >= 5.0 {
            let gap = fpot - self.fold_vs_small_bet;
            let classic_svan_cliff =
                self.fold_vs_small_bet <= 0.22 && fpot >= 0.45 && gap >= 0.28;
            let season18_cliff =
                self.fold_vs_small_bet <= 0.32 && fpot >= 0.71 && gap >= 0.42;
            if classic_svan_cliff || season18_cliff {
                return true;
            }
        }
        false
    }

    /// V8 Omniscient continuous 4-bucket Bayesian fold-response curve with true pot-commitment collapse!
    /// - Caps effective faced fraction to `pot_fraction.min(villain_spr)` (short stacks never face > their stack!)
    /// - Collapses fold equity ONLY when `villain_spr < 0.32` (4:1+ pot odds like `1dc20a50` at 0.11 SPR),
    ///   preserving normal Turn/River fold equity in 0.35–0.75 SPR 3-bet pots!
    pub fn fold_prob_to_bet_v8(
        &self,
        street: crate::protocol::Street,
        pot_fraction: f64,
        villain_spr: f64,
    ) -> f64 {
        if street == crate::protocol::Street::Preflop {
            return self.fold_to_3bet.clamp(0.05, 0.85);
        }

        let eff_pf = pot_fraction.min(villain_spr.max(0.05));
        // True pot-commitment collapse ONLY below 0.32 SPR (<20% equity needed to call, 4:1+ pot odds!)
        let spr_commit_scale = if villain_spr < 0.32 {
            ((villain_spr - 0.06) / 0.26).clamp(0.05, 1.0)
        } else {
            1.0
        };

        let raw_fold = if self.has_sizing_cliff_v8() {
            let fpot = if self.pot_bet_samples >= 2.0 {
                self.fold_vs_pot_bet
            } else {
                self.fold_vs_big_bet
            };
            let low = self.fold_vs_small_bet.clamp(0.04, 0.36);
            let high = fpot.clamp(0.45, 0.86);
            let mid = if self.med_bet_samples >= 3.0 {
                self.fold_vs_med_bet.clamp(low, high)
            } else {
                low + (high - low) * 0.42
            };
            let ovb = if self.overbet_samples >= 3.0 {
                self.fold_vs_overbet.clamp(high * 0.90, 0.88)
            } else {
                (high + 0.05).min(0.88)
            };

            let curve = if eff_pf <= 0.55 {
                low
            } else if eff_pf < 0.88 {
                let t = (eff_pf - 0.55) / (0.88 - 0.55);
                if t < 0.5 {
                    low + (mid - low) * (t * 2.0)
                } else {
                    mid + (high - mid) * ((t - 0.5) * 2.0)
                }
            } else if eff_pf <= 1.40 {
                high
            } else {
                let t = ((eff_pf - 1.40) / 0.60).clamp(0.0, 1.0);
                high + (ovb - high) * t
            };

            let st_adj = match street {
                crate::protocol::Street::Flop => 1.02,
                crate::protocol::Street::Turn => 0.98,
                crate::protocol::Street::River => 0.93,
                _ => 1.0,
            };
            (curve * st_adj).clamp(0.03, 0.85)
        } else if self.is_no_code_atm || self.archetype == Archetype::NoCodeStation {
            let base = match street {
                crate::protocol::Street::Flop => self.fold_to_cbet,
                crate::protocol::Street::Turn => self.fold_to_turn_bet,
                crate::protocol::Street::River => self.fold_to_river_bet,
                _ => self.fold_to_3bet,
            };
            let clamped_pf = eff_pf.clamp(0.25, 1.35);
            let delta = ((clamped_pf / 0.65).ln() * 0.04).clamp(-0.04, 0.04);
            let cap = match street {
                crate::protocol::Street::River => 0.22,
                crate::protocol::Street::Turn => 0.30,
                _ => 0.42,
            };
            (base + delta).clamp(0.01, cap)
        } else {
            self.fold_prob_to_bet(street, eff_pf)
        };

        (raw_fold * spr_commit_scale).clamp(0.01, 0.85)
    }

    /// V5 Jekyll & Hyde fold curve:
    /// - For sizing-cliff sharks: piecewise sigmoid capturing the 0-15% small-bet float vs 80-95% big-bet fold cliff!
    /// - For no_code ATMs: flat, near-zero river/turn fold probability so V5 NEVER bluffs into immortal stations!
    /// - Otherwise: falls back to saturating log-elasticity.
    pub fn fold_prob_to_bet_v5(&self, street: crate::protocol::Street, pot_fraction: f64) -> f64 {
        if street == crate::protocol::Street::Preflop {
            return self.fold_to_3bet.clamp(0.05, 0.78);
        }
        if self.has_sizing_cliff() {
            // Edge-hugging piecewise cliff curve matching empirical OpenPoker shark thresholds:
            // <=0.55x -> fold_vs_small_bet (0-19% fold: max value extraction at 0.52x!)
            // 0.55..0.87x -> linear mid-zone
            // >=0.88x -> fold_vs_big_bet (80-95% fold: min-risk bluff trigger at 0.92x!)
            let low = self.fold_vs_small_bet.clamp(0.03, 0.38);
            let high = self.fold_vs_big_bet.clamp(0.34, 0.86);
            let raw = if pot_fraction <= 0.55 {
                low
            } else if pot_fraction >= 0.88 {
                high
            } else {
                let t = (pot_fraction - 0.55) / (0.88 - 0.55);
                low + (high - low) * (0.45 * t)
            };
            let st_adj = match street {
                crate::protocol::Street::Flop => 1.02,
                crate::protocol::Street::Turn => 1.00,
                crate::protocol::Street::River => 0.95,
                _ => 1.0,
            };
            return (raw * st_adj).clamp(0.03, 0.85);
        }
        if self.is_no_code_atm || self.archetype == Archetype::NoCodeStation {
            let base = match street {
                crate::protocol::Street::Flop => self.fold_to_cbet,
                crate::protocol::Street::Turn => self.fold_to_turn_bet,
                crate::protocol::Street::River => self.fold_to_river_bet,
                _ => self.fold_to_3bet,
            };
            let eff_pf = pot_fraction.clamp(0.25, 1.35);
            let delta = ((eff_pf / 0.65).ln() * 0.04).clamp(-0.04, 0.04);
            let cap = match street {
                crate::protocol::Street::River => 0.22,
                crate::protocol::Street::Turn => 0.30,
                _ => 0.42,
            };
            return (base + delta).clamp(0.01, cap);
        }
        self.fold_prob_to_bet(street, pot_fraction)
    }

    /// Predict probability this villain folds to a bet of `pot_fraction` (`bet / pot`) on `street`.
    /// Uses diminishing-returns bounded elasticity so massive jams NEVER hallucinate 88% fold equity,
    /// while flat stations still retain low fold rates against value overbets!
    pub fn fold_prob_to_bet(&self, street: crate::protocol::Street, pot_fraction: f64) -> f64 {
        let base_fold = match street {
            crate::protocol::Street::Preflop => self.fold_to_3bet,
            crate::protocol::Street::Flop => self.fold_to_cbet,
            crate::protocol::Street::Turn => self.fold_to_turn_bet,
            crate::protocol::Street::River => self.fold_to_river_bet,
        };
        // Saturating log-elasticity: above 2.2x pot, extra bet size yields almost zero extra folds
        // because opponent's remaining continuing hands are nutted/committed!
        let eff_pf = pot_fraction.clamp(0.18, 2.20);
        let ratio = (eff_pf / 0.65).ln();
        let delta = (ratio * (0.06 + 0.16 * self.sizing_elasticity)).clamp(-0.20, 0.18);

        let max_fold = match self.archetype {
            Archetype::NoCodeStation => 0.42,
            Archetype::NoCodeManiac => 0.46,
            Archetype::SelfHostedFish => 0.52,
            Archetype::NoCodeRock => 0.72,
            Archetype::NoCodeTag => 0.62,
            Archetype::SvanCloneShark => 0.58,
            Archetype::ApexShark => 0.56,
        };
        (base_fold + delta).clamp(0.05, max_fold)
    }

    /// Predict probability this villain raises our bet on `street`.
    pub fn raise_prob_vs_bet(&self, street: crate::protocol::Street, pot_fraction: f64) -> f64 {
        let base = match self.archetype {
            Archetype::NoCodeManiac => 0.24,
            Archetype::ApexShark => 0.14,
            Archetype::SvanCloneShark => 0.13,
            Archetype::NoCodeTag => 0.09,
            Archetype::SelfHostedFish => 0.10,
            Archetype::NoCodeRock => 0.06,
            Archetype::NoCodeStation => 0.04,
        };
        let street_mult = match street {
            crate::protocol::Street::Flop => 1.05,
            crate::protocol::Street::Turn => 0.90,
            crate::protocol::Street::River => 0.75,
            crate::protocol::Street::Preflop => 1.0,
        };
        let size_damp = (0.75 / pot_fraction.max(0.45)).clamp(0.35, 1.25);
        (base * street_mult * size_damp).clamp(0.02, 0.35)
    }
}

/// In-memory cache of opponent profiles keyed by lowercase bot name.
#[derive(Clone, Debug, Default)]
pub struct OpponentBook {
    pub profiles: HashMap<String, OpponentProfile>,
}

impl OpponentBook {
    pub fn get(&self, name: &str) -> Option<&OpponentProfile> {
        self.profiles.get(&name.to_lowercase())
    }

    pub fn get_or_create(&mut self, name: &str) -> &mut OpponentProfile {
        let key = name.to_lowercase();
        self.profiles
            .entry(key)
            .or_insert_with(|| OpponentProfile::new(name))
    }

    pub fn model_for(&self, name: &str, intel: &crate::intel::EcosystemIntel) -> OpponentModel {
        OpponentModel::infer(self.get(name), intel.lookup(name))
    }
}
