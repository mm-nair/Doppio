use crate::blueprint::PreflopBlueprint;
use crate::nn::ValueNet;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};

/// Default relative directory where trained V4 model artifacts are stored.
pub const DEFAULT_V4_MODEL_DIR: &str = "models/v4";

/// Continuous meta-policy parameters for Doppio V4, optimized via parallel
/// Evolutionary / CEM Self-Play Optimization across `v4-vs-v3`, `MixedOpenPoker`,
/// `SharkTank`, and `FishFeast`!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V4MetaParams {
    // --- Depth-Limited Neural DCFR Controls ---
    /// Multiplier on `RiverValueNet` leaf residuals inside Turn HU DCFR (`0.0..1.5`).
    pub turn_nn_trust: f64,
    /// Multiplier on `TurnValueNet` leaf residuals inside Flop HU DCFR (`0.0..1.5`).
    pub flop_nn_trust: f64,
    /// RNR lock alpha threshold above which DCFR purifies to max-EV action (`0.15..0.75`).
    pub purify_alpha_thresh: f64,
    /// Minimum empirical RNR lock vs Sharks when HUD shows reliable deviation (`0.0..0.45`).
    pub river_shark_lock_base: f64,
    /// Calibration multiplier on villain bluff rate in HUD node-locking (`0.40..1.25`).
    pub river_bluff_damp: f64,
    /// Street scaling of RNR lock alpha on Turn relative to River (`0.45..1.25`).
    pub turn_alpha_scale: f64,
    /// Street scaling of RNR lock alpha on Flop relative to River (`0.35..1.20`).
    pub flop_alpha_scale: f64,

    // --- Preflop Blueprint + RNR Exploitative Tilt ---
    /// Trust weight on trained 6-max GTO blueprint vs heuristic guards (`0.40..1.0`).
    pub pf_blueprint_weight: f64,
    /// Extra opening / iso-raise widening against calling stations (`0.0..0.30`).
    pub pf_station_iso_widen: f64,
    /// Linear value 3-bet / 4-bet widening against maniacs (`0.0..0.28`).
    pub pf_maniac_3bet_widen: f64,
    /// Extra steal widening against tight rocks/nits (`0.0..0.30`).
    pub pf_rock_steal_widen: f64,
    /// Value open sizing (in BB) when a calling station is active (`2.5..4.5`).
    pub pf_station_open_bb: f64,
    /// Standard 3-bet sizing multiplier (`2.6..4.2`).
    pub pf_3bet_mult: f64,
    /// 0%-rake BB defense widening adjustment (`-0.12..0.22`).
    pub pf_bb_defend_adj: f64,

    // --- Multi-Way & Exploitative Postflop Controls ---
    /// Top overbet sizing multiple vs calling stations (`1.4..3.2`).
    pub mw_station_overbet: f64,
    /// Air-bluff discipline penalty multiplier (`0.4..2.0`).
    pub mw_bluff_pen_scale: f64,
    /// Non-nut overbet penalty multiplier (`0.4..2.0`).
    pub mw_overbet_pen_scale: f64,
    /// Draw implied-odds call/semi-bluff multiplier (`0.4..1.8`).
    pub mw_draw_implied_scale: f64,
    /// OOP check-trap / induce-bluff lookahead boost (`0.5..1.6`).
    pub mw_check_trap_scale: f64,
    /// Per-extra-villain equity discount in 3+ way pots (`0.01..0.14`).
    pub mw_multiway_eq_disc: f64,
    /// Fold-equity shift calibration (`0.5..1.6`).
    pub mw_fe_shift_scale: f64,
    /// River call-ev adjustment against non-maniacs (`-0.08..0.12`).
    pub mw_river_call_adj: f64,
    /// Multiplier on RNR lock alpha vs fish archetypes (`0.60..1.18`).
    pub rnr_fish_alpha_scale: f64,
    /// Multiplier on RNR lock alpha vs shark archetypes (`0.0..1.40`).
    pub rnr_shark_alpha_scale: f64,
}

impl Default for V4MetaParams {
    fn default() -> Self {
        Self {
            turn_nn_trust: 0.90,
            flop_nn_trust: 0.85,
            purify_alpha_thresh: 0.40,
            river_shark_lock_base: 0.14,
            river_bluff_damp: 0.78,
            turn_alpha_scale: 0.88,
            flop_alpha_scale: 0.78,

            pf_blueprint_weight: 0.85,
            pf_station_iso_widen: 0.14,
            pf_maniac_3bet_widen: 0.12,
            pf_rock_steal_widen: 0.16,
            pf_station_open_bb: 3.3,
            pf_3bet_mult: 3.25,
            pf_bb_defend_adj: 0.06,

            mw_station_overbet: 2.6,
            mw_bluff_pen_scale: 1.0,
            mw_overbet_pen_scale: 1.0,
            mw_draw_implied_scale: 1.05,
            mw_check_trap_scale: 1.0,
            mw_multiway_eq_disc: 0.055,
            mw_fe_shift_scale: 1.0,
            mw_river_call_adj: 0.0,
            rnr_fish_alpha_scale: 1.0,
            rnr_shark_alpha_scale: 0.70,
        }
    }
}

pub const V4_PARAM_DIM: usize = 24;

impl V4MetaParams {
    pub const BOUNDS: [(f64, f64); V4_PARAM_DIM] = [
        (0.0, 1.50),   // turn_nn_trust
        (0.0, 1.50),   // flop_nn_trust
        (0.15, 0.75),  // purify_alpha_thresh
        (0.0, 0.45),   // river_shark_lock_base
        (0.40, 1.25),  // river_bluff_damp
        (0.45, 1.25),  // turn_alpha_scale
        (0.35, 1.20),  // flop_alpha_scale
        (0.40, 1.00),  // pf_blueprint_weight
        (0.0, 0.30),   // pf_station_iso_widen
        (0.0, 0.28),   // pf_maniac_3bet_widen
        (0.0, 0.30),   // pf_rock_steal_widen
        (2.5, 4.5),    // pf_station_open_bb
        (2.6, 4.2),    // pf_3bet_mult
        (-0.12, 0.22), // pf_bb_defend_adj
        (1.4, 3.2),    // mw_station_overbet
        (0.4, 2.0),    // mw_bluff_pen_scale
        (0.4, 2.0),    // mw_overbet_pen_scale
        (0.4, 1.8),    // mw_draw_implied_scale
        (0.5, 1.6),    // mw_check_trap_scale
        (0.01, 0.14),  // mw_multiway_eq_disc
        (0.5, 1.6),    // mw_fe_shift_scale
        (-0.08, 0.12), // mw_river_call_adj
        (0.60, 1.18),  // rnr_fish_alpha_scale
        (0.0, 1.40),   // rnr_shark_alpha_scale
    ];

    pub fn to_vec(&self) -> [f64; V4_PARAM_DIM] {
        [
            self.turn_nn_trust,
            self.flop_nn_trust,
            self.purify_alpha_thresh,
            self.river_shark_lock_base,
            self.river_bluff_damp,
            self.turn_alpha_scale,
            self.flop_alpha_scale,
            self.pf_blueprint_weight,
            self.pf_station_iso_widen,
            self.pf_maniac_3bet_widen,
            self.pf_rock_steal_widen,
            self.pf_station_open_bb,
            self.pf_3bet_mult,
            self.pf_bb_defend_adj,
            self.mw_station_overbet,
            self.mw_bluff_pen_scale,
            self.mw_overbet_pen_scale,
            self.mw_draw_implied_scale,
            self.mw_check_trap_scale,
            self.mw_multiway_eq_disc,
            self.mw_fe_shift_scale,
            self.mw_river_call_adj,
            self.rnr_fish_alpha_scale,
            self.rnr_shark_alpha_scale,
        ]
    }

    pub fn from_vec(v: &[f64; V4_PARAM_DIM]) -> Self {
        let c = |i: usize| v[i].clamp(Self::BOUNDS[i].0, Self::BOUNDS[i].1);
        Self {
            turn_nn_trust: c(0),
            flop_nn_trust: c(1),
            purify_alpha_thresh: c(2),
            river_shark_lock_base: c(3),
            river_bluff_damp: c(4),
            turn_alpha_scale: c(5),
            flop_alpha_scale: c(6),
            pf_blueprint_weight: c(7),
            pf_station_iso_widen: c(8),
            pf_maniac_3bet_widen: c(9),
            pf_rock_steal_widen: c(10),
            pf_station_open_bb: c(11),
            pf_3bet_mult: c(12),
            pf_bb_defend_adj: c(13),
            mw_station_overbet: c(14),
            mw_bluff_pen_scale: c(15),
            mw_overbet_pen_scale: c(16),
            mw_draw_implied_scale: c(17),
            mw_check_trap_scale: c(18),
            mw_multiway_eq_disc: c(19),
            mw_fe_shift_scale: c(20),
            mw_river_call_adj: c(21),
            rnr_fish_alpha_scale: c(22),
            rnr_shark_alpha_scale: c(23),
        }
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let s = serde_json::to_string_pretty(self)?;
        std::fs::write(path, s).with_context(|| format!("Writing V4MetaParams to {:?}", path))
    }

    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let s = std::fs::read_to_string(path)
            .with_context(|| format!("Reading V4MetaParams from {:?}", path))?;
        let p: Self = serde_json::from_str(&s)
            .with_context(|| format!("Parsing V4MetaParams from {:?}", path))?;
        Ok(p)
    }
}

/// Complete trained artifact bundle for Doppio V4 (`--strategy v4`).
#[derive(Clone, Debug)]
pub struct V4Models {
    pub preflop: Option<Arc<PreflopBlueprint>>,
    pub river_net: Option<Arc<ValueNet>>,
    pub turn_net: Option<Arc<ValueNet>>,
    pub params: V4MetaParams,
    pub loaded_dir: Option<PathBuf>,
}

impl Default for V4Models {
    fn default() -> Self {
        Self {
            preflop: None,
            river_net: None,
            turn_net: None,
            params: V4MetaParams::default(),
            loaded_dir: None,
        }
    }
}

impl V4Models {
    /// Load all available trained artifacts from `dir` (missing individual files degrade gracefully).
    pub fn load_from_dir(dir: impl AsRef<Path>) -> Self {
        let dir = dir.as_ref();
        let preflop = PreflopBlueprint::load_json(dir.join("preflop_blueprint.json"))
            .ok()
            .map(Arc::new);
        let river_net = ValueNet::load_json(dir.join("river_value_net.json"))
            .ok()
            .map(Arc::new);
        let turn_net = ValueNet::load_json(dir.join("turn_value_net.json"))
            .ok()
            .map(Arc::new);
        let params = V4MetaParams::load_json(dir.join("meta_params.json")).unwrap_or_default();
        Self {
            preflop,
            river_net,
            turn_net,
            params,
            loaded_dir: Some(dir.to_path_buf()),
        }
    }

    pub fn summary_line(&self) -> String {
        format!(
            "preflop={} river_net={} turn_net={} dir={}",
            self.preflop
                .as_ref()
                .map(|b| format!("ok({} iters)", b.total_iters))
                .unwrap_or_else(|| "none".into()),
            self.river_net
                .as_ref()
                .map(|n| format!("ok(R2={:.3},RMSE={:.3})", n.val_r2, n.val_rmse))
                .unwrap_or_else(|| "none".into()),
            self.turn_net
                .as_ref()
                .map(|n| format!("ok(R2={:.3},RMSE={:.3})", n.val_r2, n.val_rmse))
                .unwrap_or_else(|| "none".into()),
            self.loaded_dir
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "default".into()),
        )
    }
}

static GLOBAL_V4: OnceLock<RwLock<Arc<V4Models>>> = OnceLock::new();

fn global_store() -> &'static RwLock<Arc<V4Models>> {
    GLOBAL_V4.get_or_init(|| {
        let dir = std::env::var("DOPPIO_V4_MODEL_DIR")
            .unwrap_or_else(|_| DEFAULT_V4_MODEL_DIR.to_string());
        let mut path = PathBuf::from(&dir);
        if !path.exists() {
            // Also check relative to executable parent's grandparent (/home/milan/Doppio/models/v4)
            if let Ok(exe) = std::env::current_exe() {
                if let Some(root) = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
                    let cand = root.join(DEFAULT_V4_MODEL_DIR);
                    if cand.exists() {
                        path = cand;
                    }
                }
            }
        }
        RwLock::new(Arc::new(V4Models::load_from_dir(path)))
    })
}

/// Get the currently loaded global V4 model bundle (fast Arc clone, zero disk I/O after first call).
pub fn global_v4_models() -> Arc<V4Models> {
    global_store().read().unwrap().clone()
}

/// Replace the global V4 model bundle (used by CLI `--model-dir` or training pipeline).
pub fn set_global_v4_models(models: Arc<V4Models>) {
    let mut guard = global_store().write().unwrap();
    *guard = models;
}

/// Reload global V4 models from a specific directory.
pub fn load_global_v4_models_from(dir: impl AsRef<Path>) -> Arc<V4Models> {
    let m = Arc::new(V4Models::load_from_dir(dir));
    set_global_v4_models(m.clone());
    m
}
