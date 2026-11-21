use anyhow::{Context, Result};
use rand::seq::SliceRandom;
use rand::Rng;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Input feature dimension for Doppio V4's Depth-Limited Continuation Value Networks
/// (`RiverValueNet` for Turn DCFR leaves, `TurnValueNet` for Flop DCFR leaves).
pub const NN_INPUT_DIM: usize = 28;
pub const NN_H1: usize = 64;
pub const NN_H2: usize = 32;

/// Bounded output scaling: `y = OUTPUT_SCALE * tanh(z)` so neural continuation residuals
/// stay smoothly bounded even on rare/out-of-distribution stack depths.
pub const NN_OUTPUT_SCALE: f32 = 1.25;

/// Compact, zero-heap-allocation inference MLP (`28 -> 64 (SiLU) -> 32 (SiLU) -> 1 (1.25*tanh)`)
/// with baked-in input feature standardization.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ValueNet {
    pub name: String,
    pub mean: Vec<f32>,
    pub inv_std: Vec<f32>,
    /// Layer 1 weights `[NN_H1 * NN_INPUT_DIM]` (row-major: out * in)
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    /// Layer 2 weights `[NN_H2 * NN_H1]`
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    /// Layer 3 weights `[NN_H2]`
    pub w3: Vec<f32>,
    pub b3: f32,
    /// Validation metrics recorded at training time.
    pub train_samples: usize,
    pub val_rmse: f32,
    pub val_r2: f32,
}

/// One supervised training sample `(features, target, sample_weight)`.
#[derive(Clone, Debug)]
pub struct ValueSample {
    pub x: [f32; NN_INPUT_DIM],
    pub y: f32,
    pub weight: f32,
}

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub huber_delta: f32,
    pub threads: usize,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 40,
            batch_size: 1024,
            lr: 3e-3,
            weight_decay: 1e-4,
            huber_delta: 0.25,
            threads: 16,
            seed: 4242,
        }
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn silu_with_grad(x: f32) -> (f32, f32) {
    let s = 1.0 / (1.0 + (-x).exp());
    let y = x * s;
    let dy = s * (1.0 + x * (1.0 - s));
    (y, dy)
}

impl ValueNet {
    /// Initialize a fresh Kaiming/Xavier network (zero output bias so initial residual = 0).
    pub fn new_random(name: impl Into<String>, seed: u64) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let s1 = (2.0f32 / NN_INPUT_DIM as f32).sqrt();
        let s2 = (2.0f32 / NN_H1 as f32).sqrt();
        let s3 = (1.0f32 / NN_H2 as f32).sqrt() * 0.25;

        let mut sample_gauss = |scale: f32| -> f32 {
            // Box-Muller
            let u1 = rng.gen::<f32>().clamp(1e-7, 1.0);
            let u2 = rng.gen::<f32>();
            ((-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()) * scale
        };

        let w1 = (0..NN_H1 * NN_INPUT_DIM)
            .map(|_| sample_gauss(s1))
            .collect();
        let w2 = (0..NN_H2 * NN_H1).map(|_| sample_gauss(s2)).collect();
        let w3 = (0..NN_H2).map(|_| sample_gauss(s3)).collect();

        Self {
            name: name.into(),
            mean: vec![0.0; NN_INPUT_DIM],
            inv_std: vec![1.0; NN_INPUT_DIM],
            w1,
            b1: vec![0.0; NN_H1],
            w2,
            b2: vec![0.0; NN_H2],
            w3,
            b3: 0.0,
            train_samples: 0,
            val_rmse: 0.0,
            val_r2: 0.0,
        }
    }

    /// Zero-allocation fast forward pass (~0.5 microseconds per call).
    #[inline]
    pub fn predict(&self, raw_x: &[f32; NN_INPUT_DIM]) -> f32 {
        let mut x = [0.0f32; NN_INPUT_DIM];
        for i in 0..NN_INPUT_DIM {
            x[i] = ((raw_x[i] - self.mean[i]) * self.inv_std[i]).clamp(-6.0, 6.0);
        }

        let mut h1 = [0.0f32; NN_H1];
        for o in 0..NN_H1 {
            let row = o * NN_INPUT_DIM;
            let mut acc = self.b1[o];
            for i in 0..NN_INPUT_DIM {
                acc += self.w1[row + i] * x[i];
            }
            h1[o] = silu(acc);
        }

        let mut h2 = [0.0f32; NN_H2];
        for o in 0..NN_H2 {
            let row = o * NN_H1;
            let mut acc = self.b2[o];
            for i in 0..NN_H1 {
                acc += self.w2[row + i] * h1[i];
            }
            h2[o] = silu(acc);
        }

        let mut z = self.b3;
        for i in 0..NN_H2 {
            z += self.w3[i] * h2[i];
        }
        NN_OUTPUT_SCALE * z.tanh()
    }

    /// Save trained network to JSON file (creates parent directories if needed).
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let data = serde_json::to_string(self)?;
        std::fs::write(path, data).with_context(|| format!("Writing ValueNet to {:?}", path))
    }

    /// Load trained network from JSON file and validate dimensions.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let data = std::fs::read_to_string(path)
            .with_context(|| format!("Reading ValueNet from {:?}", path))?;
        let net: Self = serde_json::from_str(&data)
            .with_context(|| format!("Parsing ValueNet JSON {:?}", path))?;
        if net.mean.len() != NN_INPUT_DIM
            || net.inv_std.len() != NN_INPUT_DIM
            || net.w1.len() != NN_H1 * NN_INPUT_DIM
            || net.b1.len() != NN_H1
            || net.w2.len() != NN_H2 * NN_H1
            || net.b2.len() != NN_H2
            || net.w3.len() != NN_H2
        {
            anyhow::bail!("ValueNet {:?} has mismatched layer dimensions", path);
        }
        Ok(net)
    }

    /// Fit feature standardization stats `(mean, inv_std)` on training samples.
    fn fit_standardizer(&mut self, samples: &[ValueSample]) {
        if samples.is_empty() {
            return;
        }
        let n = samples.len() as f64;
        let mut mean = [0.0f64; NN_INPUT_DIM];
        for s in samples {
            for i in 0..NN_INPUT_DIM {
                mean[i] += s.x[i] as f64;
            }
        }
        for i in 0..NN_INPUT_DIM {
            mean[i] /= n;
        }
        let mut var = [0.0f64; NN_INPUT_DIM];
        for s in samples {
            for i in 0..NN_INPUT_DIM {
                let d = s.x[i] as f64 - mean[i];
                var[i] += d * d;
            }
        }
        for i in 0..NN_INPUT_DIM {
            let std = (var[i] / n).sqrt();
            self.mean[i] = mean[i] as f32;
            self.inv_std[i] = if std > 1e-5 { (1.0 / std) as f32 } else { 1.0 };
        }
    }

    /// Evaluate weighted RMSE and R² on a validation slice.
    pub fn evaluate_metrics(&self, samples: &[ValueSample]) -> (f32, f32, f32) {
        if samples.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mut w_sum = 0.0f64;
        let mut y_mean = 0.0f64;
        for s in samples {
            let w = s.weight.max(1e-4) as f64;
            w_sum += w;
            y_mean += w * s.y as f64;
        }
        y_mean /= w_sum.max(1e-9);

        let mut mse = 0.0f64;
        let mut mae = 0.0f64;
        let mut var_y = 0.0f64;
        for s in samples {
            let w = s.weight.max(1e-4) as f64;
            let pred = self.predict(&s.x) as f64;
            let err = pred - s.y as f64;
            mse += w * err * err;
            mae += w * err.abs();
            let dy = s.y as f64 - y_mean;
            var_y += w * dy * dy;
        }
        let rmse = (mse / w_sum.max(1e-9)).sqrt() as f32;
        let mae_f = (mae / w_sum.max(1e-9)) as f32;
        let r2 = if var_y > 1e-12 {
            (1.0 - mse / var_y) as f32
        } else {
            0.0
        };
        (rmse, mae_f, r2)
    }

    /// Train `ValueNet` using parallel multi-threaded mini-batch AdamW + Cosine LR + Huber Loss.
    /// Splits 90% train / 10% held-out validation deterministically.
    pub fn train(
        name: impl Into<String>,
        all_samples: &[ValueSample],
        cfg: &TrainConfig,
    ) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(cfg.seed);
        let mut indices: Vec<usize> = (0..all_samples.len()).collect();
        indices.shuffle(&mut rng);

        let val_count = (all_samples.len() / 10).max(1).min(all_samples.len().saturating_sub(1));
        let train_count = all_samples.len() - val_count;
        let train_samples: Vec<ValueSample> =
            indices[..train_count].iter().map(|&i| all_samples[i].clone()).collect();
        let val_samples: Vec<ValueSample> =
            indices[train_count..].iter().map(|&i| all_samples[i].clone()).collect();

        let mut net = ValueNet::new_random(name, cfg.seed ^ 0x9E37_79B9);
        net.fit_standardizer(&train_samples);
        net.train_samples = train_count;

        // Pre-standardize training inputs once for maximum training throughput
        let train_x_norm: Vec<[f32; NN_INPUT_DIM]> = train_samples
            .iter()
            .map(|s| {
                let mut x = [0.0f32; NN_INPUT_DIM];
                for i in 0..NN_INPUT_DIM {
                    x[i] = ((s.x[i] - net.mean[i]) * net.inv_std[i]).clamp(-6.0, 6.0);
                }
                x
            })
            .collect();

        // AdamW moment buffers
        let mut adam = AdamState::new();
        let mut order: Vec<usize> = (0..train_count).collect();
        let threads = cfg.threads.max(1);
        let total_steps = ((train_count + cfg.batch_size - 1) / cfg.batch_size) * cfg.epochs;
        let mut step = 0usize;

        let mut best_net = net.clone();
        let mut best_val_rmse = f32::INFINITY;

        for epoch in 0..cfg.epochs {
            order.shuffle(&mut rng);
            let mut batch_start = 0usize;
            while batch_start < train_count {
                let batch_end = (batch_start + cfg.batch_size).min(train_count);
                let batch_idx = &order[batch_start..batch_end];
                batch_start = batch_end;

                step += 1;
                let progress = (step as f32) / (total_steps.max(1) as f32);
                let lr_t = cfg.lr * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos())
                    + cfg.lr * 0.02;

                let grad = compute_batch_grad_parallel(
                    &net,
                    &train_x_norm,
                    &train_samples,
                    batch_idx,
                    cfg.huber_delta,
                    threads,
                );
                adam.step(&mut net, &grad, lr_t, cfg.weight_decay, step);
            }

            if (epoch + 1) % 5 == 0 || epoch + 1 == cfg.epochs {
                let (val_rmse, _val_mae, val_r2) = net.evaluate_metrics(&val_samples);
                if val_rmse < best_val_rmse {
                    best_val_rmse = val_rmse;
                    net.val_rmse = val_rmse;
                    net.val_r2 = val_r2;
                    best_net = net.clone();
                }
            }
        }

        let (val_rmse, _val_mae, val_r2) = best_net.evaluate_metrics(&val_samples);
        best_net.val_rmse = val_rmse;
        best_net.val_r2 = val_r2;
        best_net
    }
}

struct NetGrads {
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: f32,
    weight_sum: f32,
}

impl NetGrads {
    fn zeros() -> Self {
        Self {
            w1: vec![0.0; NN_H1 * NN_INPUT_DIM],
            b1: vec![0.0; NN_H1],
            w2: vec![0.0; NN_H2 * NN_H1],
            b2: vec![0.0; NN_H2],
            w3: vec![0.0; NN_H2],
            b3: 0.0,
            weight_sum: 0.0,
        }
    }

    fn accumulate(&mut self, other: &Self) {
        for (a, &b) in self.w1.iter_mut().zip(&other.w1) {
            *a += b;
        }
        for (a, &b) in self.b1.iter_mut().zip(&other.b1) {
            *a += b;
        }
        for (a, &b) in self.w2.iter_mut().zip(&other.w2) {
            *a += b;
        }
        for (a, &b) in self.b2.iter_mut().zip(&other.b2) {
            *a += b;
        }
        for (a, &b) in self.w3.iter_mut().zip(&other.w3) {
            *a += b;
        }
        self.b3 += other.b3;
        self.weight_sum += other.weight_sum;
    }

    fn scale(&mut self, inv: f32) {
        for v in &mut self.w1 {
            *v *= inv;
        }
        for v in &mut self.b1 {
            *v *= inv;
        }
        for v in &mut self.w2 {
            *v *= inv;
        }
        for v in &mut self.b2 {
            *v *= inv;
        }
        for v in &mut self.w3 {
            *v *= inv;
        }
        self.b3 *= inv;
    }
}

fn compute_chunk_grad(
    net: &ValueNet,
    x_norm: &[[f32; NN_INPUT_DIM]],
    samples: &[ValueSample],
    indices: &[usize],
    huber_delta: f32,
) -> NetGrads {
    let mut g = NetGrads::zeros();
    let mut h1 = [0.0f32; NN_H1];
    let mut dh1_dz1 = [0.0f32; NN_H1];
    let mut h2 = [0.0f32; NN_H2];
    let mut dh2_dz2 = [0.0f32; NN_H2];
    let mut d_h2 = [0.0f32; NN_H2];
    let mut d_h1 = [0.0f32; NN_H1];

    for &idx in indices {
        let x = &x_norm[idx];
        let target = samples[idx].y;
        let w = samples[idx].weight.max(1e-4);

        // Forward layer 1
        for o in 0..NN_H1 {
            let row = o * NN_INPUT_DIM;
            let mut acc = net.b1[o];
            for i in 0..NN_INPUT_DIM {
                acc += net.w1[row + i] * x[i];
            }
            let (y, dy) = silu_with_grad(acc);
            h1[o] = y;
            dh1_dz1[o] = dy;
        }

        // Forward layer 2
        for o in 0..NN_H2 {
            let row = o * NN_H1;
            let mut acc = net.b2[o];
            for i in 0..NN_H1 {
                acc += net.w2[row + i] * h1[i];
            }
            let (y, dy) = silu_with_grad(acc);
            h2[o] = y;
            dh2_dz2[o] = dy;
        }

        // Forward output
        let mut z3 = net.b3;
        for i in 0..NN_H2 {
            z3 += net.w3[i] * h2[i];
        }
        let th = z3.tanh();
        let pred = NN_OUTPUT_SCALE * th;

        // Weighted Huber loss derivative dL/dpred
        let diff = pred - target;
        let dl_dpred = if diff.abs() <= huber_delta {
            w * diff
        } else {
            w * huber_delta * diff.signum()
        };
        let dl_dz3 = dl_dpred * NN_OUTPUT_SCALE * (1.0 - th * th);

        g.b3 += dl_dz3;
        for i in 0..NN_H2 {
            g.w3[i] += dl_dz3 * h2[i];
            d_h2[i] = dl_dz3 * net.w3[i] * dh2_dz2[i];
        }

        d_h1.fill(0.0);
        for o in 0..NN_H2 {
            let dz2 = d_h2[o];
            g.b2[o] += dz2;
            let row = o * NN_H1;
            for i in 0..NN_H1 {
                g.w2[row + i] += dz2 * h1[i];
                d_h1[i] += dz2 * net.w2[row + i];
            }
        }

        for o in 0..NN_H1 {
            let dz1 = d_h1[o] * dh1_dz1[o];
            g.b1[o] += dz1;
            let row = o * NN_INPUT_DIM;
            for i in 0..NN_INPUT_DIM {
                g.w1[row + i] += dz1 * x[i];
            }
        }

        g.weight_sum += w;
    }

    g
}

fn compute_batch_grad_parallel(
    net: &ValueNet,
    x_norm: &[[f32; NN_INPUT_DIM]],
    samples: &[ValueSample],
    batch_idx: &[usize],
    huber_delta: f32,
    threads: usize,
) -> NetGrads {
    let n = batch_idx.len();
    let use_threads = threads.min((n / 64).max(1));
    if use_threads <= 1 {
        let mut g = compute_chunk_grad(net, x_norm, samples, batch_idx, huber_delta);
        if g.weight_sum > 1e-8 {
            g.scale(1.0 / g.weight_sum);
        }
        return g;
    }

    let chunk_sz = (n + use_threads - 1) / use_threads;
    let partials: Vec<NetGrads> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(use_threads);
        for chunk in batch_idx.chunks(chunk_sz) {
            handles.push(s.spawn(move || {
                compute_chunk_grad(net, x_norm, samples, chunk, huber_delta)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut total = NetGrads::zeros();
    for p in &partials {
        total.accumulate(p);
    }
    if total.weight_sum > 1e-8 {
        total.scale(1.0 / total.weight_sum);
    }
    total
}

struct AdamState {
    m_w1: Vec<f32>,
    v_w1: Vec<f32>,
    m_b1: Vec<f32>,
    v_b1: Vec<f32>,
    m_w2: Vec<f32>,
    v_w2: Vec<f32>,
    m_b2: Vec<f32>,
    v_b2: Vec<f32>,
    m_w3: Vec<f32>,
    v_w3: Vec<f32>,
    m_b3: f32,
    v_b3: f32,
}

impl AdamState {
    fn new() -> Self {
        Self {
            m_w1: vec![0.0; NN_H1 * NN_INPUT_DIM],
            v_w1: vec![0.0; NN_H1 * NN_INPUT_DIM],
            m_b1: vec![0.0; NN_H1],
            v_b1: vec![0.0; NN_H1],
            m_w2: vec![0.0; NN_H2 * NN_H1],
            v_w2: vec![0.0; NN_H2 * NN_H1],
            m_b2: vec![0.0; NN_H2],
            v_b2: vec![0.0; NN_H2],
            m_w3: vec![0.0; NN_H2],
            v_w3: vec![0.0; NN_H2],
            m_b3: 0.0,
            v_b3: 0.0,
        }
    }

    fn step(&mut self, net: &mut ValueNet, g: &NetGrads, lr: f32, wd: f32, step: usize) {
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        let t = step as i32;
        let bc1 = 1.0 - BETA1.powi(t);
        let bc2 = 1.0 - BETA2.powi(t);

        let update_slice = |params: &mut [f32],
                            grads: &[f32],
                            m: &mut [f32],
                            v: &mut [f32],
                            decay: f32| {
            for i in 0..params.len() {
                let gi = grads[i].clamp(-2.0, 2.0);
                m[i] = BETA1 * m[i] + (1.0 - BETA1) * gi;
                v[i] = BETA2 * v[i] + (1.0 - BETA2) * gi * gi;
                let mh = m[i] / bc1;
                let vh = v[i] / bc2;
                params[i] -= lr * (mh / (vh.sqrt() + EPS) + decay * params[i]);
            }
        };

        update_slice(&mut net.w1, &g.w1, &mut self.m_w1, &mut self.v_w1, wd);
        update_slice(&mut net.b1, &g.b1, &mut self.m_b1, &mut self.v_b1, 0.0);
        update_slice(&mut net.w2, &g.w2, &mut self.m_w2, &mut self.v_w2, wd);
        update_slice(&mut net.b2, &g.b2, &mut self.m_b2, &mut self.v_b2, 0.0);
        update_slice(&mut net.w3, &g.w3, &mut self.m_w3, &mut self.v_w3, wd);

        let gb3 = g.b3.clamp(-2.0, 2.0);
        self.m_b3 = BETA1 * self.m_b3 + (1.0 - BETA1) * gb3;
        self.v_b3 = BETA2 * self.v_b3 + (1.0 - BETA2) * gb3 * gb3;
        net.b3 -= lr * ((self.m_b3 / bc1) / ((self.v_b3 / bc2).sqrt() + EPS));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_value_net_learns_nonlinear_target() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(77);
        let mut samples = Vec::with_capacity(4000);
        for _ in 0..4000 {
            let mut x = [0.0f32; NN_INPUT_DIM];
            for v in &mut x {
                *v = rng.gen_range(-1.0..1.0);
            }
            // Nonlinear interaction mimicking equity * spr * is_ip + draw_potential
            let y = (0.45 * x[0] * x[1] + 0.30 * x[2].sin() - 0.25 * x[3] * x[3] + 0.15 * x[4])
                .clamp(-1.0, 1.0);
            samples.push(ValueSample { x, y, weight: 1.0 });
        }
        let cfg = TrainConfig {
            epochs: 35,
            batch_size: 256,
            lr: 5e-3,
            weight_decay: 1e-4,
            huber_delta: 0.3,
            threads: 4,
            seed: 99,
        };
        let net = ValueNet::train("synthetic_test", &samples, &cfg);
        assert!(
            net.val_r2 > 0.85,
            "Expected R^2 > 0.85 on synthetic nonlinear target, got R^2={:.3}, RMSE={:.4}",
            net.val_r2,
            net.val_rmse
        );
    }
}
