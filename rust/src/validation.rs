//! Validation utilities (pure Rust): expected max Sharpe, DSR, PBO/CSCV,
//! circular block-bootstrap Monte Carlo.

use crate::metrics;

const SQRT2: f64 = std::f64::consts::SQRT_2;

fn norm_cdf(x: f64) -> f64 { 0.5 * (1.0 + libm::erf(x / SQRT2)) }

/// Acklam inverse normal CDF approximation (|err| < 1.15e-9).
fn norm_inv(p: f64) -> f64 {
    if p <= 0.0 { return f64::NEG_INFINITY; }
    if p >= 1.0 { return f64::INFINITY; }
    const A: [f64; 6] = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    const B: [f64; 5] = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                         6.680131188771972e+01, -1.328068155288572e+01];
    const C: [f64; 6] = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    const D: [f64; 4] = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
    let plow = 0.02425;
    let phigh = 1.0 - plow;
    if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0]*q+C[1])*q+C[2])*q+C[3])*q+C[4])*q+C[5]) / ((((D[0]*q+D[1])*q+D[2])*q+D[3])*q+1.0)
    } else if p <= phigh {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0]*r+A[1])*r+A[2])*r+A[3])*r+A[4])*r+A[5]) * q / (((((B[0]*r+B[1])*r+B[2])*r+B[3])*r+B[4])*r+1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0]*q+C[1])*q+C[2])*q+C[3])*q+C[4])*q+C[5]) / ((((D[0]*q+D[1])*q+D[2])*q+D[3])*q+1.0)
    }
}

pub fn expected_max_sharpe(var_sr: f64, n_trials: i64, mean_sharpe: f64) -> f64 {
    if n_trials <= 1 || var_sr <= 0.0 { return mean_sharpe; }
    let nt = n_trials as f64;
    let gamma = 0.5772156649015329;
    let q1 = norm_inv(1.0 - 1.0 / nt);
    let q2 = norm_inv(1.0 - 1.0 / (nt * std::f64::consts::E));
    mean_sharpe + var_sr.sqrt() * ((1.0 - gamma) * q1 + gamma * q2)
}

pub fn deflated_sharpe(returns: &[f64], n_trials: i64, var_sr: f64, skew_in: f64, kurt_in: f64, use_skew: bool, use_kurt: bool) -> [f64; 7] {
    // dsr, sr_hat, sr0, skew, kurt, n_obs, sufficient
    let v: Vec<f64> = returns.iter().copied().filter(|x| x.is_finite()).collect();
    let n = v.len();
    let mut out = [f64::NAN; 7];
    out[5] = n as f64;
    if n < 3 { return out; }
    let mean = v.iter().sum::<f64>() / n as f64;
    let mut ss = 0.0;
    for x in &v { let d = *x - mean; ss += d * d; }
    let sd = (ss / (n - 1) as f64).sqrt();
    if sd <= 1e-12 { out[1] = 0.0; return out; }
    let sr_hat = mean / sd;
    let skew = if use_skew { skew_in } else {
        let mut m3 = 0.0;
        for x in &v { let d = *x - mean; m3 += d * d * d; }
        (m3 / n as f64) / sd.powi(3)
    };
    let kurt = if use_kurt { kurt_in } else {
        let mut m4 = 0.0;
        for x in &v { let d = *x - mean; m4 += d * d * d * d; }
        (m4 / n as f64) / sd.powi(4)
    };
    let sr0 = if var_sr > 0.0 && n_trials > 1 { expected_max_sharpe(var_sr, n_trials, 0.0) } else { 0.0 };
    let denom = (1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * sr_hat * sr_hat).max(1e-12).sqrt();
    let z = (sr_hat - sr0) * ((n as f64 - 1.0).max(1.0)).sqrt() / denom;
    let dsr = norm_cdf(z).clamp(0.0, 1.0);
    out[0] = dsr; out[1] = sr_hat; out[2] = sr0; out[3] = skew; out[4] = kurt; out[6] = 1.0;
    out
}

#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64) }
    fn next_usize(&mut self, n: usize) -> usize { if n == 0 { 0 } else { (self.next_u64() % n as u64) as usize } }
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 { return f64::NAN; }
    if n == 1 { return sorted[0]; }
    let pos = (n as f64 - 1.0) * q;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn percentile(v: &[f64], q: f64) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    quantile_sorted(&s, q)
}

/// Circular block bootstrap MC. out_stats: n_paths,n_days,block,seed,
/// sharpe_p05,p50,p95,return_pct_p05,p50,p95,mdd_p50,mdd_p95,prob_positive
pub fn monte_carlo(rets: &[f64], n_paths: usize, block: usize, seed: u64, sample_paths: usize,
                  out_stats: &mut [f64; 13], out_samples: &mut [f64]) {
    let n = rets.len();
    *out_stats = [0.0; 13];
    if n < 2 || n_paths < 1 { return; }
    let block = block.max(1).min(n).max(1);
    let n_blocks = (n + block - 1) / block;
    let mut rng = Rng(seed);
    let mut sharpes = Vec::with_capacity(n_paths);
    let mut totals = Vec::with_capacity(n_paths);
    let mut mdds = Vec::with_capacity(n_paths);
    let mut curves = vec![0.0f64; n_paths * n];
    for p in 0..n_paths {
        let mut path = vec![0.0f64; n];
        for b in 0..n_blocks {
            let start = rng.next_usize(n);
            let base = b * block;
            for off in 0..block {
                let idx = base + off;
                if idx >= n { break; }
                path[idx] = rets[(start + off) % n];
            }
        }
        let mean = path.iter().sum::<f64>() / n as f64;
        let mut ss = 0.0;
        for x in &path { let d = *x - mean; ss += d * d; }
        let sd = (ss / (n - 1) as f64).sqrt();
        let sr = if sd > 0.0 { mean / sd * 252.0f64.sqrt() } else { 0.0 };
        sharpes.push(sr);
        let mut eq = 1.0f64;
        let mut peak = 1.0f64;
        let mut mdd = 0.0f64;
        for i in 0..n {
            let r = (1.0 + path[i]).clamp(0.001, 11.0);
            eq *= r;
            curves[p * n + i] = eq;
            if eq > peak { peak = eq; }
            let dd = if peak != 0.0 { (1.0 - eq / peak) * 100.0 } else { 0.0 };
            if dd > mdd { mdd = dd; }
        }
        totals.push(eq - 1.0);
        mdds.push(mdd);
    }
    out_stats[0] = n_paths as f64;
    out_stats[1] = n as f64;
    out_stats[2] = block as f64;
    out_stats[3] = seed as f64;
    out_stats[4] = percentile(&sharpes, 0.05);
    out_stats[5] = percentile(&sharpes, 0.50);
    out_stats[6] = percentile(&sharpes, 0.95);
    out_stats[7] = percentile(&totals, 0.05) * 100.0;
    out_stats[8] = percentile(&totals, 0.50) * 100.0;
    out_stats[9] = percentile(&totals, 0.95) * 100.0;
    out_stats[10] = percentile(&mdds, 0.50);
    out_stats[11] = percentile(&mdds, 0.95);
    out_stats[12] = totals.iter().filter(|x| **x > 0.0).count() as f64 / n_paths as f64;
    if sample_paths > 0 && !out_samples.is_empty() {
        let k = sample_paths.min(n_paths).min(out_samples.len() / n);
        let mut idx: Vec<usize> = (0..n_paths).collect();
        for i in 0..k {
            let j = i + rng.next_usize(n_paths - i);
            idx.swap(i, j);
        }
        for i in 0..k {
            let src = idx[i] * n;
            out_samples[i * n..(i + 1) * n].copy_from_slice(&curves[src..src + n]);
        }
    }
}

fn col_sharpes(mat: &[f64], rows: &[usize], t: usize, n_trials: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_trials];
    for j in 0..n_trials {
        let mut vals = Vec::new();
        for &r in rows {
            let v = mat[r * n_trials + j];
            if v.is_finite() { vals.push(v); }
        }
        if vals.len() < 2 { continue; }
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let mut ss = 0.0;
        for x in &vals { let d = *x - mean; ss += d * d; }
        let sd = (ss / (vals.len() - 1) as f64).sqrt();
        if sd > 0.0 { out[j] = mean / sd; }
    }
    let _ = t;
    out
}

fn median(v: &[f64]) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() { return f64::NAN; }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) }
}

fn gen_combos(s: usize, k: usize, start: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
    if cur.len() == k { out.push(cur.clone()); return; }
    for i in start..=s - (k - cur.len()) {
        cur.push(i);
        gen_combos(s, k, i + 1, cur, out);
        cur.pop();
    }
}

/// out: pbo,n_trials,n_days,n_splits,n_combos,mean_logit,median_logit,lambda_median
pub fn pbo_cscv(mat: &[f64], t: usize, n_trials: usize, n_splits: i64, purge: usize, embargo: usize,
               max_combos: usize, seed: u64, out: &mut [f64; 8]) {
    *out = [f64::NAN; 8];
    out[1] = n_trials as f64; out[2] = t as f64;
    let mut s = n_splits;
    if s % 2 != 0 { s -= 1; }
    out[3] = s as f64;
    if s < 2 || s as usize > t || n_trials < 2 { out[0] = f64::NAN; return; }
    let s_us = s as usize;
    let edges: Vec<usize> = (0..=s_us).map(|i| (i * t) / s_us).collect();
    let mut combos = Vec::new();
    let mut cur = Vec::new();
    gen_combos(s_us, s_us / 2, 0, &mut cur, &mut combos);
    if combos.len() > max_combos {
        let mut rng = Rng(seed);
        let mut idx: Vec<usize> = (0..combos.len()).collect();
        for i in 0..max_combos {
            let j = i + rng.next_usize(combos.len() - i);
            idx.swap(i, j);
        }
        let mut picked: Vec<usize> = idx[..max_combos].to_vec();
        picked.sort_unstable();
        combos = picked.into_iter().map(|i| combos[i].clone()).collect();
    }
    let mut logits = Vec::new();
    let mut lambdas = Vec::new();
    for combo in &combos {
        let in_set: Vec<bool> = (0..s_us).map(|i| combo.contains(&i)).collect();
        let mut is_days = Vec::new();
        let mut oos_days = Vec::new();
        for block in 0..s_us {
            for d in edges[block]..edges[block + 1] {
                if in_set[block] { is_days.push(d); } else { oos_days.push(d); }
            }
        }
        if purge > 0 || embargo > 0 {
            let mut keep = vec![true; is_days.len()];
            for block in 0..s_us {
                if !in_set[block] { continue; }
                let start = edges[block];
                let end = edges[block + 1] - 1;
                for (ii, &d) in is_days.iter().enumerate() {
                    if purge > 0 && d < start && d >= start.saturating_sub(purge) { keep[ii] = false; }
                    if embargo > 0 && d > end && d <= end + embargo { keep[ii] = false; }
                }
            }
            let mut kd = Vec::new();
            for (i, &d) in is_days.iter().enumerate() { if keep[i] { kd.push(d); } }
            is_days = kd;
        }
        if is_days.len() < 2 || oos_days.len() < 2 { continue; }
        let sr_is = col_sharpes(mat, &is_days, t, n_trials);
        let mut best = usize::MAX;
        let mut best_v = f64::NEG_INFINITY;
        for j in 0..n_trials {
            if sr_is[j].is_finite() && (best == usize::MAX || sr_is[j] > best_v) { best_v = sr_is[j]; best = j; }
        }
        if best == usize::MAX { continue; }
        let sr_oos = col_sharpes(mat, &oos_days, t, n_trials);
        let oos_val = sr_oos[best];
        if !oos_val.is_finite() { continue; }
        let mut rank = 0usize;
        let mut n_ok = 0usize;
        for j in 0..n_trials {
            if sr_oos[j].is_finite() {
                n_ok += 1;
                if sr_oos[j] <= oos_val { rank += 1; }
            }
        }
        let mut omega = rank as f64 / (n_ok as f64 + 1.0);
        omega = omega.clamp(1e-9, 1.0 - 1e-9);
        let logit = (omega / (1.0 - omega)).ln();
        logits.push(logit);
        let med = median(&sr_oos);
        lambdas.push(oos_val - med);
    }
    if logits.is_empty() { return; }
    let n = logits.len();
    out[0] = logits.iter().filter(|x| **x <= 0.0).count() as f64 / n as f64;
    out[4] = n as f64;
    out[5] = logits.iter().sum::<f64>() / n as f64;
    out[6] = median(&logits);
    out[7] = median(&lambdas);
}

// C ABI
#[inline] unsafe fn s_f64<'a>(p: *const f64, n: usize) -> &'a [f64] { std::slice::from_raw_parts(p, n) }
#[inline] unsafe fn m_f64<'a>(p: *mut f64, n: usize) -> &'a mut [f64] { std::slice::from_raw_parts_mut(p, n) }

#[no_mangle] pub unsafe extern "C" fn kbt_val_expected_max_sharpe(var_sr: f64, n_trials: i64, mean: f64, out: *mut f64) { *out = expected_max_sharpe(var_sr, n_trials, mean); }
#[no_mangle] pub unsafe extern "C" fn kbt_val_dsr(returns: *const f64, n: usize, n_trials: i64, var_sr: f64, skew_in: f64, kurt_in: f64, use_skew: i32, use_kurt: i32, out: *mut f64) {
    let r = deflated_sharpe(s_f64(returns, n), n_trials, var_sr, skew_in, kurt_in, use_skew != 0, use_kurt != 0);
    m_f64(out, 7).copy_from_slice(&r);
}
#[no_mangle] pub unsafe extern "C" fn kbt_val_monte_carlo(rets: *const f64, n: usize, n_paths: usize, block: usize, seed: u64, sample_paths: usize, out_stats: *mut f64, out_samples: *mut f64) {
    let mut st = [0.0f64; 13];
    let cap = if sample_paths > 0 { sample_paths.min(n_paths) * n } else { 0 };
    let samples: &mut [f64] = if out_samples.is_null() || cap == 0 { &mut [] } else { std::slice::from_raw_parts_mut(out_samples, cap) };
    monte_carlo(s_f64(rets, n), n_paths, block, seed, sample_paths, &mut st, samples);
    m_f64(out_stats, 13).copy_from_slice(&st);
}
#[no_mangle] pub unsafe extern "C" fn kbt_val_pbo(mat: *const f64, t: usize, n_trials: usize, n_splits: i64, purge: usize, embargo: usize, max_combos: usize, seed: u64, out: *mut f64) {
    let mut st = [0.0f64; 8];
    pbo_cscv(s_f64(mat, t * n_trials), t, n_trials, n_splits, purge, embargo, max_combos, seed, &mut st);
    m_f64(out, 8).copy_from_slice(&st);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dsr_and_mc() {
        let r: Vec<f64> = (0..250).map(|i| ((i as f64 * 0.37).sin()) * 0.01 + 0.001).collect();
        let d = deflated_sharpe(&r, 10, 0.01, 0.0, 3.0, false, false);
        assert!(d[0] >= 0.0 && d[0] <= 1.0 && d[6] == 1.0);
        assert!(expected_max_sharpe(0.01, 10, 0.0) > 0.0);
        let mut st = [0.0; 13];
        let mut smp = vec![0.0; 5 * 250];
        monte_carlo(&r, 100, 16, 7, 5, &mut st, &mut smp);
        assert_eq!(st[0], 100.0);
        assert!(smp[0] > 0.0);
    }
}
