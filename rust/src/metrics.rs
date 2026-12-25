//! Performance metrics (pure Rust), matching `kolibribt/metrics.py`.

fn nan() -> f64 { f64::NAN }

fn finite_values(x: &[f64]) -> Vec<f64> {
    x.iter().copied().filter(|v| v.is_finite()).collect()
}

fn mean_sd(x: &[f64], ddof: i64) -> (f64, f64) {
    let n = x.len();
    if n == 0 { return (nan(), nan()); }
    let mut s = 0.0;
    for v in x { s += *v; }
    let mean = s / n as f64;
    let denom = n as i64 - ddof;
    if denom <= 0 { return (mean, nan()); }
    let mut ss = 0.0;
    for v in x { let d = *v - mean; ss += d * d; }
    (mean, (ss / denom as f64).sqrt())
}

pub fn daily_returns(eq: &[f64], base: f64, out: &mut [f64]) {
    let n = eq.len();
    for i in 0..n {
        let prev = if i == 0 { base } else { eq[i - 1] };
        let r = if prev != 0.0 { eq[i] / prev - 1.0 } else { 0.0 };
        out[i] = if r.is_finite() { r } else { 0.0 };
    }
}

pub fn sharpe(x: &[f64], periods: f64, rf: f64) -> f64 {
    let v: Vec<f64> = finite_values(x).into_iter().map(|a| a - rf).collect();
    if v.len() < 2 { return nan(); }
    let (mean, sd) = mean_sd(&v, 1);
    if sd == 0.0 {
        return if mean == 0.0 { 0.0 } else { nan() };
    }
    mean / sd * periods.sqrt()
}

pub fn sortino(x: &[f64], periods: f64) -> f64 {
    let v = finite_values(x);
    if v.len() < 2 { return nan(); }
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let mut ss = 0.0;
    for a in &v { let m = if *a < 0.0 { *a } else { 0.0 }; ss += m * m; }
    let downside = (ss / v.len() as f64).sqrt() * periods.sqrt();
    if downside == 0.0 {
        return if mean == 0.0 { 0.0 } else { nan() };
    }
    mean * periods / downside
}

pub fn max_drawdown(eq: &[f64]) -> f64 {
    if eq.is_empty() { return 0.0; }
    let mut peak = eq[0];
    let mut min_dd = 0.0f64;
    for &v in eq {
        if v > peak { peak = v; }
        let dd = if peak != 0.0 { v / peak - 1.0 } else { 0.0 };
        if !dd.is_nan() && dd < min_dd { min_dd = dd; }
    }
    let mdd = min_dd.abs() * 100.0;
    if mdd.is_finite() { mdd } else { 0.0 }
}

pub fn drawdown_duration(eq: &[f64]) -> i64 {
    let n = eq.len();
    if n == 0 { return 0; }
    let mut peak = vec![0.0f64; n];
    let mut p = eq[0];
    for i in 0..n { if eq[i] > p { p = eq[i]; } peak[i] = p; }
    let mut best = 0i64;
    let mut i = 1usize;
    while i < n {
        if eq[i] >= peak[i - 1] { i += 1; continue; }
        let start = i - 1;
        let mut j = i;
        while j < n && eq[j] < peak[start] { j += 1; }
        let d = (j - start) as i64;
        if d > best { best = d; }
        i = if j == n { j } else { j + 1 };
    }
    let _ = p;
    best
}

pub fn calmar(eq: &[f64], periods: f64) -> f64 {
    let n = eq.len();
    if n < 2 || eq[n - 1] <= 0.0 || eq[0] <= 0.0 { return nan(); }
    let mdd = max_drawdown(eq) / 100.0;
    if mdd == 0.0 { return nan(); }
    let ann = (eq[n - 1] / eq[0]).powf(periods / (n - 1).max(1) as f64) - 1.0;
    if ann.is_finite() { ann / mdd } else { nan() }
}

pub fn total_return(eq: &[f64]) -> f64 {
    if eq.is_empty() { return 0.0; }
    (eq[eq.len() - 1] - 1.0) * 100.0
}

pub fn cagr(eq: &[f64], periods: f64) -> f64 {
    let n = eq.len();
    if n < 2 || eq[n - 1] <= 0.0 || eq[0] <= 0.0 { return nan(); }
    let v = (eq[n - 1] / eq[0]).powf(periods / (n - 1) as f64) - 1.0;
    if v.is_finite() { v } else { nan() }
}

pub fn profit_factor(pnls: &[f64]) -> f64 {
    let v = finite_values(pnls);
    if v.is_empty() { return nan(); }
    let mut gw = 0.0;
    let mut gl = 0.0;
    for x in &v {
        if *x > 0.0 { gw += *x; } else if *x < 0.0 { gl -= *x; }
    }
    if gl > 0.0 { gw / gl } else if gw <= 0.0 { 0.0 } else { nan() }
}

/// Output: trades, win_rate, profit_factor, expectancy, avg_trade, avg_win,
/// avg_loss, gross_win, gross_loss, net, top_trade_frac.
pub fn trade_stats(pnls: &[f64], out: &mut [f64; 11]) {
    let v = finite_values(pnls);
    let n = v.len();
    if n == 0 {
        *out = [0.0, nan(), nan(), nan(), nan(), nan(), nan(), 0.0, 0.0, 0.0, nan()];
        return;
    }
    let mut wins = Vec::new();
    let mut losses = Vec::new();
    let mut net = 0.0;
    let mut gw = 0.0;
    let mut gl = 0.0;
    let mut top = f64::NEG_INFINITY;
    for x in &v {
        net += *x;
        if *x > top { top = *x; }
        if *x > 0.0 { wins.push(*x); gw += *x; }
        else if *x < 0.0 { losses.push(*x); gl += -*x; }
    }
    let mean = net / n as f64;
    let avg_win = if wins.is_empty() { nan() } else { wins.iter().sum::<f64>() / wins.len() as f64 };
    let avg_loss = if losses.is_empty() { nan() } else { losses.iter().sum::<f64>() / losses.len() as f64 };
    out[0] = n as f64;
    out[1] = wins.len() as f64 / n as f64;
    out[2] = profit_factor(&v);
    out[3] = mean;
    out[4] = mean;
    out[5] = avg_win;
    out[6] = avg_loss;
    out[7] = gw;
    out[8] = gl;
    out[9] = net;
    out[10] = if net > 0.0 { top / net } else { nan() };
}

/// Output: skew, kurtosis, var95_pct, cvar95_pct, best_day_pct, worst_day_pct.
pub fn distribution_stats(returns: &[f64], out: &mut [f64; 6]) {
    let v = finite_values(returns);
    if v.is_empty() {
        *out = [nan(), nan(), nan(), nan(), nan(), nan()];
        return;
    }
    let n = v.len();
    let mut mean = 0.0;
    for x in &v { mean += *x; }
    mean /= n as f64;
    let sd = if n > 1 { mean_sd(&v, 1).1 } else { 0.0 };
    if n > 1 && sd > 0.0 {
        let mut m3 = 0.0;
        let mut m4 = 0.0;
        for x in &v { let d = *x - mean; m3 += d * d * d; m4 += d * d * d * d; }
        out[0] = (m3 / n as f64) / sd.powi(3);
        out[1] = (m4 / n as f64) / sd.powi(4);
    } else {
        out[0] = nan();
        out[1] = nan();
    }
    let mut sorted = v.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = (n as f64 - 1.0) * 0.05;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - lo as f64;
    let q5 = sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    let tail: Vec<f64> = sorted.iter().copied().filter(|x| *x <= q5).collect();
    let cvar = if tail.is_empty() { q5 } else { tail.iter().sum::<f64>() / tail.len() as f64 };
    out[2] = q5 * 100.0;
    out[3] = cvar * 100.0;
    out[4] = *sorted.last().unwrap() * 100.0;
    out[5] = sorted[0] * 100.0;
}

/// Output: alpha_pct, beta, correlation, information_ratio.
pub fn alpha_beta(r: &[f64], b: &[f64], periods: f64, out: &mut [f64; 4]) {
    *out = [nan(), nan(), nan(), nan()];
    let n = r.len().min(b.len());
    let mut rr = Vec::new();
    let mut bb = Vec::new();
    for i in 0..n {
        if r[i].is_finite() && b[i].is_finite() { rr.push(r[i]); bb.push(b[i]); }
    }
    let m = rr.len();
    if m < 3 { return; }
    let (mb, var_b) = mean_sd(&bb, 1);
    let var_b = var_b * var_b;
    if var_b <= 0.0 { return; }
    let (mr, _) = mean_sd(&rr, 1);
    let mut cov = 0.0;
    for i in 0..m { cov += (rr[i] - mr) * (bb[i] - mb); }
    cov /= (m - 1) as f64;
    let beta = cov / var_b;
    let alpha_daily = mr - beta * mb;
    let alpha_ann = if alpha_daily > -1.0 { ((1.0 + alpha_daily).powf(periods) - 1.0) * 100.0 } else { nan() };
    let (_, sd_r) = mean_sd(&rr, 1);
    let sd_b = var_b.sqrt();
    let corr = if sd_r > 0.0 && sd_b > 0.0 { cov / (sd_r * sd_b) } else { nan() };
    let active: Vec<f64> = (0..m).map(|i| rr[i] - bb[i]).collect();
    let (ma, sd_a) = mean_sd(&active, 1);
    let ir = if sd_a > 0.0 { ma / sd_a * periods.sqrt() } else { nan() };
    *out = [alpha_ann, beta, corr, ir];
}

// C ABI
#[inline] unsafe fn s_f64<'a>(p: *const f64, n: usize) -> &'a [f64] { std::slice::from_raw_parts(p, n) }
#[inline] unsafe fn m_f64<'a>(p: *mut f64, n: usize) -> &'a mut [f64] { std::slice::from_raw_parts_mut(p, n) }

#[no_mangle] pub unsafe extern "C" fn kbt_metric_daily_returns(eq: *const f64, n: usize, base: f64, out: *mut f64) { daily_returns(s_f64(eq, n), base, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_metric_sharpe(x: *const f64, n: usize, periods: f64, rf: f64, out: *mut f64) { *out = sharpe(s_f64(x, n), periods, rf); }
#[no_mangle] pub unsafe extern "C" fn kbt_metric_sortino(x: *const f64, n: usize, periods: f64, out: *mut f64) { *out = sortino(s_f64(x, n), periods); }
#[no_mangle] pub unsafe extern "C" fn kbt_metric_max_drawdown(eq: *const f64, n: usize, out: *mut f64) { *out = max_drawdown(s_f64(eq, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_metric_drawdown_duration(eq: *const f64, n: usize) -> i64 { drawdown_duration(s_f64(eq, n)) }
#[no_mangle] pub unsafe extern "C" fn kbt_metric_calmar(eq: *const f64, n: usize, periods: f64, out: *mut f64) { *out = calmar(s_f64(eq, n), periods); }
#[no_mangle] pub unsafe extern "C" fn kbt_metric_total_return(eq: *const f64, n: usize, out: *mut f64) { *out = total_return(s_f64(eq, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_metric_cagr(eq: *const f64, n: usize, periods: f64, out: *mut f64) { *out = cagr(s_f64(eq, n), periods); }
#[no_mangle] pub unsafe extern "C" fn kbt_metric_profit_factor(pnls: *const f64, n: usize, out: *mut f64) { *out = profit_factor(s_f64(pnls, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_metric_trade_stats(pnls: *const f64, n: usize, out: *mut f64) {
    let mut o = [0.0f64; 11];
    trade_stats(s_f64(pnls, n), &mut o);
    let dst = m_f64(out, 11);
    dst.copy_from_slice(&o);
}
#[no_mangle] pub unsafe extern "C" fn kbt_metric_distribution_stats(ret: *const f64, n: usize, out: *mut f64) {
    let mut o = [0.0f64; 6];
    distribution_stats(s_f64(ret, n), &mut o);
    let dst = m_f64(out, 6);
    dst.copy_from_slice(&o);
}
#[no_mangle] pub unsafe extern "C" fn kbt_metric_alpha_beta(r: *const f64, nr: usize, b: *const f64, nb: usize, periods: f64, out: *mut f64) {
    let mut o = [0.0f64; 4];
    alpha_beta(s_f64(r, nr), s_f64(b, nb), periods, &mut o);
    let dst = m_f64(out, 4);
    dst.copy_from_slice(&o);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn basics() {
        let eq = [1.0, 1.1, 1.05, 1.2];
        assert!((max_drawdown(&eq) - 4.545454545).abs() < 1e-6);
        let mut out = [0.0; 4];
        daily_returns(&eq, 1.0, &mut out);
        assert!((out[1] - 0.1).abs() < 1e-12);
        assert!((total_return(&eq) - 20.0).abs() < 1e-12);
        let mut ts = [0.0; 11];
        trade_stats(&[10.0, -5.0, 20.0], &mut ts);
        assert!((ts[1] - 2.0 / 3.0).abs() < 1e-12);
    }
}
