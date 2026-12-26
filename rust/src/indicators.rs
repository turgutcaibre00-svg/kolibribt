//! Technical indicators (pure Rust), matching `kolibribt/indicators.py`.

#[inline]
fn nan_vec(n: usize) -> Vec<f64> {
    vec![f64::NAN; n]
}

pub fn shift_core(x: &[f64], period: i64, out: &mut [f64]) {
    for v in out.iter_mut() { *v = f64::NAN; }
    if period < 0 { return; }
    let p = period as usize;
    if p >= x.len() { return; }
    for i in p..x.len() {
        out[i] = x[i - p];
    }
}

pub fn diff_core(x: &[f64], period: i64, out: &mut [f64]) {
    let n = x.len();
    shift_core(x, period, out);
    for i in 0..n {
        out[i] = x[i] - out[i];
    }
}

pub fn change_core(x: &[f64], period: i64, out: &mut [f64]) {
    let n = x.len();
    let mut prev = vec![f64::NAN; n];
    shift_core(x, period, &mut prev);
    for i in 0..n {
        out[i] = if prev[i] != 0.0 && !prev[i].is_nan() {
            x[i] / prev[i] - 1.0
        } else {
            f64::NAN
        };
    }
}

pub fn rolling_mean_core(x: &[f64], window: i64, out: &mut [f64]) {
    let n = x.len();
    for v in out.iter_mut() { *v = f64::NAN; }
    let w = window;
    if w < 1 || w as usize > n { return; }
    let w = w as usize;
    let mut s = 0.0;
    let mut cnt = 0usize;
    for i in 0..n {
        let v = x[i];
        if !v.is_nan() {
            s += v;
            cnt += 1;
        }
        if i >= w {
            let old = x[i - w];
            if !old.is_nan() {
                s -= old;
                cnt -= 1;
            }
        }
        if cnt == w {
            out[i] = s / (w as f64);
        }
    }
}

pub fn rolling_std_core(x: &[f64], window: i64, ddof: i64, out: &mut [f64]) {
    let n = x.len();
    for v in out.iter_mut() { *v = f64::NAN; }
    let w = window;
    if w < 1 || w as usize > n { return; }
    let w = w as usize;
    let denom = (w as i64 - ddof) as f64;
    if denom <= 0.0 { return; }
    for i in (w - 1)..n {
        let mut s = 0.0;
        let mut ok = true;
        for k in (i + 1 - w)..=i {
            let v = x[k];
            if v.is_nan() { ok = false; break; }
            s += v;
        }
        if !ok { continue; }
        let mean = s / (w as f64);
        let mut ss = 0.0;
        for k in (i + 1 - w)..=i {
            let d = x[k] - mean;
            ss += d * d;
        }
        out[i] = (ss / denom).sqrt();
    }
}

pub fn rolling_minmax_core(x: &[f64], window: i64, is_max: bool, out: &mut [f64]) {
    let n = x.len();
    for v in out.iter_mut() { *v = f64::NAN; }
    let w = window;
    if w < 1 || w as usize > n { return; }
    let w = w as usize;
    for i in (w - 1)..n {
        let mut m = x[i + 1 - w];
        let mut ok = !m.is_nan();
        for k in (i + 2 - w)..=i {
            let v = x[k];
            if v.is_nan() { ok = false; break; }
            if (is_max && v > m) || (!is_max && v < m) {
                m = v;
            }
        }
        if ok { out[i] = m; }
    }
}

pub fn zscore_core(x: &[f64], window: i64, out: &mut [f64]) {
    let n = x.len();
    let mut mu = vec![0.0; n];
    let mut sd = vec![0.0; n];
    rolling_mean_core(x, window, &mut mu);
    rolling_std_core(x, window, 0, &mut sd);
    for i in 0..n {
        out[i] = if !sd[i].is_nan() && sd[i] > 0.0 {
            (x[i] - mu[i]) / sd[i]
        } else {
            f64::NAN
        };
    }
}

pub fn ema_core(x: &[f64], period: i64, out: &mut [f64]) {
    let n = x.len();
    for v in out.iter_mut() { *v = f64::NAN; }
    if period < 1 { return; }
    let alpha = 2.0 / (period as f64 + 1.0);
    let mut started = false;
    let mut prev = 0.0f64;
    for i in 0..n {
        let v = x[i];
        if v.is_nan() { continue; }
        if !started {
            prev = v;
            started = true;
        } else {
            prev = alpha * v + (1.0 - alpha) * prev;
        }
        out[i] = prev;
    }
}

pub fn wma_core(x: &[f64], period: i64, out: &mut [f64]) {
    let n = x.len();
    for v in out.iter_mut() { *v = f64::NAN; }
    if period < 1 || period as usize > n { return; }
    let p = period as usize;
    let denom = (p * (p + 1)) as f64 / 2.0;
    for i in (p - 1)..n {
        let mut s = 0.0;
        let mut ok = true;
        let mut w = 1.0;
        for k in (i + 1 - p)..=i {
            let v = x[k];
            if v.is_nan() { ok = false; break; }
            s += v * w;
            w += 1.0;
        }
        if ok { out[i] = s / denom; }
    }
}

pub fn rsi_core(x: &[f64], period: i64, out: &mut [f64]) {
    let n = x.len();
    for v in out.iter_mut() { *v = f64::NAN; }
    if period < 1 || n <= period as usize { return; }
    let p = period as usize;
    let mut gain = 0.0;
    let mut loss = 0.0;
    for i in 1..=p {
        let d = x[i] - x[i - 1];
        if d > 0.0 { gain += d; } else { loss -= d; }
    }
    let mut avg_gain = gain / (p as f64);
    let mut avg_loss = loss / (p as f64);
    out[p] = if avg_loss > 0.0 {
        100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    } else {
        100.0
    };
    for i in (p + 1)..n {
        let d = x[i] - x[i - 1];
        let g = if d > 0.0 { d } else { 0.0 };
        let l = if d < 0.0 { -d } else { 0.0 };
        avg_gain = (avg_gain * ((p as f64) - 1.0) + g) / (p as f64);
        avg_loss = (avg_loss * ((p as f64) - 1.0) + l) / (p as f64);
        out[i] = if avg_loss > 0.0 {
            100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
        } else {
            100.0
        };
    }
}

pub fn true_range_core(h: &[f64], l: &[f64], c: &[f64], out: &mut [f64]) {
    let n = h.len();
    if n == 0 { return; }
    out[0] = h[0] - l[0];
    for i in 1..n {
        let a = h[i] - l[i];
        let b = (h[i] - c[i - 1]).abs();
        let d = (l[i] - c[i - 1]).abs();
        out[i] = if a.is_nan() || b.is_nan() || d.is_nan() {
            f64::NAN
        } else {
            a.max(b).max(d)
        };
    }
}

pub fn atr_core(h: &[f64], l: &[f64], c: &[f64], period: i64, out: &mut [f64]) {
    let n = h.len();
    for v in out.iter_mut() { *v = f64::NAN; }
    if period < 1 || n < period as usize { return; }
    let p = period as usize;
    let mut tr = vec![0.0; n];
    true_range_core(h, l, c, &mut tr);
    let mut s = 0.0;
    for i in 0..p { s += tr[i]; }
    let mut prev = s / (p as f64);
    out[p - 1] = prev;
    for i in p..n {
        prev = (prev * ((p as f64) - 1.0) + tr[i]) / (p as f64);
        out[i] = prev;
    }
}

pub fn vwap_core(price: &[f64], volume: &[f64], out: &mut [f64]) {
    let n = price.len();
    let mut pv = 0.0;
    let mut vv = 0.0;
    for i in 0..n {
        let p = price[i];
        let v = volume[i];
        if !p.is_nan() && !v.is_nan() {
            pv += p * v;
            vv += v;
        }
        out[i] = if vv != 0.0 { pv / vv } else { f64::NAN };
    }
}

pub fn bb_core(x: &[f64], window: i64, num_std: f64, upper: bool, out: &mut [f64]) {
    let n = x.len();
    let mut mu = vec![0.0; n];
    let mut sd = vec![0.0; n];
    rolling_mean_core(x, window, &mut mu);
    rolling_std_core(x, window, 0, &mut sd);
    for i in 0..n {
        out[i] = if upper { mu[i] + num_std * sd[i] } else { mu[i] - num_std * sd[i] };
    }
}

pub fn cross_core(a: &[f64], b: &[f64], above: bool, out: &mut [u8]) {
    let n = a.len();
    for v in out.iter_mut() { *v = 0; }
    if n == 0 { return; }
    for i in 1..n {
        let cond = if above {
            a[i] > b[i] && a[i - 1] <= b[i - 1]
        } else {
            a[i] < b[i] && a[i - 1] >= b[i - 1]
        };
        out[i] = cond as u8;
    }
}

pub fn clip_core(x: &[f64], lo: f64, hi: f64, out: &mut [f64]) {
    for i in 0..x.len() {
        let mut v = x[i];
        if v < lo { v = lo; }
        if v > hi { v = hi; }
        out[i] = v;
    }
}

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------
#[inline]
unsafe fn s_f64<'a>(p: *const f64, n: usize) -> &'a [f64] { std::slice::from_raw_parts(p, n) }
#[inline]
unsafe fn m_f64<'a>(p: *mut f64, n: usize) -> &'a mut [f64] { std::slice::from_raw_parts_mut(p, n) }
#[inline]
unsafe fn m_u8<'a>(p: *mut u8, n: usize) -> &'a mut [u8] { std::slice::from_raw_parts_mut(p, n) }

#[no_mangle] pub unsafe extern "C" fn kbt_ind_shift(x: *const f64, n: usize, period: i64, out: *mut f64) { shift_core(s_f64(x, n), period, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_diff(x: *const f64, n: usize, period: i64, out: *mut f64) { diff_core(s_f64(x, n), period, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_change(x: *const f64, n: usize, period: i64, out: *mut f64) { change_core(s_f64(x, n), period, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_rolling_mean(x: *const f64, n: usize, window: i64, out: *mut f64) { rolling_mean_core(s_f64(x, n), window, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_rolling_std(x: *const f64, n: usize, window: i64, ddof: i64, out: *mut f64) { rolling_std_core(s_f64(x, n), window, ddof, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_rolling_min(x: *const f64, n: usize, window: i64, out: *mut f64) { rolling_minmax_core(s_f64(x, n), window, false, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_rolling_max(x: *const f64, n: usize, window: i64, out: *mut f64) { rolling_minmax_core(s_f64(x, n), window, true, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_zscore(x: *const f64, n: usize, window: i64, out: *mut f64) { zscore_core(s_f64(x, n), window, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_ema(x: *const f64, n: usize, period: i64, out: *mut f64) { ema_core(s_f64(x, n), period, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_wma(x: *const f64, n: usize, period: i64, out: *mut f64) { wma_core(s_f64(x, n), period, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_rsi(x: *const f64, n: usize, period: i64, out: *mut f64) { rsi_core(s_f64(x, n), period, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_true_range(h: *const f64, l: *const f64, c: *const f64, n: usize, out: *mut f64) { true_range_core(s_f64(h, n), s_f64(l, n), s_f64(c, n), m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_atr(h: *const f64, l: *const f64, c: *const f64, n: usize, period: i64, out: *mut f64) { atr_core(s_f64(h, n), s_f64(l, n), s_f64(c, n), period, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_vwap(p: *const f64, v: *const f64, n: usize, out: *mut f64) { vwap_core(s_f64(p, n), s_f64(v, n), m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_bb_upper(x: *const f64, n: usize, window: i64, num_std: f64, out: *mut f64) { bb_core(s_f64(x, n), window, num_std, true, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_bb_lower(x: *const f64, n: usize, window: i64, num_std: f64, out: *mut f64) { bb_core(s_f64(x, n), window, num_std, false, m_f64(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_cross_above(a: *const f64, b: *const f64, n: usize, out: *mut u8) { cross_core(s_f64(a, n), s_f64(b, n), true, m_u8(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_cross_below(a: *const f64, b: *const f64, n: usize, out: *mut u8) { cross_core(s_f64(a, n), s_f64(b, n), false, m_u8(out, n)); }
#[no_mangle] pub unsafe extern "C" fn kbt_ind_clip(x: *const f64, n: usize, lo: f64, hi: f64, out: *mut f64) { clip_core(s_f64(x, n), lo, hi, m_f64(out, n)); }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn basic_values() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut out = [0.0; 5];
        shift_core(&x, 1, &mut out);
        assert!(out[0].is_nan() && out[1] == 1.0 && out[4] == 4.0);
        rolling_mean_core(&x, 3, &mut out);
        assert!((out[2] - 2.0).abs() < 1e-12 && (out[4] - 4.0).abs() < 1e-12);
        // NaN windows are NaN, then the mean recovers once NaN slides out.
        let xn = [1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0];
        let mut outn = [0.0; 6];
        rolling_mean_core(&xn, 3, &mut outn);
        assert!(outn[2].is_nan() && outn[3].is_nan() && outn[4].is_nan());
        assert!((outn[5] - 5.0).abs() < 1e-12);
        ema_core(&x, 2, &mut out);
        assert!((out[0] - 1.0).abs() < 1e-12);
        rsi_core(&x, 3, &mut out);
        assert!(out[2].is_nan() && !out[3].is_nan());
    }
}
