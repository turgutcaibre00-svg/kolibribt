//! Options pricing, greeks, implied volatility and multi-leg backtesting (pure Rust).
//! Matches `kolibribt/options.py` semantics.

const SQRT2: f64 = std::f64::consts::SQRT_2;
const INV_SQRT_2PI: f64 = 0.398942280401432677939946059934;

#[inline]
fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + libm::erf(x / SQRT2))
}

#[inline]
fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() * INV_SQRT_2PI
}

pub fn bs_price_one(s: f64, k: f64, t: f64, r: f64, sigma: f64, q: f64, is_call: bool) -> f64 {
    if !(s.is_finite() && k.is_finite() && t.is_finite() && r.is_finite() && sigma.is_finite()) {
        return f64::NAN;
    }
    if s <= 0.0 || k <= 0.0 {
        return f64::NAN;
    }
    if t <= 0.0 || sigma <= 0.0 {
        if t <= 0.0 {
            return if is_call { (s - k).max(0.0) } else { (k - s).max(0.0) };
        }
        return if is_call { (s - k).max(0.0) } else { (k - s).max(0.0) };
    }
    let sqrt_t = t.sqrt();
    let d1 = ((s / k).ln() + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t);
    let d2 = d1 - sigma * sqrt_t;
    let disc_q = (-q * t).exp();
    let disc_r = (-r * t).exp();
    let fwd_s = s * disc_q;
    let fwd_k = k * disc_r;
    if is_call {
        if fwd_s > fwd_k {
            let put = fwd_k * norm_cdf(-d2) - fwd_s * norm_cdf(-d1);
            put + fwd_s - fwd_k
        } else {
            fwd_s * norm_cdf(d1) - fwd_k * norm_cdf(d2)
        }
    } else if fwd_k > fwd_s {
        let call = fwd_s * norm_cdf(d1) - fwd_k * norm_cdf(d2);
        call - fwd_s + fwd_k
    } else {
        fwd_k * norm_cdf(-d2) - fwd_s * norm_cdf(-d1)
    }
}

pub struct Greeks {
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub theta: f64,
    pub rho: f64,
}

pub fn bs_greeks_one(s: f64, k: f64, t: f64, r: f64, sigma: f64, q: f64, is_call: bool) -> Greeks {
    if !(s.is_finite() && k.is_finite() && t.is_finite() && r.is_finite() && sigma.is_finite()) || s <= 0.0 || k <= 0.0 {
        let n = f64::NAN;
        return Greeks { delta: n, gamma: n, vega: n, theta: n, rho: n };
    }
    if t <= 0.0 || sigma <= 0.0 {
        let delta = if is_call {
            if s > k { 1.0 } else { 0.0 }
        } else if s < k { -1.0 } else { 0.0 };
        return Greeks { delta, gamma: 0.0, vega: 0.0, theta: 0.0, rho: 0.0 };
    }
    let sqrt_t = t.sqrt();
    let d1 = ((s / k).ln() + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t);
    let d2 = d1 - sigma * sqrt_t;
    let nd1 = norm_cdf(d1);
    let nd2 = norm_cdf(d2);
    let pdf = norm_pdf(d1);
    let disc_q = (-q * t).exp();
    let disc_r = (-r * t).exp();
    let delta;
    let theta;
    let rho;
    if is_call {
        delta = disc_q * nd1;
        theta = -s * disc_q * pdf * sigma / (2.0 * sqrt_t) - r * k * disc_r * nd2 + q * s * disc_q * nd1;
        rho = k * t * disc_r * nd2;
    } else {
        delta = disc_q * (nd1 - 1.0);
        theta = -s * disc_q * pdf * sigma / (2.0 * sqrt_t) + r * k * disc_r * norm_cdf(-d2) - q * s * disc_q * norm_cdf(-d1);
        rho = -k * t * disc_r * norm_cdf(-d2);
    }
    let gamma = disc_q * pdf / (s * sigma * sqrt_t);
    let vega = s * disc_q * pdf * sqrt_t;
    Greeks { delta, gamma, vega, theta, rho }
}

#[inline]
fn bs_vega_scalar(s: f64, k: f64, t: f64, r: f64, sigma: f64, q: f64) -> f64 {
    if !(s.is_finite() && k.is_finite() && t.is_finite() && r.is_finite() && sigma.is_finite()) || s <= 0.0 || k <= 0.0 || t <= 0.0 || sigma <= 0.0 {
        return 0.0;
    }
    let sqrt_t = t.sqrt();
    let d1 = ((s / k).ln() + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t);
    s * (-q * t).exp() * norm_pdf(d1) * sqrt_t
}

pub fn implied_vol_one(price: f64, s: f64, k: f64, t: f64, r: f64, q: f64, is_call: bool) -> f64 {
    if !(price.is_finite() && s.is_finite() && k.is_finite() && t.is_finite() && r.is_finite()) {
        return f64::NAN;
    }
    if price <= 0.0 || s <= 0.0 || k <= 0.0 || t <= 0.0 {
        return f64::NAN;
    }
    let disc_q = (-q * t).exp();
    let disc_r = (-r * t).exp();
    let (intrinsic, upper) = if is_call {
        ((s * disc_q - k * disc_r).max(0.0), s * disc_q)
    } else {
        ((k * disc_r - s * disc_q).max(0.0), k * disc_r)
    };
    if price < intrinsic - 1e-9 || price > upper + 1e-9 {
        return f64::NAN;
    }
    if price <= intrinsic + 1e-12 {
        return 0.0;
    }
    let mut lo = 1e-5f64;
    let mut hi = 5.0f64;
    let mut f_hi = bs_price_one(s, k, t, r, hi, q, is_call);
    while f_hi < price && hi < 20.0 {
        hi *= 2.0;
        f_hi = bs_price_one(s, k, t, r, hi, q, is_call);
    }
    let mut vol = (2.0 * std::f64::consts::PI / t).sqrt() * price / s;
    if !(vol.is_finite() && vol > lo) {
        vol = 0.5 * (lo + hi);
    }
    if vol >= hi {
        vol = 0.5 * (lo + hi);
    }
    let tol = 1e-12 * price.max(1e-12);
    for _ in 0..80 {
        let val = bs_price_one(s, k, t, r, vol, q, is_call);
        let diff = val - price;
        if diff.abs() <= tol {
            return vol;
        }
        if diff > 0.0 {
            hi = vol;
        } else {
            lo = vol;
        }
        if hi - lo <= 1e-10 {
            break;
        }
        let vega = bs_vega_scalar(s, k, t, r, vol, q);
        if vega > 1e-12 {
            let nxt = vol - diff / vega;
            if nxt > lo && nxt < hi {
                vol = nxt;
            } else {
                vol = 0.5 * (lo + hi);
            }
        } else {
            vol = 0.5 * (lo + hi);
        }
    }
    0.5 * (lo + hi)
}

// ---------------------------------------------------------------------------
// Multi-leg options backtest
// ---------------------------------------------------------------------------
pub struct OptionSimResult {
    pub n_trades: usize,
    pub max_dd_pct: f64,
    pub max_dd_dur: i64,
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_options_core(
    premiums: &[f64],      // leg-major [n_legs * n]
    signs: &[i32],
    qty_abs: &[f64],
    mults: &[f64],
    expiries: &[i64],
    n_legs: usize,
    n: usize,
    ent: &[u8],
    ext: &[u8],
    day_end: &[i64],
    init_cash: f64,
    fee_one_side: f64,
    slippage_frac: f64,
    latency_events: i32,
    out_day_eq: &mut [f64],
    out_pnls: &mut [f64],
    out_entry_idx: &mut [i64],
    out_exit_idx: &mut [i64],
    out_reason: &mut [i32],
    out_entry_val: &mut [f64],
    out_exit_val: &mut [f64],
    out_fees: &mut [f64],
) -> OptionSimResult {
    let nd = day_end.len();
    let max_expiry = expiries.iter().copied().max().unwrap_or((n - 1) as i64);
    let mut closed_pnl = 0.0f64;
    let mut position = false;
    let mut entry_idx: i64 = -1;
    let mut entry_eff = vec![0.0f64; n_legs];
    let mut entry_fees = 0.0f64;
    let mut pending_entry_at: i64 = -1;
    let mut pending_exit_at: i64 = -1;
    let mut nt = 0usize;
    let mut day_k = 0usize;
    let mut peak = init_cash;
    let mut peak_i: i64 = 0;
    let mut max_dd = 0.0f64;
    let mut max_dd_dur: i64 = 0;

    for i in 0..n {
        let i64i = i as i64;
        let mut just_closed = false;
        if pending_exit_at == i64i && position {
            // close at signal exit price (adverse slippage)
            let mut net_entry = 0.0;
            let mut net_exit = 0.0;
            let mut pnl = 0.0;
            for k in 0..n_legs {
                let raw = premiums[k * n + i];
                let sign = signs[k] as f64;
                let qm = qty_abs[k] * mults[k];
                let ex = if signs[k] > 0 { raw * (1.0 - slippage_frac) } else { raw * (1.0 + slippage_frac) };
                net_entry += entry_eff[k] * sign * qm;
                net_exit += ex * sign * qm;
                pnl += (ex - entry_eff[k]) * sign * qm;
            }
            pnl -= entry_fees + fee_one_side;
            closed_pnl += pnl;
            if nt < out_pnls.len() {
                out_entry_idx[nt] = entry_idx;
                out_exit_idx[nt] = i64i;
                out_reason[nt] = 1;
                out_entry_val[nt] = net_entry;
                out_exit_val[nt] = net_exit;
                out_fees[nt] = entry_fees + fee_one_side;
                out_pnls[nt] = pnl;
                nt += 1;
            }
            position = false;
            entry_idx = -1;
            entry_fees = 0.0;
            pending_exit_at = -1;
            just_closed = true;
            let eqn = init_cash + closed_pnl;
            if eqn > peak {
                peak = eqn;
                peak_i = i64i;
            } else {
                if peak > 0.0 {
                    let dd = (peak - eqn) / peak * 100.0;
                    if dd > max_dd { max_dd = dd; }
                }
                let dur = i64i - peak_i;
                if dur > max_dd_dur { max_dd_dur = dur; }
            }
        }
        if pending_entry_at == i64i && !position {
            entry_idx = i64i;
            entry_fees = fee_one_side;
            for k in 0..n_legs {
                let raw = premiums[k * n + i];
                entry_eff[k] = if signs[k] > 0 { raw * (1.0 + slippage_frac) } else { raw * (1.0 - slippage_frac) };
            }
            position = true;
            pending_entry_at = -1;
        }
        if position && !just_closed && i64i >= max_expiry && i64i > entry_idx {
            // settle at expiry intrinsic (no slippage)
            let mut net_entry = 0.0;
            let mut net_exit = 0.0;
            let mut pnl = 0.0;
            for k in 0..n_legs {
                let raw = premiums[k * n + i];
                let sign = signs[k] as f64;
                let qm = qty_abs[k] * mults[k];
                net_entry += entry_eff[k] * sign * qm;
                net_exit += raw * sign * qm;
                pnl += (raw - entry_eff[k]) * sign * qm;
            }
            pnl -= entry_fees + fee_one_side;
            closed_pnl += pnl;
            if nt < out_pnls.len() {
                out_entry_idx[nt] = entry_idx;
                out_exit_idx[nt] = i64i;
                out_reason[nt] = 2;
                out_entry_val[nt] = net_entry;
                out_exit_val[nt] = net_exit;
                out_fees[nt] = entry_fees + fee_one_side;
                out_pnls[nt] = pnl;
                nt += 1;
            }
            position = false;
            entry_idx = -1;
            entry_fees = 0.0;
            pending_exit_at = -1;
            let eqn = init_cash + closed_pnl;
            if eqn > peak {
                peak = eqn;
                peak_i = i64i;
            } else {
                if peak > 0.0 {
                    let dd = (peak - eqn) / peak * 100.0;
                    if dd > max_dd { max_dd = dd; }
                }
                let dur = i64i - peak_i;
                if dur > max_dd_dur { max_dd_dur = dur; }
            }
        }
        if !position && pending_entry_at < 0 && ent[i] != 0 {
            pending_entry_at = i64i + 1 + latency_events as i64;
        }
        if position && pending_exit_at < 0 && ext[i] != 0 {
            pending_exit_at = i64i + 1 + latency_events as i64;
        }
        let mut eq = if position {
            let mut u = 0.0;
            for k in 0..n_legs {
                let raw = premiums[k * n + i];
                let sign = signs[k] as f64;
                let qm = qty_abs[k] * mults[k];
                u += (raw - entry_eff[k]) * sign * qm;
            }
            init_cash + closed_pnl + u - entry_fees
        } else {
            init_cash + closed_pnl
        };
        if eq > peak {
            peak = eq;
            peak_i = i64i;
        } else {
            if peak > 0.0 {
                let dd = (peak - eq) / peak * 100.0;
                if dd > max_dd { max_dd = dd; }
            }
            let dur = i64i - peak_i;
            if dur > max_dd_dur { max_dd_dur = dur; }
        }
        if day_k < nd && day_end[day_k] == i64i {
            out_day_eq[day_k] = eq / init_cash;
            day_k += 1;
        }
        if i == n - 1 && position {
            // end-of-data at last modelled premium, no slippage
            let mut net_entry = 0.0;
            let mut net_exit = 0.0;
            let mut pnl = 0.0;
            for k in 0..n_legs {
                let raw = premiums[k * n + i];
                let sign = signs[k] as f64;
                let qm = qty_abs[k] * mults[k];
                net_entry += entry_eff[k] * sign * qm;
                net_exit += raw * sign * qm;
                pnl += (raw - entry_eff[k]) * sign * qm;
            }
            pnl -= entry_fees + fee_one_side;
            closed_pnl += pnl;
            if nt < out_pnls.len() {
                out_entry_idx[nt] = entry_idx;
                out_exit_idx[nt] = i64i;
                out_reason[nt] = 3;
                out_entry_val[nt] = net_entry;
                out_exit_val[nt] = net_exit;
                out_fees[nt] = entry_fees + fee_one_side;
                out_pnls[nt] = pnl;
                nt += 1;
            }
            position = false;
            eq = init_cash + closed_pnl;
            if day_k > 0 && day_end[day_k - 1] == i64i {
                out_day_eq[day_k - 1] = eq / init_cash;
            } else if nd > 0 && day_end[nd - 1] == i64i {
                out_day_eq[nd - 1] = eq / init_cash;
            }
        }
    }
    // fill any unset day_eq (should normally all be set)
    let mut last = 1.0f64;
    for j in 0..nd {
        if !out_day_eq[j].is_finite() {
            out_day_eq[j] = last;
        }
        last = out_day_eq[j];
    }
    OptionSimResult { n_trades: nt, max_dd_pct: max_dd, max_dd_dur: max_dd_dur }
}

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------
#[inline]
unsafe fn s_f64<'a>(p: *const f64, n: usize) -> &'a [f64] {
    std::slice::from_raw_parts(p, n)
}
#[inline]
unsafe fn m_f64<'a>(p: *mut f64, n: usize) -> &'a mut [f64] {
    std::slice::from_raw_parts_mut(p, n)
}
#[inline]
unsafe fn s_i64<'a>(p: *const i64, n: usize) -> &'a [i64] {
    std::slice::from_raw_parts(p, n)
}
#[inline]
unsafe fn s_i32<'a>(p: *const i32, n: usize) -> &'a [i32] {
    std::slice::from_raw_parts(p, n)
}

#[no_mangle]
pub unsafe extern "C" fn kbt_bs_price(
    n: usize, s: *const f64, k: *const f64, t: *const f64, r: *const f64,
    vol: *const f64, div: *const f64, is_call: *const u8, out: *mut f64,
) {
    let (s, k, t, r, vol, div, ic, out) = (s_f64(s, n), s_f64(k, n), s_f64(t, n), s_f64(r, n), s_f64(vol, n), s_f64(div, n), std::slice::from_raw_parts(is_call, n), m_f64(out, n));
    for i in 0..n {
        out[i] = bs_price_one(s[i], k[i], t[i], r[i], vol[i], div[i], ic[i] != 0);
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_bs_greeks(
    n: usize, s: *const f64, k: *const f64, t: *const f64, r: *const f64,
    vol: *const f64, div: *const f64, is_call: *const u8,
    delta: *mut f64, gamma: *mut f64, vega: *mut f64, theta: *mut f64, rho: *mut f64,
) {
    let (s, k, t, r, vol, div, ic) = (s_f64(s, n), s_f64(k, n), s_f64(t, n), s_f64(r, n), s_f64(vol, n), s_f64(div, n), std::slice::from_raw_parts(is_call, n));
    let (delta, gamma, vega, theta, rho) = (m_f64(delta, n), m_f64(gamma, n), m_f64(vega, n), m_f64(theta, n), m_f64(rho, n));
    for i in 0..n {
        let g = bs_greeks_one(s[i], k[i], t[i], r[i], vol[i], div[i], ic[i] != 0);
        delta[i] = g.delta;
        gamma[i] = g.gamma;
        vega[i] = g.vega;
        theta[i] = g.theta;
        rho[i] = g.rho;
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_implied_vol(
    n: usize, price: *const f64, s: *const f64, k: *const f64, t: *const f64,
    r: *const f64, div: *const f64, is_call: *const u8, out: *mut f64,
) {
    let (price, s, k, t, r, div, ic, out) = (s_f64(price, n), s_f64(s, n), s_f64(k, n), s_f64(t, n), s_f64(r, n), s_f64(div, n), std::slice::from_raw_parts(is_call, n), m_f64(out, n));
    for i in 0..n {
        out[i] = implied_vol_one(price[i], s[i], k[i], t[i], r[i], div[i], ic[i] != 0);
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_option_simulate(
    n_legs: usize, n: usize,
    premiums: *const f64, signs: *const i32, qty_abs: *const f64, mults: *const f64, expiries: *const i64,
    ent: *const u8, ext: *const u8, day_end: *const i64, nd: usize,
    init_cash: f64, fee_one_side: f64, slippage_frac: f64, latency_events: i32,
    out_day_eq: *mut f64, out_pnls: *mut f64, out_entry_idx: *mut i64, out_exit_idx: *mut i64,
    out_reason: *mut i32, out_entry_val: *mut f64, out_exit_val: *mut f64, out_fees: *mut f64,
    cap: usize, out_nt: *mut i64, out_dd: *mut f64, out_dur: *mut i64,
) {
    let r = simulate_options_core(
        s_f64(premiums, n_legs * n), s_i32(signs, n_legs), s_f64(qty_abs, n_legs), s_f64(mults, n_legs),
        s_i64(expiries, n_legs), n_legs, n, std::slice::from_raw_parts(ent, n), std::slice::from_raw_parts(ext, n),
        s_i64(day_end, nd), init_cash, fee_one_side, slippage_frac, latency_events,
        m_f64(out_day_eq, nd), m_f64(out_pnls, cap), std::slice::from_raw_parts_mut(out_entry_idx, cap),
        std::slice::from_raw_parts_mut(out_exit_idx, cap), std::slice::from_raw_parts_mut(out_reason, cap),
        m_f64(out_entry_val, cap), m_f64(out_exit_val, cap), m_f64(out_fees, cap),
    );
    *out_nt = r.n_trades as i64;
    *out_dd = r.max_dd_pct;
    *out_dur = r.max_dd_dur;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bs_known_and_parity() {
        let c = bs_price_one(100.0, 100.0, 1.0, 0.0, 0.2, 0.0, true);
        let p = bs_price_one(100.0, 100.0, 1.0, 0.0, 0.2, 0.0, false);
        assert!((c - 7.9655674554).abs() < 1e-8);
        assert!((c - p).abs() < 1e-12);
        let cc = bs_price_one(103.0, 98.0, 0.75, 0.04, 0.27, 0.015, true);
        let pp = bs_price_one(103.0, 98.0, 0.75, 0.04, 0.27, 0.015, false);
        let parity = 103.0 * (-0.015f64 * 0.75).exp() - 98.0 * (-0.04f64 * 0.75).exp();
        assert!((cc - pp - parity).abs() < 1e-10);
    }

    #[test]
    fn iv_roundtrip() {
        let cases = [
            (100.0, 100.0, 1.0, 0.05, 0.02, 0.20),
            (100.0, 120.0, 0.5, 0.03, 0.0, 0.35),
            (100.0, 80.0, 2.0, 0.01, 0.01, 0.15),
            (50.0, 50.0, 0.1, 0.0, 0.0, 0.60),
        ];
        for &(s, k, t, r, q, v) in &cases {
            for ic in [true, false] {
                let price = bs_price_one(s, k, t, r, v, q, ic);
                let iv = implied_vol_one(price, s, k, t, r, q, ic);
                assert!((iv - v).abs() < 1e-5, "iv={iv} expected={v}");
            }
        }
    }

    #[test]
    fn option_backtest_basic() {
        let n = 10usize;
        let premium: Vec<f64> = vec![5.0, 5.0, 6.0, 6.0, 7.0, 7.0, 8.0, 8.0, 9.0, 9.0];
        let signs = [1i32];
        let qty = [1.0f64];
        let mult = [100.0f64];
        let exp = [8i64];
        let mut ent = vec![0u8; n];
        let mut ext = vec![0u8; n];
        ent[1] = 1;
        ext[4] = 1;
        let day_end = [9i64];
        let mut day_eq = [0.0f64; 1];
        let mut pnls = [0.0f64; 8];
        let mut ei = [0i64; 8];
        let mut xi = [0i64; 8];
        let mut reason = [0i32; 8];
        let mut ev = [0.0f64; 8];
        let mut xv = [0.0f64; 8];
        let mut fees = [0.0f64; 8];
        let r = simulate_options_core(
            &premium, &signs, &qty, &mult, &exp, 1, n, &ent, &ext, &day_end,
            10_000.0, 1.0, 0.01, 0, &mut day_eq, &mut pnls, &mut ei, &mut xi,
            &mut reason, &mut ev, &mut xv, &mut fees,
        );
        assert_eq!(r.n_trades, 1);
        assert_eq!(ei[0], 2);
        assert_eq!(xi[0], 5);
        let exp_pnl = (6.93 - 6.06) * 100.0 - 2.0;
        assert!((pnls[0] - exp_pnl).abs() < 1e-9, "{}", pnls[0]);
    }
}
