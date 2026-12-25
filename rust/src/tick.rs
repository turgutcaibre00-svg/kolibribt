//! Tick/quote and L2 orderflow features + depth-sweep backtester (pure Rust).
//! Mirrors `kolibribt/tick.py` semantics exactly.

#[inline(always)]
fn valid_price(p: f64) -> bool {
    p.is_finite() && p > 0.0
}

pub fn microprice_core(bid: &[f64], ask: &[f64], bsz: &[f64], asz: &[f64], out: &mut [f64]) {
    for i in 0..bid.len() {
        let bs = bsz[i];
        let az = asz[i];
        let denom = bs + az;
        out[i] = if denom > 0.0 && denom.is_finite() {
            (bid[i] * az + ask[i] * bs) / denom
        } else {
            0.5 * (bid[i] + ask[i])
        };
    }
}

pub fn imbalance_core(bs: &[f64], az: &[f64], out: &mut [f64]) {
    for i in 0..bs.len() {
        let denom = bs[i] + az[i];
        out[i] = if denom > 0.0 && denom.is_finite() {
            (bs[i] - az[i]) / denom
        } else {
            0.0
        };
    }
}

pub fn depth_imbalance_core(bid_sz: &[f64], ask_sz: &[f64], n: usize, levels: usize, out: &mut [f64]) {
    for i in 0..n {
        let mut bs = 0.0;
        let mut azs = 0.0;
        let row = i * levels;
        for l in 0..levels {
            let v = bid_sz[row + l];
            if v.is_finite() && v > 0.0 {
                bs += v;
            }
            let v = ask_sz[row + l];
            if v.is_finite() && v > 0.0 {
                azs += v;
            }
        }
        let denom = bs + azs;
        out[i] = if denom > 0.0 { (bs - azs) / denom } else { 0.0 };
    }
}

pub fn ofi_core(bid: &[f64], ask: &[f64], bsz: &[f64], asz: &[f64], out: &mut [f64]) {
    let n = bid.len();
    if n == 0 {
        return;
    }
    out[0] = 0.0;
    for i in 1..n {
        let pb = bid[i - 1];
        let pa = ask[i - 1];
        let b = bid[i];
        let a = ask[i];
        let mut db = 0.0;
        if b >= pb {
            db += bsz[i];
        }
        if b <= pb {
            db -= bsz[i - 1];
        }
        let mut da = 0.0;
        if a <= pa {
            da += asz[i];
        }
        if a >= pa {
            da -= asz[i - 1];
        }
        out[i] = db - da;
    }
}

pub fn trade_delta_core(size: &[f64], side: &[f64], out: &mut [f64]) {
    let mut acc = 0.0;
    for i in 0..size.len() {
        let s = size[i];
        if s.is_finite() && s > 0.0 {
            if side[i] > 0.0 {
                acc += s;
            } else if side[i] < 0.0 {
                acc -= s;
            }
        }
        out[i] = acc;
    }
}

pub fn trade_flow_imbalance_core(size: &[f64], side: &[f64], window: usize, out: &mut [f64]) {
    let n = size.len();
    if n == 0 {
        return;
    }
    let mut ps = vec![0.0f64; n + 1];
    let mut pt = vec![0.0f64; n + 1];
    for i in 0..n {
        let mut signed = 0.0;
        let mut total = 0.0;
        let s = size[i];
        if s.is_finite() && s > 0.0 {
            total = s;
            if side[i] > 0.0 {
                signed = s;
            } else if side[i] < 0.0 {
                signed = -s;
            }
        }
        ps[i + 1] = ps[i] + signed;
        pt[i + 1] = pt[i] + total;
    }
    let w = window.max(1);
    for i in 0..n {
        let lo = if i + 1 >= w { i + 1 - w } else { 0 };
        let denom = pt[i + 1] - pt[lo];
        out[i] = if denom > 0.0 { (ps[i + 1] - ps[lo]) / denom } else { 0.0 };
    }
}

pub fn spread_ticks_core(bid: &[f64], ask: &[f64], tick_size: f64, out: &mut [f64]) {
    if tick_size <= 0.0 {
        for v in out.iter_mut() {
            *v = 0.0;
        }
        return;
    }
    for i in 0..bid.len() {
        out[i] = (ask[i] - bid[i]) / tick_size;
    }
}

/// Depth-sweep VWAP for one snapshot; returns (vwap, filled).
pub fn depth_vwap_row(px: &[f64], sz: &[f64], row: usize, levels: usize, qty: f64) -> (f64, f64) {
    let mut remaining = qty;
    let mut notional = 0.0;
    let mut filled = 0.0;
    let mut last_px = 0.0;
    let base = row * levels;
    for l in 0..levels {
        let p = px[base + l];
        let s = sz[base + l];
        if !valid_price(p) {
            continue;
        }
        last_px = p;
        if !(s.is_finite() && s > 0.0) {
            continue;
        }
        let take = if s < remaining { s } else { remaining };
        if take <= 0.0 {
            continue;
        }
        notional += take * p;
        filled += take;
        remaining -= take;
        if remaining <= 1e-12 {
            break;
        }
    }
    if remaining > 1e-12 && last_px > 0.0 {
        notional += remaining * last_px;
        filled += remaining;
        remaining = 0.0;
    }
    let _ = remaining;
    if filled > 0.0 {
        (notional / filled, filled)
    } else {
        (0.0, 0.0)
    }
}

pub struct QuoteSimResult {
    pub n_trades: usize,
    pub max_dd_pct: f64,
    pub max_dd_dur: i64,
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn simulate_quotes_core(
    bid_px: &[f64],
    bid_sz: &[f64],
    ask_px: &[f64],
    ask_sz: &[f64],
    n: usize,
    levels: usize,
    le: *const u8,
    lx: *const u8,
    se: *const u8,
    sx: *const u8,
    day_end: &[i64],
    tick_size: f64,
    contracts: f64,
    stop_ticks: f64,
    target_ticks: f64,
    slippage_ticks: i32,
    latency_events: i32,
    fee_per_side_usd: f64,
    multiplier: f64,
    init_cash: f64,
    out_day_eq: &mut [f64],
    out_pnls: &mut [f64],
    out_entry_idx: &mut [i64],
    out_exit_idx: &mut [i64],
    out_side: &mut [i32],
    out_reason: &mut [i32],
    out_entry_px: &mut [f64],
    out_exit_px: &mut [f64],
) -> QuoteSimResult {
    let nd = day_end.len();
    let le_s = std::slice::from_raw_parts(le, n);
    let lx_s = std::slice::from_raw_parts(lx, n);
    let se_s = std::slice::from_raw_parts(se, n);
    let sx_s = std::slice::from_raw_parts(sx, n);
    let mut nt = 0usize;
    let mut cash = init_cash;
    let mut peak = init_cash;
    let mut max_dd = 0.0;
    let mut max_dd_dur: i64 = 0;
    let mut peak_i: i64 = 0;
    let mut day_k = 0usize;
    let mut pos: i32 = 0;
    let mut entry_px = 0.0;
    let mut entry_idx: i64 = -1;
    let mut entry_fee = 0.0;
    let mut stop_px = 0.0;
    let mut target_px = 0.0;
    let mut pending_dir: i32 = 0;
    let mut pending_at: i64 = -1;
    let mut pending_exit = false;
    let mut pending_exit_at: i64 = -1;
    let qty = contracts;
    let abs_contracts = qty.abs();
    let slip = (slippage_ticks as f64) * tick_size;
    let mut last_mid = 0.5 * (bid_px[0] + ask_px[0]);

    for i in 0..n {
        let bid0 = bid_px[i * levels];
        let ask0 = ask_px[i * levels];
        if bid0.is_finite() && ask0.is_finite() && bid0 > 0.0 && ask0 > 0.0 {
            last_mid = 0.5 * (bid0 + ask0);
        }
        let mut exited_bracket = false;
        let mut filled_this_event = false;
        let i64i = i as i64;

        if pending_dir != 0 && pending_at == i64i {
            let fill = if pending_dir > 0 {
                let (p, _f) = depth_vwap_row(ask_px, ask_sz, i, levels, qty);
                if p > 0.0 { p + slip } else { ask0 + slip }
            } else {
                let (p, _f) = depth_vwap_row(bid_px, bid_sz, i, levels, qty);
                if p > 0.0 { p - slip } else { bid0 - slip }
            };
            pos = pending_dir;
            entry_px = fill;
            entry_idx = i64i;
            pending_dir = 0;
            pending_at = -1;
            entry_fee = fee_per_side_usd * abs_contracts;
            cash -= entry_fee;
            stop_px = if stop_ticks > 0.0 {
                if pos > 0 { fill - stop_ticks * tick_size } else { fill + stop_ticks * tick_size }
            } else { 0.0 };
            target_px = if target_ticks > 0.0 {
                if pos > 0 { fill + target_ticks * tick_size } else { fill - target_ticks * tick_size }
            } else { 0.0 };
            filled_this_event = true;
        } else if pending_exit && pending_exit_at == i64i && pos != 0 {
            let fill = if pos > 0 {
                let (p, _f) = depth_vwap_row(bid_px, bid_sz, i, levels, abs_contracts);
                if p > 0.0 { p - slip } else { bid0 - slip }
            } else {
                let (p, _f) = depth_vwap_row(ask_px, ask_sz, i, levels, abs_contracts);
                if p > 0.0 { p + slip } else { ask0 + slip }
            };
            let exit_fee = fee_per_side_usd * abs_contracts;
            let gross = (fill - entry_px) * (pos as f64) * multiplier * abs_contracts;
            cash += gross - exit_fee;
            if nt < out_pnls.len() {
                out_entry_idx[nt] = entry_idx;
                out_exit_idx[nt] = i64i;
                out_side[nt] = pos;
                out_reason[nt] = 3;
                out_entry_px[nt] = entry_px;
                out_exit_px[nt] = fill;
                out_pnls[nt] = gross - entry_fee - exit_fee;
                nt += 1;
            }
            pos = 0;
            pending_exit = false;
            pending_exit_at = -1;
            filled_this_event = true;
        }

        if pos != 0 && i as i64 > entry_idx && !filled_this_event {
            let (fill, reason) = if pos > 0 {
                if stop_ticks > 0.0 && bid0 <= stop_px {
                    (bid0 - slip, 1)
                } else if target_ticks > 0.0 && bid0 >= target_px {
                    (target_px, 2)
                } else { (0.0, 0) }
            } else {
                if stop_ticks > 0.0 && ask0 >= stop_px {
                    (ask0 + slip, 1)
                } else if target_ticks > 0.0 && ask0 <= target_px {
                    (target_px, 2)
                } else { (0.0, 0) }
            };
            if reason != 0 {
                let exit_fee = fee_per_side_usd * abs_contracts;
                let gross = (fill - entry_px) * (pos as f64) * multiplier * abs_contracts;
                cash += gross - exit_fee;
                if nt < out_pnls.len() {
                    out_entry_idx[nt] = entry_idx;
                    out_exit_idx[nt] = i64i;
                    out_side[nt] = pos;
                    out_reason[nt] = reason;
                    out_entry_px[nt] = entry_px;
                    out_exit_px[nt] = fill;
                    out_pnls[nt] = gross - entry_fee - exit_fee;
                    nt += 1;
                }
                pos = 0;
                pending_exit = false;
                pending_exit_at = -1;
                exited_bracket = true;
            }
        }

        if pos == 0 && pending_dir == 0 && !exited_bracket {
            if le_s[i] != 0 && se_s[i] == 0 {
                pending_dir = 1;
                pending_at = i64i + 1 + latency_events as i64;
            } else if se_s[i] != 0 && le_s[i] == 0 {
                pending_dir = -1;
                pending_at = i64i + 1 + latency_events as i64;
            }
        } else if pos != 0 && !pending_exit && !exited_bracket {
            if (pos > 0 && lx_s[i] != 0) || (pos < 0 && sx_s[i] != 0) {
                pending_exit = true;
                pending_exit_at = i64i + 1 + latency_events as i64;
            }
        }

        let mut eq = cash;
        if pos != 0 {
            eq += (last_mid - entry_px) * (pos as f64) * multiplier * abs_contracts;
        }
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
        if day_k < nd && i64i == day_end[day_k] {
            out_day_eq[day_k] = eq / init_cash;
            day_k += 1;
        }
    }

    if pos != 0 {
        let exit_fee = fee_per_side_usd * abs_contracts;
        let gross = (last_mid - entry_px) * (pos as f64) * multiplier * abs_contracts;
        cash += gross - exit_fee;
        if nt < out_pnls.len() {
            out_entry_idx[nt] = entry_idx;
            out_exit_idx[nt] = (n - 1) as i64;
            out_side[nt] = pos;
            out_reason[nt] = 5;
            out_entry_px[nt] = entry_px;
            out_exit_px[nt] = last_mid;
            out_pnls[nt] = gross - entry_fee - exit_fee;
            nt += 1;
        }
        let eq = cash;
        if eq > peak {
            peak_i = (n - 1) as i64;
        } else if peak > 0.0 {
            let dd = (peak - eq) / peak * 100.0;
            if dd > max_dd { max_dd = dd; }
        }
        let _ = peak_i;
        if nd > 0 && day_end[nd - 1] == (n - 1) as i64 {
            out_day_eq[nd - 1] = eq / init_cash;
        }
    }
    QuoteSimResult { n_trades: nt, max_dd_pct: max_dd, max_dd_dur }
}

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------
#[inline]
unsafe fn s_f64<'a>(p: *const f64, n: usize) -> &'a [f64] {
    std::slice::from_raw_parts(p, n)
}
#[inline]
unsafe fn s_i64<'a>(p: *const i64, n: usize) -> &'a [i64] {
    std::slice::from_raw_parts(p, n)
}
#[inline]
unsafe fn m_f64<'a>(p: *mut f64, n: usize) -> &'a mut [f64] {
    std::slice::from_raw_parts_mut(p, n)
}

#[no_mangle]
pub unsafe extern "C" fn kbt_microprice(bid: *const f64, ask: *const f64, bsz: *const f64, asz: *const f64, n: usize, out: *mut f64) {
    microprice_core(s_f64(bid, n), s_f64(ask, n), s_f64(bsz, n), s_f64(asz, n), m_f64(out, n));
}

#[no_mangle]
pub unsafe extern "C" fn kbt_obi(bsz: *const f64, asz: *const f64, n: usize, out: *mut f64) {
    imbalance_core(s_f64(bsz, n), s_f64(asz, n), m_f64(out, n));
}

#[no_mangle]
pub unsafe extern "C" fn kbt_depth_imbalance(bid_sz: *const f64, ask_sz: *const f64, n: usize, levels: usize, out: *mut f64) {
    depth_imbalance_core(s_f64(bid_sz, n * levels), s_f64(ask_sz, n * levels), n, levels, m_f64(out, n));
}

#[no_mangle]
pub unsafe extern "C" fn kbt_ofi(bid: *const f64, ask: *const f64, bsz: *const f64, asz: *const f64, n: usize, out: *mut f64) {
    ofi_core(s_f64(bid, n), s_f64(ask, n), s_f64(bsz, n), s_f64(asz, n), m_f64(out, n));
}

#[no_mangle]
pub unsafe extern "C" fn kbt_trade_delta(size: *const f64, side: *const f64, n: usize, out: *mut f64) {
    trade_delta_core(s_f64(size, n), s_f64(side, n), m_f64(out, n));
}

#[no_mangle]
pub unsafe extern "C" fn kbt_trade_flow_imbalance(size: *const f64, side: *const f64, n: usize, window: usize, out: *mut f64) {
    trade_flow_imbalance_core(s_f64(size, n), s_f64(side, n), window, m_f64(out, n));
}

#[no_mangle]
pub unsafe extern "C" fn kbt_spread_ticks(bid: *const f64, ask: *const f64, n: usize, tick_size: f64, out: *mut f64) {
    spread_ticks_core(s_f64(bid, n), s_f64(ask, n), tick_size, m_f64(out, n));
}

#[no_mangle]
pub unsafe extern "C" fn kbt_depth_vwap(
    px: *const f64, sz: *const f64, n: usize, levels: usize, qty: f64,
    side_buy: i32, out_px: *mut f64, out_fill: *mut f64,
) {
    let p = s_f64(px, n * levels);
    let s = s_f64(sz, n * levels);
    let op = m_f64(out_px, n);
    let of = m_f64(out_fill, n);
    for i in 0..n {
        let (v, f) = depth_vwap_row(p, s, i, levels, qty);
        op[i] = v;
        of[i] = f;
        let _ = side_buy;
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_simulate_quotes(
    bid_px: *const f64, bid_sz: *const f64, ask_px: *const f64, ask_sz: *const f64,
    n: usize, levels: usize,
    le: *const u8, lx: *const u8, se: *const u8, sx: *const u8,
    day_end: *const i64, nd: usize,
    tick_size: f64, contracts: f64, stop_ticks: f64, target_ticks: f64,
    slippage_ticks: i32, latency_events: i32, fee_per_side_usd: f64, multiplier: f64, init_cash: f64,
    out_day_eq: *mut f64, out_pnls: *mut f64, out_entry_idx: *mut i64, out_exit_idx: *mut i64,
    out_side: *mut i32, out_reason: *mut i32, out_entry_px: *mut f64, out_exit_px: *mut f64,
    cap: usize, out_nt: *mut i64, out_dd: *mut f64, out_dur: *mut i64,
) {
    let r = simulate_quotes_core(
        s_f64(bid_px, n * levels), s_f64(bid_sz, n * levels),
        s_f64(ask_px, n * levels), s_f64(ask_sz, n * levels),
        n, levels, le, lx, se, sx, s_i64(day_end, nd),
        tick_size, contracts, stop_ticks, target_ticks, slippage_ticks, latency_events,
        fee_per_side_usd, multiplier, init_cash,
        m_f64(out_day_eq, nd), m_f64(out_pnls, cap),
        std::slice::from_raw_parts_mut(out_entry_idx, cap),
        std::slice::from_raw_parts_mut(out_exit_idx, cap),
        std::slice::from_raw_parts_mut(out_side, cap),
        std::slice::from_raw_parts_mut(out_reason, cap),
        m_f64(out_entry_px, cap), m_f64(out_exit_px, cap),
    );
    *out_nt = r.n_trades as i64;
    *out_dd = r.max_dd_pct;
    *out_dur = r.max_dd_dur;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_basic() {
        let bid = [100.0, 100.0, 100.25];
        let ask = [100.5, 100.5, 100.75];
        let bsz = [10.0, 15.0, 15.0];
        let asz = [10.0, 8.0, 8.0];
        let mut mp = [0.0; 3];
        microprice_core(&bid, &ask, &bsz, &asz, &mut mp);
        assert!((mp[0] - 100.25).abs() < 1e-12);
        let mut ofi = [0.0; 3];
        ofi_core(&bid, &ask, &bsz, &asz, &mut ofi);
        assert!((ofi[1] - 7.0).abs() < 1e-12);
        assert!((ofi[2] - 23.0).abs() < 1e-12);
    }

    #[test]
    fn quote_simulation_basic() {
        // 12 flat quotes; long entry signal at 2, exit at 6
        let n = 12usize;
        let levels = 1usize;
        let bid = vec![100.0f64; n];
        let ask = vec![100.25f64; n];
        let bsz = vec![1e18f64; n];
        let asz = vec![1e18f64; n];
        let mut le = vec![0u8; n];
        let mut lx = vec![0u8; n];
        le[2] = 1;
        lx[6] = 1;
        let se = vec![0u8; n];
        let sx = vec![0u8; n];
        let day_end = [5i64, 11];
        let mut day_eq = [0.0; 2];
        let mut pnls = [0.0; 10];
        let mut ei = [0i64; 10];
        let mut xi = [0i64; 10];
        let mut side = [0i32; 10];
        let mut reason = [0i32; 10];
        let mut epx = [0.0; 10];
        let mut xpx = [0.0; 10];
        let r = unsafe {
            simulate_quotes_core(
                &bid, &bsz, &ask, &asz, n, levels,
                le.as_ptr(), lx.as_ptr(), se.as_ptr(), sx.as_ptr(), &day_end,
                0.25, 1.0, 0.0, 0.0, 1, 0, 0.5, 2.0, 10_000.0,
                &mut day_eq, &mut pnls, &mut ei, &mut xi, &mut side, &mut reason,
                &mut epx, &mut xpx,
            )
        };
        assert_eq!(r.n_trades, 1);
        assert_eq!(ei[0], 3);
        assert_eq!(xi[0], 7);
        assert!((epx[0] - 100.5).abs() < 1e-12);
        assert!((xpx[0] - 99.75).abs() < 1e-12);
        assert!((pnls[0] - (-2.5)).abs() < 1e-12);
    }
}
