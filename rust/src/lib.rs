//! KolibriBT native core (C ABI, callable via ctypes / any FFI).
//! Implements the bitset signal scan and the Nautilus-like fast simulator
//! with the exact same semantics as the legacy Python kernels in `_fast.py`, plus
//! pure-Rust tick/L2 orderflow and options engines.

pub mod tick;
pub mod options;
pub mod indicators;
pub mod rules;
pub mod metrics;
pub mod validation;
pub mod io_csv;
pub mod io_parquet;
pub mod io_bin;
pub mod strategy;

#[inline(always)]
fn next_set_bit(bits: &[u64], n: usize, start: usize) -> usize {
    if start >= n {
        return n;
    }
    let mut w = start >> 6;
    if w >= bits.len() {
        return n;
    }
    let shift = (start & 63) as u32;
    let mut x = bits[w] & (u64::MAX << shift);
    loop {
        if x != 0 {
            let idx = (w << 6) + x.trailing_zeros() as usize;
            return if idx < n { idx } else { n };
        }
        w += 1;
        if w >= bits.len() {
            return n;
        }
        x = bits[w];
    }
}

#[inline(always)]
fn next_barrier(
    high: &[f64],
    low: &[f64],
    hi_max: &[f64],
    lo_min: &[f64],
    block_size: usize,
    j_in: usize,
    limit_in: usize,
    pos: i32,
    stop: f64,
    tp: f64,
) -> usize {
    let n = high.len();
    let mut j = j_in;
    let mut limit = limit_in;
    if limit >= n {
        limit = n - 1;
    }
    if j > limit {
        return limit + 1;
    }
    if stop <= 0.0 && tp <= 0.0 {
        return limit + 1;
    }
    let mut b = j / block_size;
    let nb = hi_max.len();
    while b < nb {
        let bs0 = b * block_size;
        let mut be = bs0 + block_size - 1;
        if be > limit {
            be = limit;
        }
        if bs0 > limit {
            return limit + 1;
        }
        let mut bs = bs0;
        if bs < j {
            bs = j;
        }
        let skip = if pos > 0 {
            (stop <= 0.0 || lo_min[b] > stop) && (tp <= 0.0 || hi_max[b] < tp)
        } else {
            (stop <= 0.0 || hi_max[b] < stop) && (tp <= 0.0 || lo_min[b] > tp)
        };
        if !skip {
            for i in bs..=be {
                if pos > 0 {
                    if stop > 0.0 && low[i] <= stop {
                        return i;
                    }
                    if tp > 0.0 && high[i] >= tp {
                        return i;
                    }
                } else {
                    if stop > 0.0 && high[i] >= stop {
                        return i;
                    }
                    if tp > 0.0 && low[i] <= tp {
                        return i;
                    }
                }
            }
        }
        b += 1;
    }
    limit + 1
}

pub struct SimResult {
    pub n_trades: usize,
    pub max_dd_pct: f64,
    pub max_dur: i64,
}

/// Core simulation on already-built bitsets. Writes day_eq (len nd) and pnls
/// (up to cap) into the provided slices.
pub fn simulate_fast_bits(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    long_bits: &[u64],
    short_bits: &[u64],
    xl_bits: &[u64],
    xs_bits: &[u64],
    day_end: &[i64],
    hi_max: &[f64],
    lo_min: &[f64],
    block_size: usize,
    contracts: f64,
    sl_stop: f64,
    tp_stop: f64,
    fee_frac: f64,
    slip_frac: f64,
    init_cash: f64,
    day_eq: &mut [f64],
    pnls: &mut [f64],
) -> SimResult {
    let n = close.len();
    let nd = day_end.len();
    let mut nt = 0usize;

    let mut cash = init_cash;
    let mut last_eq = init_cash;
    let mut day_k = 0usize;
    let mut next_de: i64 = if nd > 0 { day_end[0] } else { n as i64 };

    let mut i = 0usize;
    let mut xl_c: usize = usize::MAX;
    let mut xs_c: usize = usize::MAX;

    let mut peak_eq = init_cash;
    let mut peak_bar: i64 = -1;
    let mut max_dd_pct = 0.0f64;
    let mut max_dur: i64 = 0;
    let mut had_sample = false;
    let mut last_sample_eq = init_cash;

    let mut finished = false;
    while !finished {
        let el = next_set_bit(long_bits, n, i);
        let es = next_set_bit(short_bits, n, i);
        if el >= n && es >= n {
            break;
        }
        let (e, direction) = if es >= n || (el < n && el < es) { (el, 1i32) } else { (es, -1i32) };
        let g = e + 1;
        if g >= n {
            break;
        }
        while (next_de as usize) < g && day_k < nd {
            day_eq[day_k] = last_eq;
            day_k += 1;
            next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
        }

        let oj = open[g];
        let (entry, stop, tp) = if direction > 0 {
            let en = oj * (1.0 + slip_frac);
            (
                en,
                if sl_stop > 0.0 { en * (1.0 - sl_stop) } else { 0.0 },
                if tp_stop > 0.0 { en * (1.0 + tp_stop) } else { 0.0 },
            )
        } else {
            let en = oj * (1.0 - slip_frac);
            (
                en,
                if sl_stop > 0.0 { en * (1.0 + sl_stop) } else { 0.0 },
                if tp_stop > 0.0 { en * (1.0 - tp_stop) } else { 0.0 },
            )
        };
        let entry_fee = entry * contracts * fee_frac;
        let pos = direction;
        let mut peak_px = if pos > 0 {
            entry + (peak_eq - cash + entry_fee) / contracts
        } else {
            entry - (peak_eq - cash + entry_fee) / contracts
        };
        let mut trough_px = if pos > 0 { f64::INFINITY } else { f64::NEG_INFINITY };
        let mut j = g;
        let mut exit_pending = false;

        loop {
            if exit_pending {
                let oj2 = open[j];
                let (ex, gross) = if pos > 0 {
                    let exv = oj2 * (1.0 - slip_frac);
                    (exv, (exv - entry) * contracts)
                } else {
                    let exv = oj2 * (1.0 + slip_frac);
                    (exv, (entry - exv) * contracts)
                };
                let p = gross - ex * contracts * fee_frac - entry_fee;
                cash += p;
                pnls[nt] = p;
                nt += 1;
                last_eq = cash;
                if j as i64 == next_de && day_k < nd {
                    day_eq[day_k] = last_eq;
                    day_k += 1;
                    next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
                }
                let _ = pos;
                i = j;
                break;
            }

            let sig_bar = if pos > 0 {
                if xl_c == usize::MAX || xl_c < j {
                    xl_c = next_set_bit(xl_bits, n, j);
                }
                xl_c
            } else {
                if xs_c == usize::MAX || xs_c < j {
                    xs_c = next_set_bit(xs_bits, n, j);
                }
                xs_c
            };
            let lim = if sig_bar < n { sig_bar } else { n - 1 };
            let barr_bar = next_barrier(high, low, hi_max, lo_min, block_size, j, lim, pos, stop, tp);
            let q_end = if barr_bar > sig_bar {
                if sig_bar < n { sig_bar } else { n }
            } else {
                barr_bar
            };

            // quiet bars [j, q_end): mark-to-market only
            while j < q_end {
                let cj = close[j];
                if pos > 0 {
                    if cj >= peak_px {
                        peak_eq = cash + contracts * (cj - entry) - entry_fee;
                        peak_px = cj;
                        peak_bar = j as i64;
                        trough_px = f64::INFINITY;
                    } else {
                        if cj < trough_px {
                            trough_px = cj;
                            let dd = (cash + contracts * (cj - entry) - entry_fee) / peak_eq - 1.0;
                            if dd < -max_dd_pct / 100.0 {
                                max_dd_pct = -dd * 100.0;
                            }
                        }
                        let dur = j as i64 - peak_bar;
                        if dur > max_dur {
                            max_dur = dur;
                        }
                        last_sample_eq = cash + contracts * (cj - entry) - entry_fee;
                        had_sample = true;
                    }
                } else {
                    if cj <= peak_px {
                        peak_eq = cash + contracts * (entry - cj) - entry_fee;
                        peak_px = cj;
                        peak_bar = j as i64;
                        trough_px = f64::NEG_INFINITY;
                    } else {
                        if cj > trough_px {
                            trough_px = cj;
                            let dd = (cash + contracts * (entry - cj) - entry_fee) / peak_eq - 1.0;
                            if dd < -max_dd_pct / 100.0 {
                                max_dd_pct = -dd * 100.0;
                            }
                        }
                        let dur = j as i64 - peak_bar;
                        if dur > max_dur {
                            max_dur = dur;
                        }
                        last_sample_eq = cash + contracts * (entry - cj) - entry_fee;
                        had_sample = true;
                    }
                }
                if j as i64 == next_de && day_k < nd {
                    last_eq = if pos > 0 {
                        cash + contracts * (cj - entry) - entry_fee
                    } else {
                        cash + contracts * (entry - cj) - entry_fee
                    };
                    day_eq[day_k] = last_eq;
                    day_k += 1;
                    next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
                }
                j += 1;
            }

            if j >= n {
                let cj2 = close[n - 1];
                let gross = if pos > 0 { (cj2 - entry) * contracts } else { (entry - cj2) * contracts };
                let p = gross - cj2 * contracts * fee_frac;
                pnls[nt] = p;
                nt += 1;
                cash += p;
                finished = true;
                break;
            }

            if j == barr_bar {
                let oo = open[j];
                let hh = high[j];
                let ll = low[j];
                let mut hit_px = 0.0f64;
                let mut is_stop = false;
                if pos > 0 {
                    if stop > 0.0 && ll <= stop {
                        is_stop = true;
                        hit_px = if oo < stop { oo } else { stop };
                    } else if tp > 0.0 && hh >= tp {
                        is_stop = false;
                        hit_px = if oo > tp { oo } else { tp };
                    }
                } else {
                    if stop > 0.0 && hh >= stop {
                        is_stop = true;
                        hit_px = if oo > stop { oo } else { stop };
                    } else if tp > 0.0 && ll <= tp {
                        is_stop = false;
                        hit_px = if oo < tp { oo } else { tp };
                    }
                }
                let (ex, gross) = if pos > 0 {
                    let exv = if is_stop { hit_px * (1.0 - slip_frac) } else { hit_px };
                    (exv, (exv - entry) * contracts)
                } else {
                    let exv = if is_stop { hit_px * (1.0 + slip_frac) } else { hit_px };
                    (exv, (entry - exv) * contracts)
                };
                let p = gross - ex * contracts * fee_frac - entry_fee;
                cash += p;
                pnls[nt] = p;
                nt += 1;
                last_eq = cash;
                if cash >= peak_eq {
                    peak_eq = cash;
                    peak_bar = j as i64;
                } else {
                    let dur = j as i64 - peak_bar;
                    if dur > max_dur {
                        max_dur = dur;
                    }
                    let dd = cash / peak_eq - 1.0;
                    if dd < -max_dd_pct / 100.0 {
                        max_dd_pct = -dd * 100.0;
                    }
                }
                last_sample_eq = cash;
                had_sample = true;
                if j as i64 == next_de && day_k < nd {
                    day_eq[day_k] = last_eq;
                    day_k += 1;
                    next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
                }
                i = if j == g { j } else { j + 1 };
                break;
            }

            // j == sig_bar < barr_bar: mark at close, exit at next open
            let cj = close[j];
            if pos > 0 {
                if cj >= peak_px {
                    peak_eq = cash + contracts * (cj - entry) - entry_fee;
                    peak_px = cj;
                    peak_bar = j as i64;
                    trough_px = f64::INFINITY;
                } else {
                    if cj < trough_px {
                        trough_px = cj;
                        let dd = (cash + contracts * (cj - entry) - entry_fee) / peak_eq - 1.0;
                        if dd < -max_dd_pct / 100.0 {
                            max_dd_pct = -dd * 100.0;
                        }
                    }
                    let dur = j as i64 - peak_bar;
                    if dur > max_dur {
                        max_dur = dur;
                    }
                    last_sample_eq = cash + contracts * (cj - entry) - entry_fee;
                    had_sample = true;
                }
            } else {
                if cj <= peak_px {
                    peak_eq = cash + contracts * (entry - cj) - entry_fee;
                    peak_px = cj;
                    peak_bar = j as i64;
                    trough_px = f64::NEG_INFINITY;
                } else {
                    if cj > trough_px {
                        trough_px = cj;
                        let dd = (cash + contracts * (entry - cj) - entry_fee) / peak_eq - 1.0;
                        if dd < -max_dd_pct / 100.0 {
                            max_dd_pct = -dd * 100.0;
                        }
                    }
                    let dur = j as i64 - peak_bar;
                    if dur > max_dur {
                        max_dur = dur;
                    }
                    last_sample_eq = cash + contracts * (entry - cj) - entry_fee;
                    had_sample = true;
                }
            }
            if j as i64 == next_de && day_k < nd {
                last_eq = if pos > 0 {
                    cash + contracts * (cj - entry) - entry_fee
                } else {
                    cash + contracts * (entry - cj) - entry_fee
                };
                day_eq[day_k] = last_eq;
                day_k += 1;
                next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
            }
            exit_pending = true;
            j += 1;
            if j >= n {
                let cj2 = close[n - 1];
                let gross = if pos > 0 { (cj2 - entry) * contracts } else { (entry - cj2) * contracts };
                let p = gross - cj2 * contracts * fee_frac;
                pnls[nt] = p;
                nt += 1;
                cash += p;
                finished = true;
                break;
            }
        }
    }

    while day_k < nd {
        day_eq[day_k] = last_eq;
        day_k += 1;
    }
    if had_sample && peak_bar >= 0 && last_sample_eq < peak_eq {
        let dur_end = n as i64 - peak_bar;
        if dur_end > max_dur {
            max_dur = dur_end;
        }
    }
    SimResult { n_trades: nt, max_dd_pct, max_dur }
}

unsafe fn slice_f64<'a>(p: *const f64, n: usize) -> &'a [f64] {
    std::slice::from_raw_parts(p, n)
}
unsafe fn slice_i64<'a>(p: *const i64, n: usize) -> &'a [i64] {
    std::slice::from_raw_parts(p, n)
}
unsafe fn slice_u64<'a>(p: *const u64, n: usize) -> &'a [u64] {
    std::slice::from_raw_parts(p, n)
}
unsafe fn slice_mut_f64<'a>(p: *mut f64, n: usize) -> &'a mut [f64] {
    std::slice::from_raw_parts_mut(p, n)
}
unsafe fn slice_mut_u64<'a>(p: *mut u64, n: usize) -> &'a mut [u64] {
    std::slice::from_raw_parts_mut(p, n)
}

/// Scan a f64 feature into symmetric bitsets: long = f > thr, short = f < -thr
/// (exclusive if thresholds overlap, matching the reference semantics).
#[no_mangle]
pub unsafe extern "C" fn kbt_scan_sym_f64(
    feature: *const f64,
    n: usize,
    thr: f64,
    out_long: *mut u64,
    out_short: *mut u64,
    n_words: usize,
) {
    let f = slice_f64(feature, n);
    let lo = slice_mut_u64(out_long, n_words);
    let so = slice_mut_u64(out_short, n_words);
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        scan_f64_avx2(f, thr, lo, so);
        return;
    }
    for w in 0..n_words {
        lo[w] = 0;
        so[w] = 0;
    }
    let neg = -thr;
    for i in 0..n {
        let v = f[i];
        let gt = v > thr;
        let lt = v < neg;
        if gt && !lt {
            lo[i >> 6] |= 1u64 << (i & 63);
        } else if lt && !gt {
            so[i >> 6] |= 1u64 << (i & 63);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_scan_sym_f32(
    feature: *const f32,
    n: usize,
    thr: f64,
    out_long: *mut u64,
    out_short: *mut u64,
    n_words: usize,
) {
    let f = std::slice::from_raw_parts(feature, n);
    let lo = slice_mut_u64(out_long, n_words);
    let so = slice_mut_u64(out_short, n_words);
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        scan_f32_avx2(f, thr as f32, lo, so);
        return;
    }
    for w in 0..n_words {
        lo[w] = 0;
        so[w] = 0;
    }
    let thr32 = thr as f32;
    let neg32 = (-thr) as f32;
    for i in 0..n {
        let v = f[i];
        let gt = v > thr32;
        let lt = v < neg32;
        if gt && !lt {
            lo[i >> 6] |= 1u64 << (i & 63);
        } else if lt && !gt {
            so[i >> 6] |= 1u64 << (i & 63);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_simulate_fast_bits(
    open: *const f64,
    high: *const f64,
    low: *const f64,
    close: *const f64,
    n: usize,
    long_bits: *const u64,
    short_bits: *const u64,
    xl_bits: *const u64,
    xs_bits: *const u64,
    n_words: usize,
    day_end: *const i64,
    nd: usize,
    hi_max: *const f64,
    lo_min: *const f64,
    n_blocks: usize,
    block_size: usize,
    contracts: f64,
    sl_stop: f64,
    tp_stop: f64,
    fee_frac: f64,
    slip_frac: f64,
    init_cash: f64,
    out_day_eq: *mut f64,
    out_pnls: *mut f64,
    pnls_cap: usize,
    out_nt: *mut i64,
    out_dd: *mut f64,
    out_dur: *mut i64,
) {
    let o = slice_f64(open, n);
    let h = slice_f64(high, n);
    let l = slice_f64(low, n);
    let c = slice_f64(close, n);
    let lb = slice_u64(long_bits, n_words);
    let sb = slice_u64(short_bits, n_words);
    let xlb = slice_u64(xl_bits, n_words);
    let xsb = slice_u64(xs_bits, n_words);
    let de = slice_i64(day_end, nd);
    let him = slice_f64(hi_max, n_blocks);
    let lom = slice_f64(lo_min, n_blocks);
    let deq = slice_mut_f64(out_day_eq, nd);
    let pn = slice_mut_f64(out_pnls, pnls_cap);
    let r = simulate_fast_bits(
        o, h, l, c, lb, sb, xlb, xsb, de, him, lom, block_size, contracts, sl_stop, tp_stop,
        fee_frac, slip_frac, init_cash, deq, pn,
    );
    *out_nt = r.n_trades as i64;
    *out_dd = r.max_dd_pct;
    *out_dur = r.max_dur;
}

/// Scan a feature (f64) with symmetric thresholds and simulate in one call.
#[no_mangle]
pub unsafe extern "C" fn kbt_run_threshold_f64(
    feature: *const f64,
    thr: f64,
    open: *const f64,
    high: *const f64,
    low: *const f64,
    close: *const f64,
    n: usize,
    xl_bits: *const u64,
    xs_bits: *const u64,
    n_words: usize,
    day_end: *const i64,
    nd: usize,
    hi_max: *const f64,
    lo_min: *const f64,
    n_blocks: usize,
    block_size: usize,
    contracts: f64,
    sl_stop: f64,
    tp_stop: f64,
    fee_frac: f64,
    slip_frac: f64,
    init_cash: f64,
    out_day_eq: *mut f64,
    out_pnls: *mut f64,
    pnls_cap: usize,
    out_nt: *mut i64,
    out_dd: *mut f64,
    out_dur: *mut i64,
) {
    let f = slice_f64(feature, n);
    let mut lo_buf = vec![0u64; n_words];
    let mut so_buf = vec![0u64; n_words];
    {
        let lo = &mut lo_buf[..];
        let so = &mut so_buf[..];
        let neg = -thr;
        for i in 0..n {
            let v = f[i];
            let gt = v > thr;
            let lt = v < neg;
            if gt && !lt {
                lo[i >> 6] |= 1u64 << (i & 63);
            } else if lt && !gt {
                so[i >> 6] |= 1u64 << (i & 63);
            }
        }
    }
    kbt_simulate_fast_bits(
        open, high, low, close, n,
        lo_buf.as_ptr(), so_buf.as_ptr(), xl_bits, xs_bits, n_words,
        day_end, nd, hi_max, lo_min, n_blocks, block_size,
        contracts, sl_stop, tp_stop, fee_frac, slip_frac, init_cash,
        out_day_eq, out_pnls, pnls_cap, out_nt, out_dd, out_dur,
    );
}

#[no_mangle]
pub unsafe extern "C" fn kbt_run_threshold_f32(
    feature: *const f32,
    thr: f64,
    open: *const f64,
    high: *const f64,
    low: *const f64,
    close: *const f64,
    n: usize,
    xl_bits: *const u64,
    xs_bits: *const u64,
    n_words: usize,
    day_end: *const i64,
    nd: usize,
    hi_max: *const f64,
    lo_min: *const f64,
    n_blocks: usize,
    block_size: usize,
    contracts: f64,
    sl_stop: f64,
    tp_stop: f64,
    fee_frac: f64,
    slip_frac: f64,
    init_cash: f64,
    out_day_eq: *mut f64,
    out_pnls: *mut f64,
    pnls_cap: usize,
    out_nt: *mut i64,
    out_dd: *mut f64,
    out_dur: *mut i64,
) {
    let f = std::slice::from_raw_parts(feature, n);
    let mut lo_buf = vec![0u64; n_words];
    let mut so_buf = vec![0u64; n_words];
    {
        let lo = &mut lo_buf[..];
        let so = &mut so_buf[..];
        let thr32 = thr as f32;
        let neg32 = (-thr) as f32;
        for i in 0..n {
            let v = f[i];
            let gt = v > thr32;
            let lt = v < neg32;
            if gt && !lt {
                lo[i >> 6] |= 1u64 << (i & 63);
            } else if lt && !gt {
                so[i >> 6] |= 1u64 << (i & 63);
            }
        }
    }
    kbt_simulate_fast_bits(
        open, high, low, close, n,
        lo_buf.as_ptr(), so_buf.as_ptr(), xl_bits, xs_bits, n_words,
        day_end, nd, hi_max, lo_min, n_blocks, block_size,
        contracts, sl_stop, tp_stop, fee_frac, slip_frac, init_cash,
        out_day_eq, out_pnls, pnls_cap, out_nt, out_dd, out_dur,
    );
}

// ---------------------------------------------------------------------------
// Parallel batch sweep (Rust-side thread pool, no per-config FFI calls)
// ---------------------------------------------------------------------------
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy)]
enum FeatureRef<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_f32_avx2(f: &[f32], thr: f32, lo: &mut [u64], so: &mut [u64]) {
    use std::arch::x86_64::*;
    let n = f.len();
    let n_words = lo.len();
    let vthr = _mm256_set1_ps(thr);
    let vneg = _mm256_set1_ps(-thr);
    for w in 0..n_words {
        let base = w * 64;
        let mut lw: u64 = 0;
        let mut sw: u64 = 0;
        if base + 64 <= n {
            for c in 0..8usize {
                let v = _mm256_loadu_ps(f.as_ptr().add(base + c * 8));
                let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(v, vthr);
                let lt = _mm256_cmp_ps::<_CMP_LT_OQ>(v, vneg);
                let gm = _mm256_movemask_ps(gt) as u32;
                let lm = _mm256_movemask_ps(lt) as u32;
                let lo_bits = gm & !lm;
                let so_bits = lm & !gm;
                lw |= (lo_bits as u64) << (c * 8);
                sw |= (so_bits as u64) << (c * 8);
            }
        } else {
            for i in base..base + 64 {
                if i < n {
                    let v = f[i];
                    let g = v > thr;
                    let l = v < -thr;
                    if g && !l {
                        lw |= 1u64 << (i - base);
                    } else if l && !g {
                        sw |= 1u64 << (i - base);
                    }
                }
            }
        }
        lo[w] = lw;
        so[w] = sw;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_f64_avx2(f: &[f64], thr: f64, lo: &mut [u64], so: &mut [u64]) {
    use std::arch::x86_64::*;
    let n = f.len();
    let n_words = lo.len();
    let vthr = _mm256_set1_pd(thr);
    let vneg = _mm256_set1_pd(-thr);
    for w in 0..n_words {
        let base = w * 64;
        let mut lw: u64 = 0;
        let mut sw: u64 = 0;
        if base + 64 <= n {
            for c in 0..16usize {
                let v = _mm256_loadu_pd(f.as_ptr().add(base + c * 4));
                let gt = _mm256_cmp_pd::<_CMP_GT_OQ>(v, vthr);
                let lt = _mm256_cmp_pd::<_CMP_LT_OQ>(v, vneg);
                let gm = _mm256_movemask_pd(gt) as u32;
                let lm = _mm256_movemask_pd(lt) as u32;
                let lo_bits = gm & !lm;
                let so_bits = lm & !gm;
                lw |= (lo_bits as u64) << (c * 4);
                sw |= (so_bits as u64) << (c * 4);
            }
        } else {
            for i in base..base + 64 {
                if i < n {
                    let v = f[i];
                    let g = v > thr;
                    let l = v < -thr;
                    if g && !l {
                        lw |= 1u64 << (i - base);
                    } else if l && !g {
                        sw |= 1u64 << (i - base);
                    }
                }
            }
        }
        lo[w] = lw;
        so[w] = sw;
    }
}

#[inline]
fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

unsafe fn scan_feature(feat: FeatureRef, thr: f64, lo: &mut [u64], so: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        match feat {
            FeatureRef::F32(f) => {
                scan_f32_avx2(f, thr as f32, lo, so);
                return;
            }
            FeatureRef::F64(f) => {
                scan_f64_avx2(f, thr, lo, so);
                return;
            }
        }
    }
    for w in 0..lo.len() {
        lo[w] = 0;
        so[w] = 0;
    }
    let n = match feat {
        FeatureRef::F32(f) => f.len(),
        FeatureRef::F64(f) => f.len(),
    };
    match feat {
        FeatureRef::F32(f) => {
            let thr32 = thr as f32;
            let neg32 = (-thr) as f32;
            if thr32 >= 0.0 {
                for i in 0..n {
                    let v = f[i];
                    if v > thr32 {
                        lo[i >> 6] |= 1u64 << (i & 63);
                    } else if v < neg32 {
                        so[i >> 6] |= 1u64 << (i & 63);
                    }
                }
            } else {
                for i in 0..n {
                    let v = f[i];
                    let gt = v > thr32;
                    let lt = v < neg32;
                    if gt && !lt {
                        lo[i >> 6] |= 1u64 << (i & 63);
                    } else if lt && !gt {
                        so[i >> 6] |= 1u64 << (i & 63);
                    }
                }
            }
        }
        FeatureRef::F64(f) => {
            let neg = -thr;
            if thr >= 0.0 {
                for i in 0..n {
                    let v = f[i];
                    if v > thr {
                        lo[i >> 6] |= 1u64 << (i & 63);
                    } else if v < neg {
                        so[i >> 6] |= 1u64 << (i & 63);
                    }
                }
            } else {
                for i in 0..n {
                    let v = f[i];
                    let gt = v > thr;
                    let lt = v < neg;
                    if gt && !lt {
                        lo[i >> 6] |= 1u64 << (i & 63);
                    } else if lt && !gt {
                        so[i >> 6] |= 1u64 << (i & 63);
                    }
                }
            }
        }
    }
}

pub struct SweepItem {
    pub day_eq: Vec<f64>,
    pub pnls: Vec<f64>,
    pub n_trades: usize,
    pub dd: f64,
    pub dur: i64,
}

pub struct SweepHandle {
    pub items: Vec<SweepItem>,
}

unsafe fn sweep_create_inner(
    feat: FeatureRef,
    thrs: &[f64],
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    xl_bits: &[u64],
    xs_bits: &[u64],
    n_words: usize,
    day_end: &[i64],
    hi_max: &[f64],
    lo_min: &[f64],
    block_size: usize,
    contracts: f64,
    sls: &[f64],
    tps: &[f64],
    fee_frac: f64,
    slip_frac: f64,
    init_cash: f64,
    workers: usize,
) -> *mut SweepHandle {
    let n = close.len();
    let nd = day_end.len();
    let m = thrs.len();
    let w = if workers == 0 { 1 } else { workers.min(m.max(1)) };
    let results: Vec<std::sync::Mutex<Option<SweepItem>>> =
        (0..m).map(|_| std::sync::Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..w {
            scope.spawn(|| {
                let mut lo = vec![0u64; n_words];
                let mut so = vec![0u64; n_words];
                let mut pn_buf = vec![0.0f64; n + 2];
                let mut deq = vec![0.0f64; nd];
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= m {
                        break;
                    }
                    scan_feature(feat, thrs[k], &mut lo, &mut so);
                    let r = simulate_fast_bits(
                        open, high, low, close, &lo, &so, xl_bits, xs_bits, day_end,
                        hi_max, lo_min, block_size, contracts, sls[k], tps[k],
                        fee_frac, slip_frac, init_cash, &mut deq, &mut pn_buf,
                    );
                    let item = SweepItem {
                        day_eq: deq[..nd].to_vec(),
                        pnls: pn_buf[..r.n_trades].to_vec(),
                        n_trades: r.n_trades,
                        dd: r.max_dd_pct,
                        dur: r.max_dur,
                    };
                    *results[k].lock().unwrap() = Some(item);
                }
            });
        }
    });
    let items: Vec<SweepItem> = results
        .into_iter()
        .map(|mu| mu.into_inner().unwrap().unwrap())
        .collect();
    Box::into_raw(Box::new(SweepHandle { items }))
}

#[no_mangle]
pub unsafe extern "C" fn kbt_sweep_create_f32(
    feature: *const f32,
    thresholds: *const f64,
    m: usize,
    open: *const f64,
    high: *const f64,
    low: *const f64,
    close: *const f64,
    n: usize,
    xl_bits: *const u64,
    xs_bits: *const u64,
    n_words: usize,
    day_end: *const i64,
    nd: usize,
    hi_max: *const f64,
    lo_min: *const f64,
    n_blocks: usize,
    block_size: usize,
    contracts: f64,
    sls: *const f64,
    tps: *const f64,
    fee_frac: f64,
    slip_frac: f64,
    init_cash: f64,
    workers: usize,
) -> *mut SweepHandle {
    let feat = FeatureRef::F32(std::slice::from_raw_parts(feature, n));
    let thrs = std::slice::from_raw_parts(thresholds, m);
    sweep_create_inner(
        feat, thrs, slice_f64(open, n), slice_f64(high, n), slice_f64(low, n), slice_f64(close, n),
        slice_u64(xl_bits, n_words), slice_u64(xs_bits, n_words), n_words,
        slice_i64(day_end, nd), slice_f64(hi_max, n_blocks), slice_f64(lo_min, n_blocks),
        block_size, contracts, std::slice::from_raw_parts(sls, m), std::slice::from_raw_parts(tps, m),
        fee_frac, slip_frac, init_cash, workers,
    )
}

#[no_mangle]
pub unsafe extern "C" fn kbt_sweep_create_f64(
    feature: *const f64,
    thresholds: *const f64,
    m: usize,
    open: *const f64,
    high: *const f64,
    low: *const f64,
    close: *const f64,
    n: usize,
    xl_bits: *const u64,
    xs_bits: *const u64,
    n_words: usize,
    day_end: *const i64,
    nd: usize,
    hi_max: *const f64,
    lo_min: *const f64,
    n_blocks: usize,
    block_size: usize,
    contracts: f64,
    sls: *const f64,
    tps: *const f64,
    fee_frac: f64,
    slip_frac: f64,
    init_cash: f64,
    workers: usize,
) -> *mut SweepHandle {
    let feat = FeatureRef::F64(std::slice::from_raw_parts(feature, n));
    let thrs = std::slice::from_raw_parts(thresholds, m);
    sweep_create_inner(
        feat, thrs, slice_f64(open, n), slice_f64(high, n), slice_f64(low, n), slice_f64(close, n),
        slice_u64(xl_bits, n_words), slice_u64(xs_bits, n_words), n_words,
        slice_i64(day_end, nd), slice_f64(hi_max, n_blocks), slice_f64(lo_min, n_blocks),
        block_size, contracts, std::slice::from_raw_parts(sls, m), std::slice::from_raw_parts(tps, m),
        fee_frac, slip_frac, init_cash, workers,
    )
}

#[no_mangle]
pub unsafe extern "C" fn kbt_sweep_len(h: *const SweepHandle) -> usize {
    let hh: &SweepHandle = &*h;
    hh.items.len()
}

#[no_mangle]
pub unsafe extern "C" fn kbt_sweep_meta(
    h: *const SweepHandle,
    idx: usize,
    out_nt: *mut i64,
    out_dd: *mut f64,
    out_dur: *mut i64,
) {
    let hh: &SweepHandle = &*h;
    let it = &hh.items[idx];
    *out_nt = it.n_trades as i64;
    *out_dd = it.dd;
    *out_dur = it.dur;
}

#[no_mangle]
pub unsafe extern "C" fn kbt_sweep_copy_day_eq(h: *const SweepHandle, idx: usize, out: *mut f64) {
    let hh: &SweepHandle = &*h;
    let it = &hh.items[idx];
    std::ptr::copy_nonoverlapping(it.day_eq.as_ptr(), out, it.day_eq.len());
}

#[no_mangle]
pub unsafe extern "C" fn kbt_sweep_copy_pnls(h: *const SweepHandle, idx: usize, out: *mut f64, cap: usize) -> usize {
    let hh: &SweepHandle = &*h;
    let it = &hh.items[idx];
    let k = it.pnls.len().min(cap);
    std::ptr::copy_nonoverlapping(it.pnls.as_ptr(), out, k);
    k
}

#[no_mangle]
pub unsafe extern "C" fn kbt_sweep_free(h: *mut SweepHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

// ---------------------------------------------------------------------------
// Advanced kernel (trade log, trailing/breakeven, time exit, sizing modes,
// limit/stop entry orders, partial take-profit) — mirrors kolibribt/_adv.py
// ---------------------------------------------------------------------------
pub struct AdvResult {
    pub n_trades: usize,
    pub max_dd_pct: f64,
    pub max_dur: i64,
}

fn block_summary_adv(high: &[f64], low: &[f64], block_size: usize) -> (Vec<f64>, Vec<f64>) {
    let n = high.len();
    let nb = (n + block_size - 1) / block_size;
    let mut hi = vec![0.0f64; nb];
    let mut lo = vec![0.0f64; nb];
    for b in 0..nb {
        let s0 = b * block_size;
        let e = (s0 + block_size).min(n);
        let mut hm = high[s0];
        let mut lm = low[s0];
        for i in (s0 + 1)..e {
            if high[i] > hm {
                hm = high[i];
            }
            if low[i] < lm {
                lm = low[i];
            }
        }
        hi[b] = hm;
        lo[b] = lm;
    }
    (hi, lo)
}

pub fn simulate_advanced_core(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    long_bits: &[u64],
    short_bits: &[u64],
    xl_bits: &[u64],
    xs_bits: &[u64],
    day_end: &[i64],
    contracts_arg: f64,
    sl_stop: f64,
    tp_stop: f64,
    fee_frac: f64,
    slip_frac: f64,
    init_cash: f64,
    trail_frac: f64,
    be_trigger_frac: f64,
    max_bars: i64,
    sizing_mode: i32,
    size_value: f64,
    entry_order_type: i32,
    entry_offset_frac: f64,
    entry_ttl: i64,
    partial_frac: f64,
    tp2_frac: f64,
    record_trades: bool,
    day_eq: &mut [f64],
    pnls: &mut [f64],
    tr_entry: &mut [i64],
    tr_exit: &mut [i64],
    tr_epx: &mut [f64],
    tr_xpx: &mut [f64],
    tr_side: &mut [i32],
    tr_reason: &mut [i32],
) -> AdvResult {
    const REASON_STOP: i32 = 1;
    const REASON_TP: i32 = 2;
    const REASON_SIGNAL: i32 = 3;
    const REASON_TIME: i32 = 4;
    const REASON_END: i32 = 5;
    const REASON_PARTIAL: i32 = 6;

    let n = close.len();
    let nd = day_end.len();
    let mut nt = 0usize;

    let mut cash = init_cash;
    let mut last_eq = init_cash;
    let mut day_k = 0usize;
    let mut next_de: i64 = if nd > 0 { day_end[0] } else { n as i64 };
    let mut i = 0usize;
    let mut xl_c: usize = usize::MAX;
    let mut xs_c: usize = usize::MAX;

    let mut peak_eq = init_cash;
    let mut peak_bar: i64 = -1;
    let mut max_dd_pct = 0.0f64;
    let mut max_dur: i64 = 0;
    let mut had_sample = false;
    let mut last_sample_eq = init_cash;

    let fast_mode = trail_frac <= 0.0 && be_trigger_frac <= 0.0;
    let (adv_hi_max, adv_lo_min) = if fast_mode {
        block_summary_adv(high, low, 128)
    } else {
        (Vec::new(), Vec::new())
    };

    let mut finished = false;
    while !finished {
        let el = next_set_bit(long_bits, n, i);
        let es = next_set_bit(short_bits, n, i);
        if el >= n && es >= n {
            break;
        }
        let (e, direction) = if es >= n || (el < n && el < es) { (el, 1i32) } else { (es, -1i32) };

        let mut g: i64;
        let mut fill: f64;
        if entry_order_type == 0 {
            g = (e + 1) as i64;
            if g as usize >= n {
                break;
            }
            let gu = g as usize;
            let oj = open[gu];
            fill = if direction > 0 { oj * (1.0 + slip_frac) } else { oj * (1.0 - slip_frac) };
        } else {
            let level = if direction > 0 {
                if entry_order_type == 1 { close[e] * (1.0 - entry_offset_frac) } else { close[e] * (1.0 + entry_offset_frac) }
            } else {
                if entry_order_type == 1 { close[e] * (1.0 + entry_offset_frac) } else { close[e] * (1.0 - entry_offset_frac) }
            };
            let start_j = e + 1;
            if start_j >= n {
                break;
            }
            let end_j: usize = if entry_ttl <= 0 { n - 1 } else { ((e as i64 + entry_ttl) as usize).min(n - 1) };
            g = -1;
            fill = 0.0;
            let mut jj = start_j;
            while jj <= end_j {
                if direction > 0 {
                    if entry_order_type == 1 {
                        if low[jj] <= level {
                            g = jj as i64;
                            fill = if open[jj] < level { open[jj] } else { level };
                            break;
                        }
                    } else if high[jj] >= level {
                        g = jj as i64;
                        fill = (if open[jj] > level { open[jj] } else { level }) * (1.0 + slip_frac);
                        break;
                    }
                } else if entry_order_type == 1 {
                    if high[jj] >= level {
                        g = jj as i64;
                        fill = if open[jj] > level { open[jj] } else { level };
                        break;
                    }
                } else if low[jj] <= level {
                    g = jj as i64;
                    fill = (if open[jj] < level { open[jj] } else { level }) * (1.0 - slip_frac);
                    break;
                }
                jj += 1;
            }
            if g < 0 {
                i = e + 1;
                while next_de < i as i64 && day_k < nd {
                    day_eq[day_k] = last_eq;
                    day_k += 1;
                    next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
                }
                continue;
            }
        }
        let gu = g as usize;
        while next_de < g && day_k < nd {
            day_eq[day_k] = last_eq;
            day_k += 1;
            next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
        }

        let entry = fill;
        let mut stop;
        let mut tp;
        if direction > 0 {
            stop = if sl_stop > 0.0 { entry * (1.0 - sl_stop) } else { 0.0 };
            tp = if tp_stop > 0.0 { entry * (1.0 + tp_stop) } else { 0.0 };
        } else {
            stop = if sl_stop > 0.0 { entry * (1.0 + sl_stop) } else { 0.0 };
            tp = if tp_stop > 0.0 { entry * (1.0 - tp_stop) } else { 0.0 };
        }

        let mut c_trade = if sizing_mode == 1 {
            if sl_stop > 0.0 { (size_value * init_cash) / (sl_stop * entry) } else { contracts_arg }
        } else if sizing_mode == 2 {
            size_value / entry
        } else if sizing_mode == 3 {
            size_value * init_cash / entry
        } else {
            contracts_arg
        };
        if c_trade <= 0.0 {
            c_trade = contracts_arg;
        }
        let entry_fee = entry * c_trade * fee_frac;
        let mut pos = direction;
        let mut pos_size = c_trade;
        let mut entry_fee_rem = entry_fee;
        let mut partial_done = false;
        let mut peak_px = if pos > 0 {
            entry + (peak_eq - cash + entry_fee_rem) / pos_size
        } else {
            entry - (peak_eq - cash + entry_fee_rem) / pos_size
        };
        let mut trough_px = if pos > 0 { f64::INFINITY } else { f64::NEG_INFINITY };
        let mut best_px = entry;
        let mut j = gu;
        let mut exit_pending = false;

        if fast_mode {
            let gu_saved = gu;
            loop {
                if exit_pending {
                    let oj2 = open[j];
                    let (ex, gross) = if pos > 0 {
                        let exv = oj2 * (1.0 - slip_frac);
                        (exv, (exv - entry) * pos_size)
                    } else {
                        let exv = oj2 * (1.0 + slip_frac);
                        (exv, (entry - exv) * pos_size)
                    };
                    let p = gross - ex * pos_size * fee_frac - entry_fee_rem;
                    cash += p;
                    pnls[nt] = p;
                    if record_trades {
                        tr_entry[nt] = gu_saved as i64;
                        tr_exit[nt] = j as i64;
                        tr_epx[nt] = entry;
                        tr_xpx[nt] = ex;
                        tr_side[nt] = pos;
                        tr_reason[nt] = REASON_SIGNAL;
                    }
                    nt += 1;
                    last_eq = cash;
                    if j as i64 == next_de && day_k < nd {
                        day_eq[day_k] = last_eq;
                        day_k += 1;
                        next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
                    }
                    let _ = pos;
                    i = j;
                    break;
                }
                let time_bar: usize = if max_bars > 0 { gu_saved + max_bars as usize } else { usize::MAX };
                if j >= time_bar {
                    let oj3 = open[j];
                    let (ex, gross) = if pos > 0 {
                        let exv = oj3 * (1.0 - slip_frac);
                        (exv, (exv - entry) * pos_size)
                    } else {
                        let exv = oj3 * (1.0 + slip_frac);
                        (exv, (entry - exv) * pos_size)
                    };
                    let p = gross - ex * pos_size * fee_frac - entry_fee_rem;
                    cash += p;
                    pnls[nt] = p;
                    if record_trades {
                        tr_entry[nt] = gu_saved as i64;
                        tr_exit[nt] = j as i64;
                        tr_epx[nt] = entry;
                        tr_xpx[nt] = ex;
                        tr_side[nt] = pos;
                        tr_reason[nt] = REASON_TIME;
                    }
                    nt += 1;
                    last_eq = cash;
                    if j as i64 == next_de && day_k < nd {
                        day_eq[day_k] = last_eq;
                        day_k += 1;
                        next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
                    }
                    let _ = pos;
                    i = j;
                    break;
                }

                let sig_bar = if pos > 0 {
                    if xl_c == usize::MAX || xl_c < j {
                        xl_c = next_set_bit(xl_bits, n, j);
                    }
                    xl_c
                } else {
                    if xs_c == usize::MAX || xs_c < j {
                        xs_c = next_set_bit(xs_bits, n, j);
                    }
                    xs_c
                };
                let mut limit = n - 1;
                if sig_bar < limit {
                    limit = sig_bar;
                }
                if max_bars > 0 && time_bar > 0 && time_bar - 1 < limit {
                    limit = time_bar - 1;
                }
                let barr_bar = if j > limit {
                    limit + 1
                } else {
                    next_barrier(high, low, &adv_hi_max, &adv_lo_min, 128, j, limit, pos, stop, tp)
                };
                let mut q_end = barr_bar;
                if sig_bar < q_end {
                    q_end = sig_bar;
                }
                if time_bar < q_end {
                    q_end = time_bar;
                }
                if n < q_end {
                    q_end = n;
                }

                // quiet bars [j, q_end): mark to market only
                while j < q_end {
                    let cj = close[j];
                    if pos > 0 {
                        if cj >= peak_px {
                            peak_eq = cash + pos_size * (cj - entry) - entry_fee_rem;
                            peak_px = cj;
                            peak_bar = j as i64;
                            trough_px = f64::INFINITY;
                        } else {
                            if cj < trough_px {
                                trough_px = cj;
                                let dd = (cash + pos_size * (cj - entry) - entry_fee_rem) / peak_eq - 1.0;
                                if dd < -max_dd_pct / 100.0 {
                                    max_dd_pct = -dd * 100.0;
                                }
                            }
                            let dur = j as i64 - peak_bar;
                            if dur > max_dur {
                                max_dur = dur;
                            }
                            last_sample_eq = cash + pos_size * (cj - entry) - entry_fee_rem;
                            had_sample = true;
                        }
                    } else if cj <= peak_px {
                        peak_eq = cash + pos_size * (entry - cj) - entry_fee_rem;
                        peak_px = cj;
                        peak_bar = j as i64;
                        trough_px = f64::NEG_INFINITY;
                    } else {
                        if cj > trough_px {
                            trough_px = cj;
                            let dd = (cash + pos_size * (entry - cj) - entry_fee_rem) / peak_eq - 1.0;
                            if dd < -max_dd_pct / 100.0 {
                                max_dd_pct = -dd * 100.0;
                            }
                        }
                        let dur = j as i64 - peak_bar;
                        if dur > max_dur {
                            max_dur = dur;
                        }
                        last_sample_eq = cash + pos_size * (entry - cj) - entry_fee_rem;
                        had_sample = true;
                    }
                    if j as i64 == next_de && day_k < nd {
                        last_eq = if pos > 0 {
                            cash + pos_size * (cj - entry) - entry_fee_rem
                        } else {
                            cash + pos_size * (entry - cj) - entry_fee_rem
                        };
                        day_eq[day_k] = last_eq;
                        day_k += 1;
                        next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
                    }
                    j += 1;
                }

                if j >= n {
                    let cj2 = close[n - 1];
                    let gross = if pos > 0 { (cj2 - entry) * pos_size } else { (entry - cj2) * pos_size };
                    let p = gross - cj2 * pos_size * fee_frac;
                    pnls[nt] = p;
                    if record_trades {
                        tr_entry[nt] = gu_saved as i64;
                        tr_exit[nt] = (n - 1) as i64;
                        tr_epx[nt] = entry;
                        tr_xpx[nt] = cj2;
                        tr_side[nt] = pos;
                        tr_reason[nt] = REASON_END;
                    }
                    nt += 1;
                    cash += p;
                    finished = true;
                    break;
                }
                if j >= time_bar {
                    continue;
                }
                if j == barr_bar {
                    let oo = open[j];
                    let hh = high[j];
                    let ll = low[j];
                    let mut hit = false;
                    let mut is_stop = false;
                    let mut hit_px = 0.0f64;
                    if pos > 0 {
                        if stop > 0.0 && ll <= stop {
                            hit = true;
                            is_stop = true;
                            hit_px = if oo < stop { oo } else { stop };
                        } else if tp > 0.0 && hh >= tp {
                            hit = true;
                            is_stop = false;
                            hit_px = if oo > tp { oo } else { tp };
                        }
                    } else if stop > 0.0 && hh >= stop {
                        hit = true;
                        is_stop = true;
                        hit_px = if oo > stop { oo } else { stop };
                    } else if tp > 0.0 && ll <= tp {
                        hit = true;
                        is_stop = false;
                        hit_px = if oo < tp { oo } else { tp };
                    }
                    if hit {
                        let (ex, gross) = if pos > 0 {
                            let exv = if is_stop { hit_px * (1.0 - slip_frac) } else { hit_px };
                            (exv, (exv - entry) * pos_size)
                        } else {
                            let exv = if is_stop { hit_px * (1.0 + slip_frac) } else { hit_px };
                            (exv, (entry - exv) * pos_size)
                        };
                        if !is_stop && partial_frac > 0.0 && !partial_done {
                            let qty = pos_size * partial_frac;
                            let fee_part = ex * qty * fee_frac;
                            let entry_fee_part = entry_fee_rem * partial_frac;
                            let p = gross * partial_frac - fee_part - entry_fee_part;
                            cash += p;
                            pnls[nt] = p;
                            if record_trades {
                                tr_entry[nt] = gu_saved as i64;
                                tr_exit[nt] = j as i64;
                                tr_epx[nt] = entry;
                                tr_xpx[nt] = ex;
                                tr_side[nt] = pos;
                                tr_reason[nt] = REASON_PARTIAL;
                            }
                            nt += 1;
                            pos_size -= qty;
                            entry_fee_rem -= entry_fee_part;
                            partial_done = true;
                            peak_px = if pos > 0 {
                                entry + (peak_eq - cash + entry_fee_rem) / pos_size
                            } else {
                                entry - (peak_eq - cash + entry_fee_rem) / pos_size
                            };
                            trough_px = if pos > 0 { f64::INFINITY } else { f64::NEG_INFINITY };
                            if tp2_frac > 0.0 {
                                tp = if pos > 0 { entry * (1.0 + tp2_frac) } else { entry * (1.0 - tp2_frac) };
                            } else {
                                tp = 0.0;
                            }
                            // mark close at the partial bar, then check exit signal at close
                            let cj = close[j];
                            if pos > 0 {
                                if cj >= peak_px {
                                    peak_eq = cash + pos_size * (cj - entry) - entry_fee_rem;
                                    peak_px = cj;
                                    peak_bar = j as i64;
                                    trough_px = f64::INFINITY;
                                } else {
                                    if cj < trough_px {
                                        trough_px = cj;
                                        let dd = (cash + pos_size * (cj - entry) - entry_fee_rem) / peak_eq - 1.0;
                                        if dd < -max_dd_pct / 100.0 {
                                            max_dd_pct = -dd * 100.0;
                                        }
                                    }
                                    let dur = j as i64 - peak_bar;
                                    if dur > max_dur {
                                        max_dur = dur;
                                    }
                                    last_sample_eq = cash + pos_size * (cj - entry) - entry_fee_rem;
                                    had_sample = true;
                                }
                            } else if cj <= peak_px {
                                peak_eq = cash + pos_size * (entry - cj) - entry_fee_rem;
                                peak_px = cj;
                                peak_bar = j as i64;
                                trough_px = f64::NEG_INFINITY;
                            } else {
                                if cj > trough_px {
                                    trough_px = cj;
                                    let dd = (cash + pos_size * (entry - cj) - entry_fee_rem) / peak_eq - 1.0;
                                    if dd < -max_dd_pct / 100.0 {
                                        max_dd_pct = -dd * 100.0;
                                    }
                                }
                                let dur = j as i64 - peak_bar;
                                if dur > max_dur {
                                    max_dur = dur;
                                }
                                last_sample_eq = cash + pos_size * (entry - cj) - entry_fee_rem;
                                had_sample = true;
                            }
                            if j as i64 == next_de && day_k < nd {
                                last_eq = if pos > 0 {
                                    cash + pos_size * (cj - entry) - entry_fee_rem
                                } else {
                                    cash + pos_size * (entry - cj) - entry_fee_rem
                                };
                                day_eq[day_k] = last_eq;
                                day_k += 1;
                                next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
                            }
                            if pos > 0 {
                                if xl_c == usize::MAX || xl_c < j {
                                    xl_c = next_set_bit(xl_bits, n, j);
                                }
                                if xl_c == j {
                                    exit_pending = true;
                                }
                            } else {
                                if xs_c == usize::MAX || xs_c < j {
                                    xs_c = next_set_bit(xs_bits, n, j);
                                }
                                if xs_c == j {
                                    exit_pending = true;
                                }
                            }
                            j += 1;
                            if j >= n {
                                let cj2 = close[n - 1];
                                let gross2 = if pos > 0 { (cj2 - entry) * pos_size } else { (entry - cj2) * pos_size };
                                let p2 = gross2 - cj2 * pos_size * fee_frac;
                                pnls[nt] = p2;
                                if record_trades {
                                    tr_entry[nt] = gu_saved as i64;
                                    tr_exit[nt] = (n - 1) as i64;
                                    tr_epx[nt] = entry;
                                    tr_xpx[nt] = cj2;
                                    tr_side[nt] = pos;
                                    tr_reason[nt] = REASON_END;
                                }
                                nt += 1;
                                cash += p2;
                                finished = true;
                                break;
                            }
                            continue;
                        } else {
                            let p = gross - ex * pos_size * fee_frac - entry_fee_rem;
                            cash += p;
                            pnls[nt] = p;
                            if record_trades {
                                tr_entry[nt] = gu_saved as i64;
                                tr_exit[nt] = j as i64;
                                tr_epx[nt] = entry;
                                tr_xpx[nt] = ex;
                                tr_side[nt] = pos;
                                tr_reason[nt] = if is_stop { REASON_STOP } else { REASON_TP };
                            }
                            nt += 1;
                            pos = 0;
                            last_eq = cash;
                            if cash >= peak_eq {
                                peak_eq = cash;
                                peak_bar = j as i64;
                            } else {
                                let dur = j as i64 - peak_bar;
                                if dur > max_dur {
                                    max_dur = dur;
                                }
                                let dd = cash / peak_eq - 1.0;
                                if dd < -max_dd_pct / 100.0 {
                                    max_dd_pct = -dd * 100.0;
                                }
                            }
                            last_sample_eq = cash;
                            had_sample = true;
                            if j as i64 == next_de && day_k < nd {
                                day_eq[day_k] = last_eq;
                                day_k += 1;
                                next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
                            }
                            i = if j == gu_saved { j } else { j + 1 };
                            break;
                        }
                    }
                }

                // j == sig_bar (< barr_bar, < time_bar): close mark, arm exit at next open
                let cj = close[j];
                if pos > 0 {
                    if cj >= peak_px {
                        peak_eq = cash + pos_size * (cj - entry) - entry_fee_rem;
                        peak_px = cj;
                        peak_bar = j as i64;
                        trough_px = f64::INFINITY;
                    } else {
                        if cj < trough_px {
                            trough_px = cj;
                            let dd = (cash + pos_size * (cj - entry) - entry_fee_rem) / peak_eq - 1.0;
                            if dd < -max_dd_pct / 100.0 {
                                max_dd_pct = -dd * 100.0;
                            }
                        }
                        let dur = j as i64 - peak_bar;
                        if dur > max_dur {
                            max_dur = dur;
                        }
                        last_sample_eq = cash + pos_size * (cj - entry) - entry_fee_rem;
                        had_sample = true;
                    }
                } else if cj <= peak_px {
                    peak_eq = cash + pos_size * (entry - cj) - entry_fee_rem;
                    peak_px = cj;
                    peak_bar = j as i64;
                    trough_px = f64::NEG_INFINITY;
                } else {
                    if cj > trough_px {
                        trough_px = cj;
                        let dd = (cash + pos_size * (entry - cj) - entry_fee_rem) / peak_eq - 1.0;
                        if dd < -max_dd_pct / 100.0 {
                            max_dd_pct = -dd * 100.0;
                        }
                    }
                    let dur = j as i64 - peak_bar;
                    if dur > max_dur {
                        max_dur = dur;
                    }
                    last_sample_eq = cash + pos_size * (entry - cj) - entry_fee_rem;
                    had_sample = true;
                }
                if j as i64 == next_de && day_k < nd {
                    last_eq = if pos > 0 {
                        cash + pos_size * (cj - entry) - entry_fee_rem
                    } else {
                        cash + pos_size * (entry - cj) - entry_fee_rem
                    };
                    day_eq[day_k] = last_eq;
                    day_k += 1;
                    next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
                }
                if pos > 0 {
                    if xl_c == usize::MAX || xl_c < j {
                        xl_c = next_set_bit(xl_bits, n, j);
                    }
                    if xl_c == j {
                        exit_pending = true;
                    }
                } else {
                    if xs_c == usize::MAX || xs_c < j {
                        xs_c = next_set_bit(xs_bits, n, j);
                    }
                    if xs_c == j {
                        exit_pending = true;
                    }
                }
                j += 1;
                if j >= n {
                    let cj2 = close[n - 1];
                    let gross = if pos > 0 { (cj2 - entry) * pos_size } else { (entry - cj2) * pos_size };
                    let p = gross - cj2 * pos_size * fee_frac;
                    pnls[nt] = p;
                    if record_trades {
                        tr_entry[nt] = gu_saved as i64;
                        tr_exit[nt] = (n - 1) as i64;
                        tr_epx[nt] = entry;
                        tr_xpx[nt] = cj2;
                        tr_side[nt] = pos;
                        tr_reason[nt] = REASON_END;
                    }
                    nt += 1;
                    cash += p;
                    finished = true;
                    break;
                }
            }
        } else {
        loop {
            if exit_pending {
                let oj2 = open[j];
                let (ex, gross) = if pos > 0 {
                    let exv = oj2 * (1.0 - slip_frac);
                    (exv, (exv - entry) * pos_size)
                } else {
                    let exv = oj2 * (1.0 + slip_frac);
                    (exv, (entry - exv) * pos_size)
                };
                let p = gross - ex * pos_size * fee_frac - entry_fee_rem;
                cash += p;
                pnls[nt] = p;
                if record_trades {
                    tr_entry[nt] = gu as i64;
                    tr_exit[nt] = j as i64;
                    tr_epx[nt] = entry;
                    tr_xpx[nt] = ex;
                    tr_side[nt] = pos;
                    tr_reason[nt] = REASON_SIGNAL;
                }
                nt += 1;
                last_eq = cash;
                if j as i64 == next_de && day_k < nd {
                    day_eq[day_k] = last_eq;
                    day_k += 1;
                    next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
                }
                let _ = pos;
                i = j;
                break;
            }

            if max_bars > 0 && (j as i64 - gu as i64) >= max_bars {
                let oj3 = open[j];
                let (ex, gross) = if pos > 0 {
                    let exv = oj3 * (1.0 - slip_frac);
                    (exv, (exv - entry) * pos_size)
                } else {
                    let exv = oj3 * (1.0 + slip_frac);
                    (exv, (entry - exv) * pos_size)
                };
                let p = gross - ex * pos_size * fee_frac - entry_fee_rem;
                cash += p;
                pnls[nt] = p;
                if record_trades {
                    tr_entry[nt] = gu as i64;
                    tr_exit[nt] = j as i64;
                    tr_epx[nt] = entry;
                    tr_xpx[nt] = ex;
                    tr_side[nt] = pos;
                    tr_reason[nt] = REASON_TIME;
                }
                nt += 1;
                last_eq = cash;
                if j as i64 == next_de && day_k < nd {
                    day_eq[day_k] = last_eq;
                    day_k += 1;
                    next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
                }
                let _ = pos;
                i = j;
                break;
            }

            let oo = open[j];
            let hh = high[j];
            let ll = low[j];
            let mut hit = false;
            let mut is_stop = false;
            let mut hit_px = 0.0f64;
            if pos > 0 {
                if stop > 0.0 && ll <= stop {
                    hit = true;
                    is_stop = true;
                    hit_px = if oo < stop { oo } else { stop };
                } else if tp > 0.0 && hh >= tp {
                    hit = true;
                    is_stop = false;
                    hit_px = if oo > tp { oo } else { tp };
                }
            } else if stop > 0.0 && hh >= stop {
                hit = true;
                is_stop = true;
                hit_px = if oo > stop { oo } else { stop };
            } else if tp > 0.0 && ll <= tp {
                hit = true;
                is_stop = false;
                hit_px = if oo < tp { oo } else { tp };
            }
            if hit {
                let (ex, gross) = if pos > 0 {
                    let exv = if is_stop { hit_px * (1.0 - slip_frac) } else { hit_px };
                    (exv, (exv - entry) * pos_size)
                } else {
                    let exv = if is_stop { hit_px * (1.0 + slip_frac) } else { hit_px };
                    (exv, (entry - exv) * pos_size)
                };
                if !is_stop && partial_frac > 0.0 && !partial_done {
                    let qty = pos_size * partial_frac;
                    let fee_part = ex * qty * fee_frac;
                    let entry_fee_part = entry_fee_rem * partial_frac;
                    let p = gross * partial_frac - fee_part - entry_fee_part;
                    cash += p;
                    pnls[nt] = p;
                    if record_trades {
                        tr_entry[nt] = gu as i64;
                        tr_exit[nt] = j as i64;
                        tr_epx[nt] = entry;
                        tr_xpx[nt] = ex;
                        tr_side[nt] = pos;
                        tr_reason[nt] = REASON_PARTIAL;
                    }
                    nt += 1;
                    pos_size -= qty;
                    entry_fee_rem -= entry_fee_part;
                    partial_done = true;
                    peak_px = if pos > 0 {
                        entry + (peak_eq - cash + entry_fee_rem) / pos_size
                    } else {
                        entry - (peak_eq - cash + entry_fee_rem) / pos_size
                    };
                    trough_px = if pos > 0 { f64::INFINITY } else { f64::NEG_INFINITY };
                    if tp2_frac > 0.0 {
                        tp = if pos > 0 { entry * (1.0 + tp2_frac) } else { entry * (1.0 - tp2_frac) };
                    } else {
                        tp = 0.0;
                    }
                } else {
                    let p = gross - ex * pos_size * fee_frac - entry_fee_rem;
                    cash += p;
                    pnls[nt] = p;
                    if record_trades {
                        tr_entry[nt] = gu as i64;
                        tr_exit[nt] = j as i64;
                        tr_epx[nt] = entry;
                        tr_xpx[nt] = ex;
                        tr_side[nt] = pos;
                        tr_reason[nt] = if is_stop { REASON_STOP } else { REASON_TP };
                    }
                    nt += 1;
                    pos = 0;
                    last_eq = cash;
                    if cash >= peak_eq {
                        peak_eq = cash;
                        peak_bar = j as i64;
                    } else {
                        let dur = j as i64 - peak_bar;
                        if dur > max_dur {
                            max_dur = dur;
                        }
                        let dd = cash / peak_eq - 1.0;
                        if dd < -max_dd_pct / 100.0 {
                            max_dd_pct = -dd * 100.0;
                        }
                    }
                    last_sample_eq = cash;
                    had_sample = true;
                    if j as i64 == next_de && day_k < nd {
                        day_eq[day_k] = last_eq;
                        day_k += 1;
                        next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
                    }
                    i = if j == gu { j } else { j + 1 };
                    break;
                }
            }

            // mark-to-market close
            let cj = close[j];
            if pos > 0 {
                if cj >= peak_px {
                    peak_eq = cash + pos_size * (cj - entry) - entry_fee_rem;
                    peak_px = cj;
                    peak_bar = j as i64;
                    trough_px = f64::INFINITY;
                } else {
                    if cj < trough_px {
                        trough_px = cj;
                        let dd = (cash + pos_size * (cj - entry) - entry_fee_rem) / peak_eq - 1.0;
                        if dd < -max_dd_pct / 100.0 {
                            max_dd_pct = -dd * 100.0;
                        }
                    }
                    let dur = j as i64 - peak_bar;
                    if dur > max_dur {
                        max_dur = dur;
                    }
                    last_sample_eq = cash + pos_size * (cj - entry) - entry_fee_rem;
                    had_sample = true;
                }
            } else if cj <= peak_px {
                peak_eq = cash + pos_size * (entry - cj) - entry_fee_rem;
                peak_px = cj;
                peak_bar = j as i64;
                trough_px = f64::NEG_INFINITY;
            } else {
                if cj > trough_px {
                    trough_px = cj;
                    let dd = (cash + pos_size * (entry - cj) - entry_fee_rem) / peak_eq - 1.0;
                    if dd < -max_dd_pct / 100.0 {
                        max_dd_pct = -dd * 100.0;
                    }
                }
                let dur = j as i64 - peak_bar;
                if dur > max_dur {
                    max_dur = dur;
                }
                last_sample_eq = cash + pos_size * (entry - cj) - entry_fee_rem;
                had_sample = true;
            }
            if j as i64 == next_de && day_k < nd {
                last_eq = if pos > 0 {
                    cash + pos_size * (cj - entry) - entry_fee_rem
                } else {
                    cash + pos_size * (entry - cj) - entry_fee_rem
                };
                day_eq[day_k] = last_eq;
                day_k += 1;
                next_de = if day_k < nd { day_end[day_k] } else { n as i64 };
            }

            // exit signal at this close
            if pos > 0 {
                if xl_c == usize::MAX || xl_c < j {
                    xl_c = next_set_bit(xl_bits, n, j);
                }
                if xl_c == j {
                    exit_pending = true;
                }
            } else {
                if xs_c == usize::MAX || xs_c < j {
                    xs_c = next_set_bit(xs_bits, n, j);
                }
                if xs_c == j {
                    exit_pending = true;
                }
            }

            if trail_frac > 0.0 {
                if pos > 0 {
                    if hh > best_px {
                        best_px = hh;
                    }
                    let ns = best_px * (1.0 - trail_frac);
                    if stop <= 0.0 || ns > stop {
                        stop = ns;
                    }
                } else {
                    if ll < best_px {
                        best_px = ll;
                    }
                    let ns = best_px * (1.0 + trail_frac);
                    if stop <= 0.0 || ns < stop {
                        stop = ns;
                    }
                }
            }
            if be_trigger_frac > 0.0 {
                if pos > 0 {
                    if hh >= entry * (1.0 + be_trigger_frac) && (stop <= 0.0 || stop < entry) {
                        stop = entry;
                    }
                } else if ll <= entry * (1.0 - be_trigger_frac) && (stop <= 0.0 || stop > entry) {
                    stop = entry;
                }
            }

            j += 1;
            if j >= n {
                let cj2 = close[n - 1];
                let gross = if pos > 0 { (cj2 - entry) * pos_size } else { (entry - cj2) * pos_size };
                let p = gross - cj2 * pos_size * fee_frac;
                pnls[nt] = p;
                if record_trades {
                    tr_entry[nt] = gu as i64;
                    tr_exit[nt] = (n - 1) as i64;
                    tr_epx[nt] = entry;
                    tr_xpx[nt] = cj2;
                    tr_side[nt] = pos;
                    tr_reason[nt] = REASON_END;
                }
                nt += 1;
                cash += p;
                finished = true;
                break;
            }
        }
        }

    }

    while day_k < nd {
        day_eq[day_k] = last_eq;
        day_k += 1;
    }
    if had_sample && peak_bar >= 0 && last_sample_eq < peak_eq {
        let dur_end = n as i64 - peak_bar;
        if dur_end > max_dur {
            max_dur = dur_end;
        }
    }
    AdvResult { n_trades: nt, max_dd_pct, max_dur }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_simulate_advanced(
    open: *const f64,
    high: *const f64,
    low: *const f64,
    close: *const f64,
    n: usize,
    long_bits: *const u64,
    short_bits: *const u64,
    xl_bits: *const u64,
    xs_bits: *const u64,
    n_words: usize,
    day_end: *const i64,
    nd: usize,
    contracts: f64,
    sl_stop: f64,
    tp_stop: f64,
    fee_frac: f64,
    slip_frac: f64,
    init_cash: f64,
    trail_frac: f64,
    be_trigger_frac: f64,
    max_bars: i64,
    sizing_mode: i32,
    size_value: f64,
    entry_order_type: i32,
    entry_offset_frac: f64,
    entry_ttl: i64,
    partial_frac: f64,
    tp2_frac: f64,
    record_trades: i32,
    max_trades: usize,
    out_day_eq: *mut f64,
    out_pnls: *mut f64,
    out_entry: *mut i64,
    out_exit: *mut i64,
    out_epx: *mut f64,
    out_xpx: *mut f64,
    out_side: *mut i32,
    out_reason: *mut i32,
    out_nt: *mut i64,
    out_dd: *mut f64,
    out_dur: *mut i64,
) {
    let cap = if max_trades > 0 { max_trades } else { 1 };
    let r = simulate_advanced_core(
        slice_f64(open, n), slice_f64(high, n), slice_f64(low, n), slice_f64(close, n),
        slice_u64(long_bits, n_words), slice_u64(short_bits, n_words),
        slice_u64(xl_bits, n_words), slice_u64(xs_bits, n_words),
        slice_i64(day_end, nd),
        contracts, sl_stop, tp_stop, fee_frac, slip_frac, init_cash,
        trail_frac, be_trigger_frac, max_bars, sizing_mode, size_value,
        entry_order_type, entry_offset_frac, entry_ttl, partial_frac, tp2_frac,
        record_trades != 0,
        slice_mut_f64(out_day_eq, nd), slice_mut_f64(out_pnls, cap),
        std::slice::from_raw_parts_mut(out_entry, cap),
        std::slice::from_raw_parts_mut(out_exit, cap),
        slice_mut_f64(out_epx, cap), slice_mut_f64(out_xpx, cap),
        std::slice::from_raw_parts_mut(out_side, cap),
        std::slice::from_raw_parts_mut(out_reason, cap),
    );
    *out_nt = r.n_trades as i64;
    *out_dd = r.max_dd_pct;
    *out_dur = r.max_dur;
}
