//! High-level single-symbol strategy runner: rule strings -> bitsets -> kernel.
use crate::rules;
use crate::simulate_advanced_core;
use std::ffi::CStr;
use std::os::raw::c_char;
use std::slice;

unsafe fn cstr(p: *const c_char) -> Result<String, String> {
    if p.is_null() { return Err("null string".into()); }
    CStr::from_ptr(p).to_str().map(|s| s.to_string()).map_err(|_| "invalid UTF-8".into())
}
unsafe fn set_err(buf: *mut u8, cap: usize, msg: &str) {
    if buf.is_null() || cap == 0 { return; }
    let m = msg.as_bytes().len().min(cap - 1);
    std::ptr::copy_nonoverlapping(msg.as_bytes().as_ptr(), buf, m);
    *buf.add(m) = 0;
}
fn pack_bits(mask: &[u8]) -> Vec<u64> {
    let n = mask.len();
    let mut out = vec![0u64; (n + 63) / 64];
    for i in 0..n { if mask[i] != 0 { out[i >> 6] |= 1u64 << (i & 63); } }
    out
}
fn leak_vec<T>(mut v: Vec<T>) -> *mut T { let p = v.as_mut_ptr(); std::mem::forget(v); p }

#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn kbt_strategy_run(
    le_ptr: *const u8, le_len: usize,
    lx_ptr: *const u8, lx_len: usize,
    se_ptr: *const u8, se_len: usize,
    sx_ptr: *const u8, sx_len: usize,
    n: usize,
    n_cols: usize, col_names: *const *const c_char, col_ptrs: *const *const f64,
    n_params: usize, param_names: *const *const c_char, param_vals: *const f64,
    day_end: *const i64, nd: usize,
    contracts: f64, sl_stop: f64, tp_stop: f64, fee_frac: f64, slip_frac: f64, init_cash: f64,
    trail_frac: f64, be_trigger_frac: f64, max_bars: i64,
    sizing_mode: i32, size_value: f64, entry_order_type: i32, entry_offset_frac: f64, entry_ttl: i64,
    partial_frac: f64, tp2_frac: f64, record_trades: i32,
    out_day_eq: *mut *mut f64, out_pnls: *mut *mut f64,
    out_entry_idx: *mut *mut i64, out_exit_idx: *mut *mut i64,
    out_epx: *mut *mut f64, out_xpx: *mut *mut f64,
    out_side: *mut *mut i32, out_reason: *mut *mut i32,
    out_nt: *mut i64, out_dd: *mut f64, out_dur: *mut i64, out_cap: *mut usize,
    err: *mut u8, err_cap: usize,
) -> i32 {
    let get_expr = |p: *const u8, len: usize| -> Result<String, String> {
        if p.is_null() || len == 0 { return Ok(String::new()); }
        std::str::from_utf8(slice::from_raw_parts(p, len)).map(|s| s.to_string()).map_err(|_| "invalid UTF-8 rule".to_string())
    };
    let exprs = match (get_expr(le_ptr, le_len), get_expr(lx_ptr, lx_len), get_expr(se_ptr, se_len), get_expr(sx_ptr, sx_len)) {
        (Ok(a), Ok(b), Ok(c), Ok(d)) => [a, b, c, d],
        (Err(e), _, _, _) | (_, Err(e), _, _) | (_, _, Err(e), _) | (_, _, _, Err(e)) => { set_err(err, err_cap, &e); return 1; }
    };
    let mut cols_names = Vec::with_capacity(n_cols);
    let mut col_arrays: Vec<&[f64]> = Vec::with_capacity(n_cols);
    let names_c = if n_cols > 0 { slice::from_raw_parts(col_names, n_cols) } else { &[] };
    let ptrs = if n_cols > 0 { slice::from_raw_parts(col_ptrs, n_cols) } else { &[] };
    for i in 0..n_cols {
        match cstr(names_c[i]) { Ok(s) => cols_names.push(s), Err(e) => { set_err(err, err_cap, &e); return 1; } }
        if ptrs[i].is_null() { set_err(err, err_cap, "null column pointer"); return 1; }
        col_arrays.push(slice::from_raw_parts(ptrs[i], n));
    }
    let mut pnames = Vec::with_capacity(n_params);
    let pnames_c = if n_params > 0 { slice::from_raw_parts(param_names, n_params) } else { &[] };
    for p in pnames_c {
        match cstr(*p) { Ok(s) => pnames.push(s), Err(e) => { set_err(err, err_cap, &e); return 1; } }
    }
    let pvals: Vec<f64> = if n_params > 0 { slice::from_raw_parts(param_vals, n_params).to_vec() } else { Vec::new() };
    let mut masks: Vec<Vec<u8>> = Vec::new();
    for expr in &exprs {
        if expr.is_empty() {
            masks.push(vec![0u8; n]);
        } else {
            match rules::eval_rule_mask(expr, &cols_names, &col_arrays, &pnames, &pvals, n) {
                Ok(m) => masks.push(m),
                Err(e) => { set_err(err, err_cap, &e); return 1; }
            }
        }
    }
    let le = &masks[0]; let lx = &masks[1]; let se = &masks[2]; let sx = &masks[3];
    let mut e_long = vec![0u8; n]; let mut e_short = vec![0u8; n];
    for i in 0..n {
        e_long[i] = (le[i] != 0 && se[i] == 0) as u8;
        e_short[i] = (se[i] != 0 && le[i] == 0) as u8;
    }
    let lb = pack_bits(&e_long); let sb = pack_bits(&e_short);
    let xlb = pack_bits(lx); let xsb = pack_bits(sx);
    let de = if nd > 0 { slice::from_raw_parts(day_end, nd) } else { &[] };
    let entries: usize = lb.iter().map(|w| w.count_ones() as usize).sum::<usize>()
        + sb.iter().map(|w| w.count_ones() as usize).sum::<usize>();
    let cap = (entries * (if partial_frac > 0.0 { 2 } else { 1 }) + 2).max(2);
    let mut day_eq = vec![0.0f64; nd];
    let mut pnls = vec![0.0f64; cap];
    let mut te = vec![0i64; cap]; let mut tx = vec![0i64; cap];
    let mut ep = vec![0.0f64; cap]; let mut xp = vec![0.0f64; cap];
    let mut side = vec![0i32; cap]; let mut reason = vec![0i32; cap];
    let r = simulate_advanced_core(
        col_arrays[0], col_arrays[1], col_arrays[2], col_arrays[3],
        &lb, &sb, &xlb, &xsb, de, contracts, sl_stop, tp_stop, fee_frac, slip_frac, init_cash,
        trail_frac, be_trigger_frac, max_bars, sizing_mode, size_value, entry_order_type,
        entry_offset_frac, entry_ttl, partial_frac, tp2_frac, record_trades != 0,
        &mut day_eq, &mut pnls, &mut te, &mut tx, &mut ep, &mut xp, &mut side, &mut reason,
    );
    *out_day_eq = leak_vec(day_eq);
    *out_pnls = leak_vec(pnls);
    *out_entry_idx = leak_vec(te); *out_exit_idx = leak_vec(tx);
    *out_epx = leak_vec(ep); *out_xpx = leak_vec(xp);
    *out_side = leak_vec(side); *out_reason = leak_vec(reason);
    *out_nt = r.n_trades as i64; *out_dd = r.max_dd_pct; *out_dur = r.max_dur; *out_cap = cap;
    0
}

#[no_mangle] pub unsafe extern "C" fn kbt_free_f64(p: *mut f64, len: usize) { let _ = Vec::from_raw_parts(p, len, len); }
#[no_mangle] pub unsafe extern "C" fn kbt_free_i64(p: *mut i64, len: usize) { let _ = Vec::from_raw_parts(p, len, len); }
#[no_mangle] pub unsafe extern "C" fn kbt_free_i32(p: *mut i32, len: usize) { let _ = Vec::from_raw_parts(p, len, len); }

/// Walk-forward rolling/anchored window index pairs.
/// Returns number of pairs written, or -1 on invalid input.
#[no_mangle]
pub unsafe extern "C" fn kbt_walk_forward_splits(
    n_days: i64, train_days: i64, test_days: i64, anchored: i32,
    out_train_start: *mut i64, out_train_len: *mut i64,
    out_test_start: *mut i64, out_test_len: *mut i64, cap: usize,
) -> i64 {
    if train_days < 1 || test_days < 1 || n_days < 1 { return -1; }
    let mut count = 0usize;
    let mut test_start = train_days;
    while test_start < n_days {
        let test_end = (test_start + test_days).min(n_days);
        if test_start >= test_end { break; }
        if count >= cap { break; }
        let (ts, tl) = if anchored != 0 {
            (0, test_start)
        } else {
            ((test_start - train_days).max(0), test_start - (test_start - train_days).max(0))
        };
        *out_train_start.add(count) = ts;
        *out_train_len.add(count) = tl;
        *out_test_start.add(count) = test_start;
        *out_test_len.add(count) = test_end - test_start;
        count += 1;
        test_start += test_days;
        if test_end >= n_days { break; }
    }
    count as i64
}
