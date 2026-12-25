//! Pure-Rust KolibriBT native CLI: run built-in tick/L2/options benchmarks.
//! The Python package uses the same Rust core through the C ABI in `lib.rs`.

use std::env;
use std::fs;
use std::time::Instant;
use kolibribt_core::{options, strategy, tick};
use serde_json::{json, Value};

fn xorshift(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 11) as f64 / ((1u64 << 53) as f64)
}

fn bench_ticks(n: usize) -> (f64, f64, usize) {
    let mut rng = 42u64;
    let mut mid = 20000.0f64;
    let mut bid = vec![0.0f64; n];
    let mut ask = vec![0.0f64; n];
    let mut bsz = vec![0.0f64; n];
    let mut asz = vec![0.0f64; n];
    let mut le = vec![0u8; n];
    let mut lx = vec![0u8; n];
    let mut se = vec![0u8; n];
    let mut sx = vec![0u8; n];
    for i in 0..n {
        let u = xorshift(&mut rng);
        let step = (u - 0.5) * 0.5;
        mid += step;
        let b = (mid / 0.25).floor() * 0.25 - 0.125;
        bid[i] = b;
        ask[i] = b + 0.25;
        bsz[i] = 1.0 + (u * 49.0).floor();
        asz[i] = 1.0 + ((1.0 - u) * 49.0).floor();
        let f = (i as f64 / 150.0).sin() * 1.2;
        le[i] = (f > 0.8) as u8;
        se[i] = (f < -0.8) as u8;
        lx[i] = (f < 0.0) as u8;
        sx[i] = (f > 0.0) as u8;
    }
    let nd = (n + 99_999) / 100_000;
    let day_end: Vec<i64> = (0..nd).map(|k| (((k + 1) * 100_000 - 1).min(n - 1)) as i64).collect();
    let mut mp = vec![0.0f64; n];
    let mut obi = vec![0.0f64; n];
    let mut ofi = vec![0.0f64; n];
    let mut tfi = vec![0.0f64; n];
    let tz = Instant::now();
    tick::microprice_core(&bid, &ask, &bsz, &asz, &mut mp);
    tick::imbalance_core(&bsz, &asz, &mut obi);
    tick::ofi_core(&bid, &ask, &bsz, &asz, &mut ofi);
    tick::trade_flow_imbalance_core(&bsz, &asz, 100, &mut tfi);
    let t_feat = tz.elapsed().as_secs_f64();

    let mut day_eq = vec![0.0f64; nd];
    let mut pnls = vec![0.0f64; n / 2 + 4];
    let mut ei = vec![0i64; n / 2 + 4];
    let mut xi = vec![0i64; n / 2 + 4];
    let mut side = vec![0i32; n / 2 + 4];
    let mut reason = vec![0i32; n / 2 + 4];
    let mut epx = vec![0.0f64; n / 2 + 4];
    let mut xpx = vec![0.0f64; n / 2 + 4];
    let tz = Instant::now();
    let r = unsafe {
        tick::simulate_quotes_core(
            &bid, &bsz, &ask, &asz, n, 1,
            le.as_ptr(), lx.as_ptr(), se.as_ptr(), sx.as_ptr(), &day_end,
            0.25, 1.0, 16.0, 32.0, 1, 0, 0.94, 2.0, 100_000.0,
            &mut day_eq, &mut pnls, &mut ei, &mut xi, &mut side, &mut reason, &mut epx, &mut xpx,
        )
    };
    let t_sim = tz.elapsed().as_secs_f64();
    (t_feat, t_sim, r.n_trades)
}

fn bench_l2(n: usize, levels: usize) -> (f64, f64, usize) {
    let mut rng = 7u64;
    let mut mid = 20000.0f64;
    let mut bpx = vec![0.0f64; n * levels];
    let mut apx = vec![0.0f64; n * levels];
    let mut bsz = vec![0.0f64; n * levels];
    let mut asz = vec![0.0f64; n * levels];
    let mut le = vec![0u8; n];
    let mut lx = vec![0u8; n];
    let mut se = vec![0u8; n];
    let mut sx = vec![0u8; n];
    for i in 0..n {
        let u = xorshift(&mut rng);
        mid += (u - 0.5) * 0.5;
        let base = (mid / 0.25).floor() * 0.25 - 0.25;
        for l in 0..levels {
            let off = l as f64 * 0.25;
            bpx[i * levels + l] = base - off;
            apx[i * levels + l] = base + 0.25 + off;
            bsz[i * levels + l] = 1.0 + xorshift(&mut rng) * 99.0;
            asz[i * levels + l] = 1.0 + xorshift(&mut rng) * 99.0;
        }
        let f = (i as f64 / 150.0).sin() * 1.2;
        le[i] = (f > 0.8) as u8;
        se[i] = (f < -0.8) as u8;
        lx[i] = (f < 0.0) as u8;
        sx[i] = (f > 0.0) as u8;
    }
    let nd = (n + 99_999) / 100_000;
    let day_end: Vec<i64> = (0..nd).map(|k| (((k + 1) * 100_000 - 1).min(n - 1)) as i64).collect();
    let mut di = vec![0.0f64; n];
    let tz = Instant::now();
    tick::depth_imbalance_core(&bsz, &asz, n, levels, &mut di);
    let t_feat = tz.elapsed().as_secs_f64();

    let mut day_eq = vec![0.0f64; nd];
    let mut pnls = vec![0.0f64; n / 2 + 4];
    let mut ei = vec![0i64; n / 2 + 4];
    let mut xi = vec![0i64; n / 2 + 4];
    let mut side = vec![0i32; n / 2 + 4];
    let mut reason = vec![0i32; n / 2 + 4];
    let mut epx = vec![0.0f64; n / 2 + 4];
    let mut xpx = vec![0.0f64; n / 2 + 4];
    let tz = Instant::now();
    let r = unsafe {
        tick::simulate_quotes_core(
            &bpx, &bsz, &apx, &asz, n, levels,
            le.as_ptr(), lx.as_ptr(), se.as_ptr(), sx.as_ptr(), &day_end,
            0.25, 2.0, 16.0, 32.0, 0, 0, 0.94, 2.0, 100_000.0,
            &mut day_eq, &mut pnls, &mut ei, &mut xi, &mut side, &mut reason, &mut epx, &mut xpx,
        )
    };
    let t_sim = tz.elapsed().as_secs_f64();
    (t_feat, t_sim, r.n_trades)
}

fn bench_options(n: usize) -> (f64, f64, f64, f64) {
    let mut rng = 123u64;
    let mut s = vec![0.0f64; n];
    let mut k = vec![0.0f64; n];
    let mut t = vec![0.0f64; n];
    let mut v = vec![0.0f64; n];
    let mut ic = vec![0u8; n];
    for i in 0..n {
        let u = xorshift(&mut rng);
        s[i] = 50.0 + u * 150.0;
        k[i] = s[i] * (0.85 + xorshift(&mut rng) * 0.3);
        t[i] = 1.0 / 252.0 + xorshift(&mut rng) * 2.0;
        v[i] = 0.08 + xorshift(&mut rng) * 0.72;
        ic[i] = (xorshift(&mut rng) < 0.5) as u8;
    }
    let r = vec![0.03f64; n];
    let q = vec![0.01f64; n];
    let mut px = vec![0.0f64; n];
    let tz = Instant::now();
    for i in 0..n {
        px[i] = options::bs_price_one(s[i], k[i], t[i], r[i], v[i], q[i], ic[i] != 0);
    }
    let t_price = tz.elapsed().as_secs_f64();

    let mut delta = vec![0.0f64; n];
    let mut gamma = vec![0.0f64; n];
    let mut vega = vec![0.0f64; n];
    let mut theta = vec![0.0f64; n];
    let mut rho = vec![0.0f64; n];
    let tz = Instant::now();
    for i in 0..n {
        let g = options::bs_greeks_one(s[i], k[i], t[i], r[i], v[i], q[i], ic[i] != 0);
        delta[i] = g.delta; gamma[i] = g.gamma; vega[i] = g.vega; theta[i] = g.theta; rho[i] = g.rho;
    }
    let t_greeks = tz.elapsed().as_secs_f64();

    let n_iv = n.min(100_000);
    let mut iv = vec![0.0f64; n_iv];
    let tz = Instant::now();
    for i in 0..n_iv {
        iv[i] = options::implied_vol_one(px[i], s[i], k[i], t[i], r[i], q[i], ic[i] != 0);
    }
    let t_iv = tz.elapsed().as_secs_f64();

    // small multi-leg iron condor backtest
    let n_bt = n.min(100_000);
    let legs = 4usize;
    let mut prem = vec![0.0f64; legs * n_bt];
    for i in 0..n_bt {
        let spot = 100.0 + (i as f64) * 0.0001;
        let strikes = [90.0, 97.0, 103.0, 110.0];
        let signs = [1.0, -1.0, -1.0, 1.0];
        let rights = [false, false, true, true];
        let t_exp = ((n_bt - 1 - i) as f64 / 252.0).max(0.0);
        for l in 0..legs {
            prem[l * n_bt + i] = options::bs_price_one(spot, strikes[l], t_exp.max(1.0 / 252.0), 0.03, 0.22, 0.0, rights[l]) * signs[l];
        }
    }
    let signs = [-1i32, -1, -1, -1]; // net legs price already signed; qty uses abs sign with sign=+1
    let _ = signs;
    let sgn = [1i32, 1, 1, 1];
    let qty = [1.0f64, 1.0, 1.0, 1.0];
    let mult = [100.0f64, 100.0, 100.0, 100.0];
    let exp = [(n_bt - 1) as i64; 4];
    let mut ent = vec![0u8; n_bt];
    let mut ext = vec![0u8; n_bt];
    for i in 0..n_bt {
        if i % 5000 == 100 { ent[i] = 1; }
        if i % 5000 == 2600 { ext[i] = 1; }
    }
    let day_end = vec![(n_bt / 2 - 1) as i64, (n_bt - 1) as i64];
    let mut de = vec![0.0f64; 2];
    let mut pnls = vec![0.0f64; n_bt / 2 + 4];
    let mut ei = vec![0i64; n_bt / 2 + 4];
    let mut xi = vec![0i64; n_bt / 2 + 4];
    let mut reason = vec![0i32; n_bt / 2 + 4];
    let mut ev = vec![0.0f64; n_bt / 2 + 4];
    let mut xv = vec![0.0f64; n_bt / 2 + 4];
    let mut fees = vec![0.0f64; n_bt / 2 + 4];
    let tz = Instant::now();
    let _r = options::simulate_options_core(
        &prem, &sgn, &qty, &mult, &exp, legs, n_bt, &ent, &ext, &day_end,
        100_000.0, 3.0, 0.001, 0, &mut de, &mut pnls, &mut ei, &mut xi,
        &mut reason, &mut ev, &mut xv, &mut fees,
    );
    let t_bt = tz.elapsed().as_secs_f64();
    let _ = (delta, gamma, vega, theta, rho, iv);
    (t_price, t_greeks, t_iv, t_bt)
}


fn read_csv_columns(path: &str) -> Result<(Vec<String>, Vec<Vec<f64>>, Option<Vec<i64>>), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("csv read: {e}"))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let headers: Vec<String> = lines.next().ok_or("empty csv")?.split(',').map(|s| s.trim().trim_matches('"').to_string()).collect();
    let mut cols: Vec<Vec<f64>> = vec![Vec::new(); headers.len()];
    let mut ts: Option<Vec<i64>> = None;
    for line in lines {
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() < headers.len() { continue; }
        for c in 0..headers.len() {
            let raw = parts[c].trim().trim_matches('"');
            if headers[c].eq_ignore_ascii_case("ts_event") {
                let v = raw.parse::<i64>().unwrap_or(0);
                ts.get_or_insert_with(Vec::new).push(v);
                cols[c].push(0.0);
            } else {
                cols[c].push(raw.parse::<f64>().unwrap_or(f64::NAN));
            }
        }
    }
    Ok((headers, cols, ts))
}

fn run_strategy_once(
    headers: &[String], cols: &[Vec<f64>], ts: &Option<Vec<i64>>,
    spec: &Value, params: &Value,
) -> Result<Value, String> {
    let n = cols.first().map(|c| c.len()).unwrap_or(0);
    if n == 0 { return Err("no rows".into()); }
    let mut names: Vec<String> = Vec::new();
    let mut arrays: Vec<&[f64]> = Vec::new();
    let mut close_idx = None;
    for (h, c) in headers.iter().zip(cols.iter()) {
        if h.eq_ignore_ascii_case("ts_event") { continue; }
        if h == "close" { close_idx = Some(arrays.len()); }
        names.push(h.clone());
        arrays.push(c.as_slice());
    }
    let _ = close_idx;
    let get_f = |k: &str, d: f64| spec.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
    let rule = |k: &str| spec.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
    let rules = [rule("long_entry"), rule("long_exit"), rule("short_entry"), rule("short_exit")];
    let pnames: Vec<String> = params.as_object().map(|m| m.keys().cloned().collect()).unwrap_or_default();
    let pvals: Vec<f64> = pnames.iter().map(|k| params.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0)).collect();
    let day_end: Vec<i64> = if let Some(tsx) = ts {
        let mut ends = Vec::new();
        let mut prev_day = i64::MIN;
        for (i, t) in tsx.iter().enumerate() {
            let day = *t / 86_400_000_000_000i64;
            if i > 0 && day != prev_day { ends.push((i - 1) as i64); }
            prev_day = day;
        }
        ends.push((n - 1) as i64);
        ends
    } else { vec![(n - 1) as i64] };
    let nd = day_end.len();
    let c_names: Vec<std::ffi::CString> = names.iter().map(|s| std::ffi::CString::new(s.as_str()).unwrap()).collect();
    let c_ptrs: Vec<*const std::ffi::c_char> = c_names.iter().map(|s| s.as_ptr()).collect();
    let data_ptrs: Vec<*const f64> = arrays.iter().map(|a| a.as_ptr()).collect();
    let p_names_c: Vec<std::ffi::CString> = pnames.iter().map(|s| std::ffi::CString::new(s.as_str()).unwrap()).collect();
    let p_ptrs: Vec<*const std::ffi::c_char> = p_names_c.iter().map(|s| s.as_ptr()).collect();
    let _ = &p_ptrs;
    let rule_c: Vec<std::ffi::CString> = rules.iter().map(|s| std::ffi::CString::new(s.as_str()).unwrap()).collect();
    let rptr = |i: usize| rule_c[i].as_ptr() as *const u8;
    let rlen = |i: usize| rule_c[i].as_bytes().len();
    let mut out_de: *mut f64 = std::ptr::null_mut();
    let mut out_pnls: *mut f64 = std::ptr::null_mut();
    let mut out_te: *mut i64 = std::ptr::null_mut();
    let mut out_tx: *mut i64 = std::ptr::null_mut();
    let mut out_ep: *mut f64 = std::ptr::null_mut();
    let mut out_xp: *mut f64 = std::ptr::null_mut();
    let mut out_side: *mut i32 = std::ptr::null_mut();
    let mut out_reason: *mut i32 = std::ptr::null_mut();
    let mut nt: i64 = 0; let mut dd: f64 = 0.0; let mut dur: i64 = 0; let mut cap: usize = 0;
    let mut err = [0u8; 1024];
    let size_mode = match spec.get("sizing_mode").and_then(|v| v.as_str()).unwrap_or("fixed") {
        "risk" => 1, "notional" => 2, "leverage" => 3, _ => 0,
    };
    let order_mode = match spec.get("entry_order_type").and_then(|v| v.as_str()).unwrap_or("market") {
        "limit" => 1, "stop" => 2, _ => 0,
    };
    let rc = unsafe {
        strategy::kbt_strategy_run(
            rptr(0), rlen(0), rptr(1), rlen(1), rptr(2), rlen(2), rptr(3), rlen(3),
            n, arrays.len(), c_ptrs.as_ptr(), data_ptrs.as_ptr(),
            p_names_c.len(), if p_ptrs.is_empty() { std::ptr::null() } else { p_ptrs.as_ptr() },
            if pvals.is_empty() { std::ptr::null() } else { pvals.as_ptr() },
            day_end.as_ptr(), nd,
            get_f("contracts", 1.0), get_f("sl_stop", 0.0), get_f("tp_stop", 0.0),
            get_f("fee_frac", 0.0), get_f("slip_frac", 0.0), get_f("init_cash", 100_000.0),
            get_f("trail_frac", 0.0), get_f("be_trigger_frac", 0.0),
            spec.get("max_bars").and_then(|v| v.as_i64()).unwrap_or(0),
            size_mode, get_f("size_value", get_f("contracts", 1.0)), order_mode,
            get_f("entry_offset_frac", 0.0047), spec.get("entry_ttl").and_then(|v| v.as_i64()).unwrap_or(1),
            get_f("partial_frac", 0.0), get_f("tp2_frac", 0.0), 1,
            &mut out_de, &mut out_pnls, &mut out_te, &mut out_tx, &mut out_ep, &mut out_xp,
            &mut out_side, &mut out_reason, &mut nt, &mut dd, &mut dur, &mut cap,
            err.as_mut_ptr(), err.len(),
        )
    };
    if rc != 0 {
        let msg = String::from_utf8_lossy(&err[..err.iter().position(|&b| b == 0).unwrap_or(err.len())]).to_string();
        return Err(msg);
    }
    let k = nt as usize;
    let day_eq = unsafe { Vec::from_raw_parts(out_de, nd, nd) };
    let pnls = unsafe { Vec::from_raw_parts(out_pnls, cap, cap) };
    let _te = unsafe { Vec::from_raw_parts(out_te, cap, cap) };
    let _tx = unsafe { Vec::from_raw_parts(out_tx, cap, cap) };
    let _ep = unsafe { Vec::from_raw_parts(out_ep, cap, cap) };
    let _xp = unsafe { Vec::from_raw_parts(out_xp, cap, cap) };
    let _side = unsafe { Vec::from_raw_parts(out_side, cap, cap) };
    let _reason = unsafe { Vec::from_raw_parts(out_reason, cap, cap) };
    let init = get_f("init_cash", 100_000.0);
    let pnl_sum: f64 = pnls[..k].iter().sum();
    let eq_end = day_eq[nd - 1] / init;
    Ok(json!({
        "n_trades": k,
        "day_eq_end": eq_end,
        "pnl_sum": pnl_sum,
        "max_drawdown_pct": dd,
        "max_drawdown_duration_bars": dur,
        "params": params,
        "day_eq": day_eq.iter().map(|v| v / init).collect::<Vec<_>>(),
        "pnls": &pnls[..k],
    }))
}

fn cmd_run(args: &[String]) {
    if args.len() < 2 { eprintln!("usage: kolibri_rs run <data.csv> <strategy.json> [out.json]"); return; }
    let (headers, cols, ts) = read_csv_columns(&args[0]).expect("csv");
    let spec: Value = serde_json::from_str(&fs::read_to_string(&args[1]).expect("spec")).expect("json");
    let params = spec.get("params").cloned().unwrap_or_else(|| json!({}));
    let res = run_strategy_once(&headers, &cols, &ts, &spec, &params).expect("run");
    let txt = serde_json::to_string_pretty(&res).unwrap();
    if args.len() > 2 { fs::write(&args[2], &txt).expect("write"); } else { println!("{txt}"); }
}

fn cmd_sweep(args: &[String]) {
    if args.len() < 2 { eprintln!("usage: kolibri_rs sweep <data.csv> <strategy.json> [out.json]"); return; }
    let (headers, cols, ts) = read_csv_columns(&args[0]).expect("csv");
    let spec: Value = serde_json::from_str(&fs::read_to_string(&args[1]).expect("spec")).expect("json");
    let grid = spec.get("grid").and_then(|v| v.as_object()).cloned().unwrap_or_default();
    let mut keys: Vec<String> = grid.keys().cloned().collect();
    keys.sort();
    let mut results = Vec::new();
    let combos_n: usize = keys.iter().map(|k| grid[k].as_array().map(|a| a.len()).unwrap_or(0)).product::<usize>().max(1);
    for idx in 0..combos_n {
        let mut params = serde_json::Map::new();
        let mut rem = idx;
        for k in &keys {
            let vals = grid[k].as_array().unwrap();
            let pos = rem % vals.len();
            rem /= vals.len();
            params.insert(k.clone(), vals[pos].clone());
        }
        let pv = Value::Object(params);
        let mut s2 = spec.clone();
        s2["params"] = pv.clone();
        let r = run_strategy_once(&headers, &cols, &ts, &s2, &pv).expect("run");
        results.push(json!({
            "params": pv,
            "n_trades": r["n_trades"], "day_eq_end": r["day_eq_end"],
            "pnl_sum": r["pnl_sum"], "max_drawdown_pct": r["max_drawdown_pct"],
        }));
    }
    let txt = serde_json::to_string_pretty(&results).unwrap();
    if args.len() > 2 { fs::write(&args[2], &txt).expect("write"); } else { println!("{txt}"); }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("bench") => {
            let n_tick: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1_000_000);
            let n_l2: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(200_000);
            let levels: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(10);
            let (ft, st, tt) = bench_ticks(n_tick);
            let (fl, sl, tl) = bench_l2(n_l2, levels);
            let (op, og, oi, ob) = bench_options(n_tick);
            println!("KolibriBT pure-Rust core benchmark (deterministic synthetic data)");
            println!("ticks {} events: features {:.2} ms, simulate {:.2} ms, trades {}", n_tick, ft * 1000.0, st * 1000.0, tt);
            println!("L2    {} snapshots x {}: features {:.2} ms, simulate {:.2} ms, trades {}", n_l2, levels, fl * 1000.0, sl * 1000.0, tl);
            println!("options {} points: bs_price {:.2} ms, greeks {:.2} ms, IV(100k) {:.2} ms, 4-leg backtest(100k) {:.2} ms", n_tick, op * 1000.0, og * 1000.0, oi * 1000.0, ob * 1000.0);
        }
        Some("run") => cmd_run(&args[2..]),
        Some("sweep") => cmd_sweep(&args[2..]),
        _ => {
            println!("kolibri-rs {} — pure-Rust KolibriBT native core", env!("CARGO_PKG_VERSION"));
            println!("Usage: kolibri-rs bench [n_tick] [n_l2] [levels]");
            println!("       kolibri-rs run <data.csv> <strategy.json> [out.json]");
            println!("       kolibri-rs sweep <data.csv> <strategy.json> [out.json]");
        }
    }
}
