//! Pure-Rust KolibriBT native CLI: run built-in tick/L2/options benchmarks.
//! The Python package uses the same Rust core through the C ABI in `lib.rs`.

use std::env;
use std::time::Instant;
use kolibribt_core::{options, tick};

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
        _ => {
            println!("kolibri-rs {} — pure-Rust KolibriBT native core", env!("CARGO_PKG_VERSION"));
            println!("Usage: kolibri-rs bench [n_tick] [n_l2] [levels]");
        }
    }
}
