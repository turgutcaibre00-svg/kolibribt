# Strategy orchestration → Rust (migration plan approved decisions)

Scope: move Strategy / sweep / walk-forward orchestration to Rust while keeping
report / plot / HTML visuals in Python.

## Locked decisions

1. **FFI:** existing C ABI + JSON metadata + caller-allocated numpy buffers
   (no PyO3/maturin switch in this migration).
2. **Backend:** Rust is the only backend; the legacy Python/JIT fallback was
   removed in 0.13.0.
3. **Random sweep:** preserve numpy PCG64 sequence by sampling configs in the
   thin Python wrapper until Rust PCG64-compatible RNG is implemented.
4. **Version:** 0.13.0 (Rust-only); `1.0.0` after stabilization.
5. **Visuals:** `report.py`, `plotting.py`, HTML, PNG stay Python.

## Performance / footprint targets (small server)

- No regression on single-config 4M bar run; target −10–30% wall time.
- 100-config generic sweep: 2–4× wall-clock with `rayon` on 2–4 threads.
- Walk-forward multi-window: deterministic parallel windows; no extra full
  equity copies; bounded memory (stream per config/window, summary only).
- Keep release binary lean: existing arrow-rs Parquet/Feather already adds
  ~4 MB; strategy core adds no heavy crates beyond `serde_json` + `rayon`.

## Phases and acceptance gates

- **Phase 0 (done):** golden baseline `tests/test_strategy_rust_parity.py`
  (run snapshot: 342 trades, day_eq 1.00005931022598, pnl 5.931023222864138;
  sweep 0.4→342 trades / 0.8→281 trades).
- **Phase 1:** `rust/src/strategy_types.rs` + `strategy_run.rs` C ABI for
  single-symbol `from_signals` / basic `run`; parity on golden + existing 45 tests.
- **Phase 2:** advanced kernel options + multi-symbol portfolio.
- **Phase 3:** `sweep.rs` with rayon deterministic ordering; template fast path
  retained; `SweepResult` metadata parity.
- **Phase 4:** `walk_forward.rs` rolling/anchored windows + summary parity.
- **Phase 5 (done):** default switch to Rust orchestration; docs/changelog/wheel;
  remove duplicate loops.
- **Phase 6 (done):** legacy Python/JIT fallback removed; pure-Rust CLI strategy
  support (`kolibri_rs run/sweep`).

## Parity gates per phase

- golden run/sweep snapshots above exact (float tolerance 1e-12 where applicable)
- test suite passes with the Rust backend only
- `workers=1/2/4` identical ordered results
- error types/messages preserved; ABI ffi tests for null/size mismatch/no panic
- cargo test + pytest green (Rust-only core).
