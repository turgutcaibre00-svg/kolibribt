"""KolibriBT — a tiny, numba-powered, event-sparse backtesting engine."""

from .sim import prepare_signals, simulate, simulate_sparse_nb
from ._fast import (
    BLOCK_SIZE,
    prepare_blocks,
    prepare_signals_fast,
    run_threshold_nb,
    scan_gt,
    scan_lt,
    scan_symmetric,
    simulate_fast,
    simulate_fast_nb,
    simulate_fast_bits_nb,
    sweep_thresholds,
    to_bits,
    bits_from_indices,
    bitsets_symmetric,
)

__version__ = "0.2.2"
__all__ = [
    "prepare_signals",
    "simulate",
    "simulate_sparse_nb",
    "BLOCK_SIZE",
    "scan_gt",
    "scan_lt",
    "scan_symmetric",
    "prepare_blocks",
    "prepare_signals_fast",
    "simulate_fast_nb",
    "simulate_fast",
    "simulate_fast_bits_nb",
    "run_threshold_nb",
    "sweep_thresholds",
    "to_bits",
    "bits_from_indices",
    "bitsets_symmetric",
    "__version__",
]
