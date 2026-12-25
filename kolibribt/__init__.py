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
from . import indicators
from .rules import CompiledExpression, RuleError, compile_expression
from ._adv import simulate_advanced, simulate_advanced_nb
from .strategy import Strategy, Result, SweepResult, WalkForwardResult, from_signals
from . import metrics, validation, io, report, plotting

__version__ = "0.7.0"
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
    "indicators",
    "compile_expression",
    "CompiledExpression",
    "RuleError",
    "Strategy",
    "Result",
    "SweepResult",
    "WalkForwardResult",
    "from_signals",
    "simulate_advanced",
    "simulate_advanced_nb",
    "metrics",
    "validation",
    "io",
    "report",
    "plotting",
    "__version__",
]
