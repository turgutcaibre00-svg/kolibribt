"""KolibriBT — a tiny, numba-powered, event-sparse backtesting engine."""

from .sim import prepare_signals, simulate, simulate_sparse_nb

__version__ = "0.1.0"
__all__ = ["prepare_signals", "simulate", "simulate_sparse_nb", "__version__"]
