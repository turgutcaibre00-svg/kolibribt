"""Optional Numba shim.

Default backend is Rust (`KOLIBRIBT_BACKEND=auto`), so importing kolibribt must
not pull in numba (it costs ~80 MB RSS per Python process). When the legacy
Python fallback is explicitly requested (`KOLIBRIBT_BACKEND=numba`), real numba
is imported eagerly. Otherwise the decorated functions remain plain Python
callables and work as a slow pure-Python reference if ever invoked directly.
"""
from __future__ import annotations

import os

if os.environ.get("KOLIBRIBT_BACKEND", "").strip().lower() == "numba":
    from numba import njit  # type: ignore
else:
    def njit(*args, **kwargs):  # type: ignore
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def deco(fn):
            return fn

        return deco
