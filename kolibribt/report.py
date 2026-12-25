"""Self-contained HTML tearsheet (no external plotting dependency)."""

from __future__ import annotations

import html
from typing import Any

import numpy as np

__all__ = ["tearsheet_html", "svg_equity"]


def _svg_polyline(values: np.ndarray, width: int = 720, height: int = 160, color: str = "#2563eb") -> str:
    vals = np.asarray(values, dtype=np.float64)
    if len(vals) == 0:
        return ""
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    if vmax == vmin:
        vmax = vmin + 1.0
    n = len(vals)
    xs = np.linspace(2, width - 2, n)
    ys = height - 2 - (vals - vmin) / (vmax - vmin) * (height - 4)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img">'
        f'<polyline fill="none" stroke="{color}" stroke-width="1.5" points="{pts}"/>'
        f"</svg>"
    )


def svg_equity(day_eq: np.ndarray) -> str:
    return _svg_polyline(day_eq)


def _svg_drawdown(day_eq: np.ndarray, width: int = 720, height: int = 120) -> str:
    eq = np.asarray(day_eq, dtype=np.float64)
    if len(eq) == 0:
        return ""
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak - 1.0) * 100.0
    return _svg_polyline(dd, width=width, height=height, color="#dc2626")


def tearsheet_html(result: Any, title: str | None = None) -> str:
    """Render a Result as a standalone HTML page (stats, equity, drawdown)."""
    st = result.stats()
    name = title or getattr(result, "name", "strategy")
    eq = np.asarray(result.day_eq, dtype=np.float64)
    rows = "".join(
        f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>"
        for k, v in st.items()
        if k != "params"
    )
    params = html.escape(str(getattr(result, "params", {})))
    monthly = result.monthly_returns() if hasattr(result, "monthly_returns") else None
    monthly_html = ""
    if monthly is not None:
        try:
            records = monthly.to_dict("records")
        except Exception:  # pragma: no cover
            records = monthly if isinstance(monthly, list) else []
        if records:
            mrows = "".join(
                f"<tr><td>{html.escape(str(r.get('month')))}</td><td>{html.escape(str(r.get('return_pct')))}</td></tr>"
                for r in records
            )
            monthly_html = f"<h2>Aylık getiriler</h2><table><tr><th>Ay</th><th>Getiri %</th></tr>{mrows}</table>"
    trades_html = ""
    try:
        tdf = result.trades(pandas=True)
        if hasattr(tdf, "head"):
            head = tdf.head(50).to_dict("records")
            colnames = list(tdf.columns)
        else:
            head = list(tdf)[:50]
            colnames = list(head[0].keys()) if head else []
        if head and colnames:
            th = "".join(f"<th>{html.escape(str(c))}</th>" for c in colnames)
            trs = "".join(
                "<tr>" + "".join(f"<td>{html.escape(str(r.get(c)))}</td>" for c in colnames) + "</tr>"
                for r in head
            )
            trades_html = f"<div class='card'><h2>İşlemler (ilk {len(head)})</h2><table><tr>{th}</tr>{trs}</table></div>"
    except Exception:  # pragma: no cover
        trades_html = ""
    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>{html.escape(str(name))} — tearsheet</title>
<style>
 body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: #0b0f17; color: #e5e7eb; margin: 24px; }}
 h1, h2 {{ font-weight: 600; }}
 table {{ border-collapse: collapse; margin-top: 12px; }}
 th, td {{ border-bottom: 1px solid #1f2937; padding: 4px 12px; text-align: right; }}
 th {{ text-align: left; color: #9ca3af; font-weight: 500; }}
 .card {{ background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 16px; margin: 16px 0; }}
</style>
</head>
<body>
<h1>{html.escape(str(name))}</h1>
<p>Parametreler: <code>{params}</code></p>
<div class="card"><h2>Equity (gün sonu)</h2>{_svg_polyline(eq)}</div>
<div class="card"><h2>Drawdown %</h2>{_svg_drawdown(eq)}</div>
<div class="card"><h2>İstatistikler</h2><table>{rows}</table></div>
<div class="card">{monthly_html}</div>
{trades_html}
</body>
</html>
"""
