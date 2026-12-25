"""Write a standalone HTML tearsheet (no plotting dependency)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kolibribt as kbt
from _data import make_bars

data, day_end = make_bars(20_000)
labels = [f"2026-{d // 28 + 1:02d}-{d % 28 + 1:02d}" for d in range(len(day_end))]
res = (
    kbt.Strategy.create("report_demo")
    .long_entry("microprice_dev > 1.0")
    .short_entry("microprice_dev < -1.0")
    .long_exit("microprice_dev < 0.0")
    .short_exit("microprice_dev > 0.0")
    .stop_loss(ticks=20, tick_size=0.25)
    .take_profit(ticks=40, tick_size=0.25)
    .run(data, day_end=day_end, day_labels=labels)
)
out = Path(__file__).parent / "tearsheet.html"
res.to_html(str(out))
print("wrote", out)
