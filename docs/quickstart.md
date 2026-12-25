# Quickstart

```python
import kolibribt as kbt

strategy = (
    kbt.Strategy.create("microprice")
    .long_entry("microprice_dev > thr")
    .short_entry("microprice_dev < -thr")
    .long_exit("microprice_dev < 0.0")
    .short_exit("microprice_dev > 0.0")
    .params(thr=[0.5, 1.0, 1.5])
    .stop_loss(ticks=20, tick_size=0.25)
    .take_profit(ticks=40, tick_size=0.25)
    .fees(frac=0.00002)
    .slippage(frac=0.00001)
)

result = strategy.run(data, params={"thr": 1.0}, day_end=day_end)
print(result.stats())
result.to_html("tearsheet.html")

sweep = strategy.sweep(data, day_end=day_end, workers=4)
print(sweep.best("net_sharpe").params)

wf = strategy.walk_forward(data, day_end=day_end, train_days=20, test_days=5)
```

`data` is a dict of 1-D numpy arrays (`open`, `high`, `low`, `close` + feature
columns) or a pandas DataFrame. If `day_end` is omitted and the frame has
`ts_event` (epoch ns), CME-style trading days are inferred (requires pandas).
