"""Compare with the usual ways to run a per-row rule in pandas. Needs pandas.

    python examples/benchmark.py            # 100,000 rows
"""

import sys
import time

import numpy as np
import pandas as pd

import rowrule as rr


def payable(o):
    if o.total > 5000 and o.years > 2:
        d = 0.15
    elif o.total > 2000:
        d = 0.05
    else:
        d = 0.0
    fee = 0.0 if o.total > 1000 else 60.0
    if o.is_cod:
        fee += 40.0
    return o.total - o.total * d + fee


def by_hand(df):
    t, y = df["total"].to_numpy(), df["years"].to_numpy()
    d = np.select([(t > 5000) & (y > 2), t > 2000], [0.15, 0.05], 0.0)
    fee = np.where(t > 1000, 0.0, 60.0) + np.where(df["is_cod"].to_numpy(), 40.0, 0.0)
    return t - t * d + fee


def clock(label, fn, repeat):
    best = None
    for _ in range(repeat):
        start = time.perf_counter()
        out = fn()
        spent = time.perf_counter() - start
        best = spent if best is None else min(best, spent)
    print(f"{label:36}{best * 1000:10.1f} ms")
    return out


n = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
rng = np.random.default_rng(1)
frame = pd.DataFrame({"total": rng.uniform(100, 12000, n).round(2),
                      "is_cod": rng.random(n) < 0.4, "years": rng.integers(0, 8, n)})
print(f"{n} rows, python {sys.version.split()[0]}, numpy {np.__version__}, "
      f"pandas {pd.__version__}")
results = [
    clock("df.apply(rule, axis=1)", lambda: frame.apply(payable, axis=1), 1),
    clock("[rule(o) for o in df.itertuples()]",
          lambda: [payable(o) for o in frame.itertuples()], 3),
    clock("rowrule, including rr.table(df)", lambda: rr.table(frame, [payable])["payable"], 5),
    clock("np.select and np.where by hand", lambda: by_hand(frame), 5),
]
print("all answers identical:",
      all((np.asarray(r) == np.asarray(results[0])).all() for r in results))

table = rr.table(frame, [payable])
table["payable"]


def one_edit():
    table.set(5, "total", 900.0)
    return table["payable"]


clock("change one row, read the result", one_edit, 20)
clock("fork()", table.fork, 20)
clock("why()", lambda: str(table.why(5, "payable")), 20)
