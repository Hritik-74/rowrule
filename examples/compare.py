"""The same rule in rowrule and in other tools: time, and whether the answers agree.

    pip install rowrule pandas numba zen-engine rule-engine
    python examples/compare.py            # 100,000 rows

A tool that is not installed is left out. Tools that take one record at a time run on
fewer rows, and their time is scaled up.
"""

import json
import random
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd

import rowrule as rr


def discount(o):
    if o.total > 5000 and o.years > 2:
        return 0.15
    if o.total > 2000:
        return 0.05
    return 0


def payable(o):
    return round(o.total - o.total * o.discount, 2)


def whole(o):
    return round(o.total - o.total * discount(o), 2)


def best(fn, times):
    spent = []
    for _ in range(times):
        start = time.perf_counter()
        out = fn()
        spent.append(time.perf_counter() - start)
    return min(spent), out


def show(tool, fn, rows=None, times=5):
    rows = rows or n
    seconds, out = best(fn, times)
    apart = [abs(a - b) for a, b in zip(map(float, out), truth)]
    wrong = sum(d > 0 for d in apart)
    print(f"{tool:34}{seconds * n / rows * 1000:10.1f} ms   "
          + (f"{wrong} of {rows} answers differ, by at most {max(apart):.2f}" if wrong
             else f"same answer in all {rows} rows"), flush=True)


n = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
few = min(n, 5000)
r = random.Random(1)
frame = pd.DataFrame({"total": [round(r.uniform(50, 9000), 2) for _ in range(n)],
                      "years": [r.randrange(9) for _ in range(n)]})
records = frame.head(few).to_dict("records")
truth = [whole(o) for o in frame.itertuples()]
print(f"{n} rows, python {sys.version.split()[0]}, numpy {np.__version__}, "
      f"pandas {pd.__version__}")

show("rowrule, including rr.table(df)",
     lambda: rr.table(frame, [discount, payable])["payable"], times=9)
show("a plain Python loop", lambda: [whole(o) for o in frame.itertuples()], times=3)
show("df.apply(rule, axis=1)", lambda: frame.head(few).apply(whole, axis=1), few, times=3)


def by_hand():
    t, y = frame["total"].to_numpy(), frame["years"].to_numpy()
    d = np.select([(t > 5000) & (y > 2), t > 2000], [0.15, 0.05], 0.0)
    return np.round(t - t * d, 2)


show("NumPy by hand (np.select)", by_hand)

try:
    import numba
except ImportError:
    pass
else:
    @numba.njit
    def compiled(total, years):
        out = np.empty(len(total))
        for i in range(len(total)):
            if total[i] > 5000 and years[i] > 2:
                d = 0.15
            elif total[i] > 2000:
                d = 0.05
            else:
                d = 0.0
            out[i] = round(total[i] - total[i] * d, 2)
        return out

    columns = frame["total"].to_numpy(), frame["years"].to_numpy()
    first, _ = best(lambda: compiled(*columns), 1)
    show(f"Numba {numba.__version__}, once compiled", lambda: compiled(*columns))
    print(f"{'':34}{first * 1000:10.1f} ms   for the first call, which compiles")

try:
    import rule_engine
except ImportError:
    pass
else:
    high = rule_engine.Rule("total > 5000 and years > 2")
    middle = rule_engine.Rule("total > 2000")

    def matched():
        out = []
        for o in records:
            d = 0.15 if high.matches(o) else 0.05 if middle.matches(o) else 0
            out.append(round(o["total"] - o["total"] * d, 2))
        return out

    show(f"rule-engine {version('rule-engine')}", matched, few, times=3)

try:
    import zen
except ImportError:
    pass
else:
    model = zen.ZenDecisionContent(json.dumps({
        "contentType": "application/vnd.gorules.decision",
        "nodes": [
            {"id": "i", "type": "inputNode", "name": "in"},
            {"id": "e", "type": "expressionNode", "name": "price", "content": {"expressions": [
                {"id": "1", "key": "discount", "value": "total > 5000 and years > 2 ? 0.15 "
                                                        ": total > 2000 ? 0.05 : 0"},
                {"id": "2", "key": "payable", "value": "round(total - total * $.discount, 2)"},
            ]}},
            {"id": "o", "type": "outputNode", "name": "out"}],
        "edges": [{"id": "a", "sourceId": "i", "targetId": "e", "type": "edge"},
                  {"id": "b", "sourceId": "e", "targetId": "o", "type": "edge"}]}))
    decision = zen.ZenEngine().create_decision(model)
    show(f"ZEN {version('zen-engine')}, one by one",
         lambda: [decision.evaluate(o)["result"]["payable"] for o in records], few, times=3)
    engine = zen.ZenEngine({"loader": lambda key: model})
    asked = [{"key": "price", "context": o} for o in records]
    show("ZEN, evaluate_batch",
         lambda: [a["data"]["result"]["payable"] for a in engine.evaluate_batch(asked)], few,
         times=3)
