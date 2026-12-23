# rowrule

[![tests](https://github.com/Hritik-74/rowrule/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Hritik-74/rowrule/actions/workflows/tests.yml)

**"Why is this amount 5651.65?"** Ask the table:

```python
print(orders.why(0, "payable"))
```

```text
payable = 5651.65
  | return round(o.total - o.total * o.discount, 2)
    total = 6649.0
    discount = 0.15
      | if o.total > 5000 and o.years > 2  -> yes  (6649.0 > 5000: yes, 6 > 2: yes)
      | return 0.15
        total = 6649.0
        years = 6
```

You write a rule for **one** record in plain Python. rowrule runs it on every row, tells you
**why** a value came out the way it did, and lets you try **what-if** changes without touching the
original. This is all the code behind the answer above:

```python
import rowrule as rr


def discount(o):
    if o.total > 5000 and o.years > 2:
        return 0.15
    if o.total > 2000:
        return 0.05
    return 0


def payable(o):
    return round(o.total - o.total * o.discount, 2)


orders = rr.table({"total": [6649.0, 850.0, 2400.0], "years": [6, 1, 4]}, [discount, payable])

orders["payable"]             # array([5651.65,  850.  , 2280.  ])
```

Rules are ordinary functions. There is no decorator, no base class and no special syntax, so you
can test them alone, and if you stop using rowrule your rules still work:

```python
from types import SimpleNamespace

assert discount(SimpleNamespace(total=9000, years=5)) == 0.15
```

## Install

```
pip install rowrule
```

It needs Python 3.10 or newer and NumPy. pandas is optional.

## What it is for

Business rules on tables: prices, discounts, payroll, loan decisions, commissions, eligibility.
That code usually ends up in one of three places:

- `df.apply(rule, axis=1)`: easy to read, very slow.
- `np.select` and `np.where`: fast, hard to read and to change.
- a class with a loop: easy to read, but "why?" and "what if?" are yours to build.

rowrule keeps the readable version and adds the rest.

It fits data that stays about the same while you ask questions about it: a month of orders, a
payroll run, a list of applicants. It is not a database, and not for a stream of new rows.

## Why?

`why(row, field)` shows every value that was read, every condition with its numbers, local
variables, global constants, which row a link led to, and what `min`, `max` and `sum` gave, so you
can see the amount before a cap. `orders[17].total` means row 17 of the table behind `orders`.

`.steps`, `.reads` and `.to_dict()` give the same as data, with the table, row and index label,
for an audit log.

## How it compares

The rule at the top on 100,000 rows, in each tool the fastest way we know, on a small laptop:

| | time | same answers as the plain Python rule | tells you why |
|---|---|---|---|
| Numba 0.68, once compiled (the first call takes 1.1 s) | 0.2 ms | 1.4% of the rows differ by 0.01 | no |
| NumPy by hand, `np.select` | 2.2 ms | 1.4% of the rows differ by 0.01 | no |
| **rowrule**, including building the table | 10 ms | all | yes, with the source line |
| `[rule(o) for o in df.itertuples()]` | 180 ms | all | no |
| rule-engine 5.2 | 1,600 ms | all | no |
| ZEN 2.1, `evaluate_batch` | 4,100 ms | 1.7% of the rows differ by 0.01 | a trace with the result of each step |
| `df.apply(rule, axis=1)` | 5,200 ms | 1.4% of the rows differ by 0.01 | no |

Run it yourself: `python examples/compare.py`.

- **Take NumPy or Numba if speed is all you need.** They are much faster than rowrule. What you
  give up is the "why", and code that still looks like the rule.
- **Take [ZEN](https://github.com/gorules/zen) if people who do not write Python must edit the
  rules**, or if several languages must share them. Its rules are JSON, made in a visual editor.
- **Take [rule-engine](https://github.com/zeroSteiner/rule-engine) if users type the conditions
  themselves.** It runs text such as `total > 5000`, not Python code.
- **Take rowrule if the rules are Python**, and you want to explain single results, try changes,
  or link tables, without writing that part yourself.

**About the answers that differ.** They are all rows where the exact amount ends in half a cent,
such as 4250.765. A float cannot hold that number, so Python, NumPy, Numba and pandas sometimes
round it up and sometimes down. ZEN counts in decimals and always rounds half a cent up, as on
paper. If your rules need that too, count in whole cents or use `decimal.Decimal`. rowrule runs
both, `Decimal` at about the speed of a plain loop:

```python
from decimal import ROUND_HALF_UP, Decimal


def net(o):
    return (o.price * Decimal("0.85")).quantize(Decimal("0.01"), ROUND_HALF_UP)


exact = rr.table({"price": [Decimal("5000.90")]}, [net])
exact["net"][0]               # Decimal('4250.77'); round(5000.9 * 0.85, 2) is 4250.76
```

## Tables

`rr.table(data, rules, name="orders")` takes a pandas DataFrame, a dict of columns or a list of
dicts. The data is copied. The name is optional; it is used in messages and in `tables`.

```python
orders["total"]               # a read-only NumPy array; orders.total works too
orders.find(total=850.0)      # the position of the one row that matches
orders.to_pandas()            # inputs and results, with the original index
```

Rules can use other rules. They run in the right order by themselves.

Use `orders["name"]` for a column that has the same name as something on the table itself, such
as `name`, `set` or `check`.

## Changing data

```python
orders.set(1, "total", 7000)              # one row
orders.set([0, 2], "years", [1, 9])       # several rows, or a slice, or a True/False mask
orders["total"] = orders["total"] * 1.1   # the whole column (not *=, the array is read-only)
orders.append({"total": 120, "years": 0})
orders.remove(3)                          # one row, or several, chosen as for set()
```

Results are always up to date. After `set`, only the rows that need it are calculated again.
After `append`, `remove`, or a change to a column that links two tables, everything is, so add or
remove many rows in one call. Columns that you leave out of `append` become missing values.

New columns and rules can come later:

```python
def vat(o):
    return round(o.payable * o.vat_rate, 2)


orders.add(vat, vat_rate=0.18)            # a list, an array or a Series, or one value for all
orders["vat"]
```

If the name of a column is not a Python name, pass a dict: `orders.add({"unit price": 10})`. Adding
a rule under the name of an old rule replaces it. Only `add` makes something new, so a typo such as
`orders["totl"] = 0` is an error.

**Rows are positions** (0, 1, 2 ...), like `iloc` in pandas, not index labels. After `remove`, the
rows below move up. If you filtered a DataFrame and its index is now 1, 2, 5, then `set(2, ...)`
changes the row with label 5. To use labels:

```python
import pandas as pd

frame = pd.DataFrame({"total": [10, 20, 30]}, index=["SO-1", "SO-2", "SO-3"])
sheet = rr.table(frame)
sheet.set(sheet.position("SO-2"), "total", 25)
sheet.set(sheet.position(["SO-1", "SO-3"]), "total", 0)
sheet.append({"total": 40}, index="SO-4")
```

A pandas mask or Series whose index is in another order than the table is refused, not guessed.

## What if?

`fork()` makes a copy that you can change freely. Data that did not change is shared, so it costs
almost nothing.

```python
trial = orders.fork()
trial["total"] = trial["total"] * 1.1
trial["payable"].sum() - orders["payable"].sum()
```

To try another rule, give it to `fork` under the name of the old one. (For a rule that is new,
`fork()` first, then `add`.) Rules are plain functions, so a new one can call the old one:

```python
def more(o):
    return discount(o) + 0.02


orders.fork(discount=more)["payable"]
```

For a number that you want to vary, make the rule with a function. (Changing a global is not a
what-if: the original table uses the same global, so it changes too.)

```python
def discount_of(rate):
    def discount(o):
        return rate if o.total > 2000 else 0
    return discount


for rate in (0.05, 0.10):
    orders.fork(discount=discount_of(rate))["payable"].sum()
```

## Linked tables

```python
def order_payable(o):
    return o.total * 0.9 if o.customer.years > 2 else o.total


def spent(c):
    return sum(o.order_payable for o in c.orders)


sales = rr.table({"total": [100, 250, 80], "customer_id": [1, 2, 1]}, [order_payable],
                 name="sales")
customers = rr.table({"id": [1, 2], "years": [5, 1]}, [spent], name="customers")
sales.link("customer", customers, on="customer_id", key="id", back="orders")

customers["spent"]            # array([162., 250.])
sales.fork().tables["customers"]          # a fork copies linked tables too
```

`o.customer` is one record, or `None` if nothing matches. `c.orders` is all the orders of that
customer, for `sum`, `min`, `max`, `len`, `any` and `all`. For a key made of two columns, pass
lists: `on=["sku", "warehouse"]`. `unlink(name)` removes a link.

**Totals per category** work the same way, with one row per category:

```python
def city_total(c):
    return sum(p.pay for p in c.people)


people = rr.table({"city": ["Pune", "Goa", "Pune"], "pay": [10, 20, 30]}, name="people")
cities = rr.table({"city": ["Goa", "Pune"]}, [city_total], name="cities")
people.link("city_row", cities, on="city", back="people")

cities["city_total"]          # array([20, 40])
```

## Missing values and errors

`None`, `NaN`, `NaT` and `pd.NA` all reach your rule as `None`. Comparing `None` with a number is
an error in Python, and it is an error here. rowrule never guesses:

```python
def decision(loan):
    if loan.income is None:
        return "ask"
    return "yes" if loan.income > 30_000 else "no"
```

If a rule fails on some rows, reading it raises `RuleError` with the first row, the line and the
values. To work with the good rows anyway:

```python
def share(o):
    return 100 / o.part


parts = rr.table({"part": [4, 0, 5]}, [share])
parts.errors("share")                     # {1: ZeroDivisionError('division by zero')}
parts.to_pandas(errors="missing")         # row 1 has no share; errors() says why
```

## Is it right?

rowrule reads your function and, where it can, runs it on whole columns at once. Where it cannot,
or is not sure, it calls your function row by row, so unusual Python is slower, not wrong.

You do not have to take that on trust:

```python
orders.check()                # OK: 9 values identical to plain Python
print(orders.speed())         # which rules run on whole columns, and why others do not
```

`check()` calls your original functions on a random sample of rows and compares exactly, with no
tolerance. The test suite does the same with random rules, tables, edits and forks.

## Speed

"How it compares" has the time for a whole table. After that, in a table of 100,000 rows
(`python examples/benchmark.py`):

| | time |
|---|---|
| change one row and read the result | 0.2 ms |
| `fork()` | under 0.1 ms |
| `why()` | 3 ms |

Below roughly a thousand rows, speed is not a reason to use rowrule.

**Fast:** arithmetic, comparisons, `and` / `or` / `not`, `if` / `elif` / `else`, early `return`,
local variables, `round`, `min`, `max`, `abs`, `int`, `float`, `len`, and sums over linked tables.

**About as fast as a plain loop, or up to twice as slow:** steps with text, dates, dict lookups
and your own helper functions. The rest of the rule stays fast. `speed()` says "one by one" for these.
NumPy functions such as `np.round` on one number are slow; use Python's own `round`.

**Row by row:** rules with loops, `try`, `match`, `lambda`, `with`, `:=` or comprehensions over
anything other than a linked table, and rules wrapped in a decorator.

Define rules in a file or a notebook. At the `python` prompt, versions before 3.13 do not keep
the source code, so rules run row by row and `why()` cannot show the steps.

## Coming from `df.apply(rule, axis=1)`

Most rules work unchanged: `row["total"]`, `row["unit price"]`, `row.total` and `pd.isna(row["x"])`
are all fine. What to change:

| in `df.apply` | in rowrule |
|---|---|
| `row.get("x", 0)`, `"x" in row` | `row["x"]`; every row has the same fields |
| `x != x`, `np.isnan(x)` | `x is None`, or `pd.isna(x)` |
| `row.when.dayofweek` | `row.when.weekday()`; dates are Python datetimes |
| `np.where(test, a, b)` | `a if test else b` |
| `row.name` | put the index in a column: `df.reset_index()` |

## Good to know

- **`round` is Python's own.** It rounds the exact value of the float. `np.round` and
  `Series.round` can differ by a cent, because they multiply first.
- **A column has one type.** If a rule returns `0` on some rows and `0.5` on others, the column
  holds floats, so other rules see `0.0`. In the same way `True` next to `7` becomes `1`, and
  there is no `-0.0`. From Python 3.12 this can change the last digit of a `sum`, because Python
  itself adds `4` and `4.0` to a float in different ways.
- **Dates** reach a rule as Python `datetime` objects, not pandas `Timestamp`s.
- **Rules must be pure**: same input, same answer, no printing or saving. They may be called in
  any order, more than once, or for part of the rows.
- **Globals**: if a rule or its helpers use a global, `settings.RATE`, `Config.RATE`, or a dict,
  list or array of up to 2,000 values, and you change it, the results are calculated again. Other
  changes, such as in a file, a database or a larger dict, are not noticed: call
  `table.recalculate()`.
- **Records** are for reading. Compare them with `==`, not `is`, and do not return them, keep
  them, or pass them to a cached function.
- **Lists or dicts in cells** are copied on the way in and on the way out, so change them with
  `set`. Each call of a rule gets its own copy too: a rule may sort a list from a cell, and no
  other row or rule sees that. Objects of your own classes are not copied: do not change them in
  place.
- **To append one row with a list in it**, pass a dict: `append({"id": 7, "tags": ["new"]})`. If
  every value is a list, the dict is read as columns, so put it in a list: `append([{...}])`.
- **Threads** can share a table. One works at a time, and each call is done completely before the
  next starts. A row number can mean another row after another thread's `remove`.
- **A rule that follows itself up a chain**, such as an employee's level that depends on the
  manager's level, must call itself as a function: `1 + level(o.boss)`. Reading `o.boss.level`
  raises `CycleError`.
- Everything is in memory, in one process.

## Examples

- [`examples/pricing.py`](https://github.com/Hritik-74/rowrule/blob/main/examples/pricing.py): discounts, linked customers, what-if
- [`examples/loans.py`](https://github.com/Hritik-74/rowrule/blob/main/examples/loans.py): decisions with missing data
- [`examples/payroll.py`](https://github.com/Hritik-74/rowrule/blob/main/examples/payroll.py): pandas in, pandas out, helper functions
- [`examples/benchmark.py`](https://github.com/Hritik-74/rowrule/blob/main/examples/benchmark.py) and
  [`examples/compare.py`](https://github.com/Hritik-74/rowrule/blob/main/examples/compare.py): the numbers above, on your machine

## Development

```
pip install -e ".[test]"
pytest
python tests/fuzz.py --programs 20000 --seed 1          # random rules against plain Python
python tests/fuzz_tables.py --worlds 500 --seed 1       # random linked tables, edits, forks
python tests/fuzz_lists.py --programs 5000 --seed 1     # random rules that change lists in cells
```

MIT license.
