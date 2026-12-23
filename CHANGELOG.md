# Changelog

## 0.2.2 (not released)

- `remove` and `set` with a two-dimensional NumPy array of dtype `object`, or a DataFrame of such
  columns, read it as one long list of rows and removed or changed all of them. Now this is a
  `TypeError`, as for any other two-dimensional array. (New in 0.2.1.)
- A rule that changed a list or dict from a cell, for example with `o.scores.sort()`, changed the
  table itself, and the table that a fork was made from. Other rules then saw the changed list, and
  `pop` could happen twice. Now each call of a rule gets its own copy. (Since 0.1.0.)
- When one thread replaced a whole column while another removed or appended rows, columns could end
  up with different lengths and rules gave wrong results. `to_pandas` could give rows the wrong
  labels, and reading during `link` or `unlink` could raise a `KeyError`. Now the whole call runs
  before another thread gets its turn. (Since 0.1.0.)
- When another thread changed a global while a rule was being calculated, some rows had the old
  value and some the new one, and later changes were not noticed until `recalculate()`. Now the
  rule is calculated again. (Since 0.1.0.)
- `RecursionError` for a sum of about 500 terms, about 1,000 `elif`s (`why`: 160), values nested
  about 500 levels deep, and printing `why` for a chain of about 1,500 rules. All of these work
  now. Printing stops 300 rules down and says so.
- One big dict or list in many cells was copied for every cell: 5 seconds for 5,000 rows. It is
  copied once again. (New in 0.2.1.)
- `append({"id": 7, "tags": ["new"]})` adds one row with a list in it. Before, this was an error
  about columns of different lengths.

A security review, with tables whose cells come from strangers in mind, found these. All are in
0.1.0 too:

- A `MemoryError` or `RecursionError` caused by one row, for example by `json.loads` on a text
  with 100,000 brackets, stopped the rule for all rows. Now only that row fails. A rule can return
  a list that is nested very deeply, and `check` can compare it.
- A rule such as `sum(x.total for x in o.customer.orders)` needed memory for all pairs at once: 2.6
  GB for 6,000 orders of one customer. Now it works in parts.
- A rule that follows itself up a chain, such as `o.pay + total(o.boss)`, copied the whole column
  for every step of the chain. Now it is copied once.
- `why` and error messages work for numbers of more than 4,300 digits. Line breaks and control
  characters in column names and exception texts are shown as `\n` and `\x1b`, so a cell cannot
  add a false line to a log.
- `append` checks the names before it builds columns from a list of dicts.

## 0.2.1 (2026-12-23)

Three bugs that gave a wrong result without an error. Thanks to the reviewer who found them:

- `remove`, `set` and `why` with a row number from 2**63 to 2**64 - 1 used a row at the end of the
  table. Now this is an `IndexError`, as for any other row that does not exist. (`set` and `why`
  had this in 0.1.0 too.)
- A list, dict or array inside a cell could be changed from outside, through the DataFrame it came
  from, `table["column"]`, `to_pandas()` or `why().value`. Results calculated from it then stayed
  old. The table now keeps its own copy and hands out copies. (Also in 0.1.0.)
- In a NumPy masked array of `uint64` with a number of 2**63 or more, masked values were read as
  real numbers. They are missing values again. (Also in 0.1.0.)

Two more that turned up while testing these. Both are in 0.1.0 too:

- Ctrl-C at an unlucky moment could leave a table half changed, with old results, or in a state
  where the next read never ended. Now `append`, `remove`, `add`, `link` and `unlink` happen
  completely or not at all, and after Ctrl-C the table gives the right results.
- When rules went round in a circle after an edit, the `CycleError` took four times as long for
  each rule above the circle: 30 seconds with 16 rules. Now it comes at once. With about 100
  rules it was a `RecursionError` instead.

## 0.2.0 (2026-12-23)

- `table.remove(rows)` takes rows out.
- `table.add(rule, column=values)` adds rules and columns after the table was made, or puts another
  rule in the place of an old one.
- Faster: a rule that only calculates and compares takes about half the time on 100,000 rows. Rows
  are calculated in blocks that fit the processor's cache, and `round` handles all rows at once.
  Results are the same.
- Messages for a wrong name, and for the pandas habits `drop`, `assign` and `insert`, say which
  method to use.
- A column or rule named `add` or `remove` is now read as `table["add"]`, not `table.add`. Inside
  rules nothing changes.
- The README starts with `why()` and compares rowrule with other tools, measured with
  `examples/compare.py`.

## 0.1.0 (2026-12-23)

First version.

- Tables from pandas, dicts or lists; rules as plain functions; links between tables.
- `link`, `unlink`, `set`, `append`, `fork`, `why`, `check`, `speed`, `errors`, `find`, `position`, `to_pandas`.
