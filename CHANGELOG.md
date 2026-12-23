# Changelog

## 0.2.2 (not released)

- `remove` and `set` with a two-dimensional NumPy array of dtype `object`, or a DataFrame of such
  columns, read it as one long list of rows and removed or changed all of them. Now this is a
  `TypeError`, as for any other two-dimensional array. (New in 0.2.1.)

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
