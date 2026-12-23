# Changelog

## 0.2.0 (not released)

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
