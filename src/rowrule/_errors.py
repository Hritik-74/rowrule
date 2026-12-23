"""Every error and warning rowrule raises on purpose."""

from __future__ import annotations


class RowRuleError(Exception):
    """Base class of all rowrule errors."""


class UnknownField(RowRuleError, AttributeError):
    """A rule or a caller asked for a field the table does not have."""

    def __init__(self, message: str):
        # An empty name stops Python from adding its own "Did you mean" after ours.
        AttributeError.__init__(self, message, name="", obj=None)

    def __reduce__(self):
        return (UnknownField, (str(self),))


class CycleError(RowRuleError):
    """Rules depend on each other in a circle."""


class RuleError(RowRuleError):
    """A rule failed on one or more rows.

    Attributes:
        rule: name of the rule that failed.
        table: name of the table it belongs to.
        rows: positions of the failing rows (the first row is 0).
        cause: the original exception from the first failing row.
    """

    def __init__(self, message: str, *, rule: str, table: str, rows: list[int],
                 cause: BaseException | None = None):
        super().__init__(message)
        self.rule, self.table, self.rows, self.cause = rule, table, rows, cause

    def __reduce__(self):  # keeps the error usable across processes
        return (_rebuild, (str(self), self.rule, self.table, self.rows))


def _rebuild(message, rule, table, rows):
    return RuleError(message, rule=rule, table=table, rows=rows)


class SlowRuleWarning(UserWarning):
    """A rule uses Python that has to run one row at a time. The answer is still right."""
