"""Write a rule for one record in plain Python. Run it on every row, ask why, try what-if."""

from ._errors import CycleError, RowRuleError, RuleError, SlowRuleWarning, UnknownField
from ._explain import Why
from ._table import Check, Table, table

__version__ = "0.1.0"
__all__ = ["Check", "CycleError", "RowRuleError", "RuleError", "SlowRuleWarning", "Table",
           "UnknownField", "Why", "table"]
