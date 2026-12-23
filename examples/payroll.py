"""Payroll with pandas in and pandas out. The rates are made up for the example.

    python examples/payroll.py
"""

import pandas as pd

import rowrule as rr

SLABS = [(100_000, 0.20), (50_000, 0.10), (0, 0.0)]  # monthly pay above -> tax rate


def slab_rate(pay):
    """Rules can call ordinary helper functions."""
    for above, rate in SLABS:
        if pay > above:
            return rate
    return 0.0


def overtime(e):
    return round(e.basic / 160 * 1.5 * e.extra_hours, 2)


def gross(e):
    return e.basic + e.overtime + (e.basic * 0.4 if e.city == "Delhi" else e.basic * 0.3)


def tax(e):
    return round(e.gross * slab_rate(e.gross), 2)


def take_home(e):
    return round(e.gross - e.tax, 2)


def cost(team):
    return sum(e.gross for e in team.members)


def over_budget(team):
    return team.cost > team.budget


staff = rr.table(pd.DataFrame({
    "name": ["Asha", "Ravi", "Meena", "John"],
    "basic": [60_000, 32_000, 90_000, 45_000],
    "extra_hours": [0, 12, 0, 5],
    "city": ["Delhi", "Pune", "Delhi", "Pune"],
    "team_id": ["dev", "ops", "dev", "ops"],
}), [overtime, gross, tax, take_home], name="staff")

teams = rr.table(pd.DataFrame({"id": ["dev", "ops"], "budget": [200_000, 120_000]}),
                 [cost, over_budget], name="teams")
staff.link("team", teams, on="team_id", key="id", back="members")

print(staff.to_pandas()[["name", "gross", "tax", "take_home"]], "\n")
print(teams.to_pandas(), "\n")
print("If Meena gets a raise, only her pay and her team are recalculated:")
staff.set(staff.find(name="Meena"), "basic", 110_000)
print(teams.to_pandas())
