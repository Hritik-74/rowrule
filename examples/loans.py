"""Loan decisions with missing data.

    python examples/loans.py
"""

import rowrule as rr

RATES = {"A": 0.085, "B": 0.11, "C": 0.16}
SAFE_SHARE = 0.4  # of monthly income


def rate(loan):
    return RATES[loan.grade]


def monthly_payment(loan):
    r = loan.rate / 12
    return round(loan.amount * r / (1 - (1 + r) ** -loan.months), 2)


def decision(loan):
    # A missing value is None. Comparing it would be an error, so say what you want.
    if loan.income is None:
        return "ask for income proof"
    if loan.monthly_payment <= loan.income * SAFE_SHARE:
        return "approve"
    return "too expensive"


loans = rr.table([
    {"id": "L1", "grade": "A", "amount": 500_000, "months": 60, "income": 40_000},
    {"id": "L2", "grade": "C", "amount": 900_000, "months": 48, "income": 45_000},
    {"id": "L3", "grade": "B", "amount": 200_000, "months": 24, "income": None},
], [rate, monthly_payment, decision], name="loans")

for i in range(len(loans)):
    print(loans["id"][i], loans["monthly_payment"][i], loans["decision"][i])

print("\nWhy was L2 refused?")
print(loans.why(loans.find(id="L2"), "decision"))

print("\nWould a longer loan help L2?")
trial = loans.fork()
trial.set(trial.find(id="L2"), "months", 84)
print(trial["monthly_payment"][1], trial["decision"][1])
