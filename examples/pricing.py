"""An online shop: discounts, shipping, and what happens if prices go up.

    python examples/pricing.py
"""

import rowrule as rr


# One order at a time, in ordinary Python.
def discount(o):
    if o.total > 5000 and o.customer.years > 2:
        return 0.15
    if o.total > 2000:
        return 0.05
    return 0


def shipping(o):
    fee = 0 if o.total > 1000 else 60
    if o.is_cod:
        fee += 40
    return fee


def payable(o):
    return round(o.total - o.total * o.discount + o.shipping, 2)


# Rules on customers can look at all of a customer's orders.
def spent(c):
    return sum(o.payable for o in c.orders)


orders = rr.table({
    "order_id": [1001, 1002, 1003, 1004],
    "total": [6649.0, 850.0, 2400.0, 9000.0],
    "is_cod": [True, False, True, False],
    "customer_id": [1, 2, 2, 1],
}, [discount, shipping, payable], name="orders")

customers = rr.table({"id": [1, 2], "years": [6, 1]}, [spent], name="customers")
orders.link("customer", customers, on="customer_id", key="id", back="orders")

print("payable:", orders["payable"].tolist())
print("spent:  ", customers["spent"].tolist())

print("\nWhy does order 1001 cost that?")
print(orders.why(orders.find(order_id=1001), "payable"))

print("\nWhat if every price goes up 10%?")
trial = orders.fork()
trial["total"] = trial["total"] * 1.1
print("now:  ", orders["payable"].sum())
print("trial:", trial["payable"].sum())


def flat_discount(o):
    return 0.10


print("\nWhat if everyone simply gets 10%?")
print("trial:", orders.fork(discount=flat_discount)["payable"].sum())

print("\nIs it right?", orders.check())
