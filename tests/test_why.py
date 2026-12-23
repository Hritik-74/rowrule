import datetime as dt
import json

import pytest

import rowrule as rr


def discount(o):
    if o.total > 5000 and o.customer.years > 2:
        return 0.15
    if o.total > 2000: return 0.05  # noqa: E701
    return 0.0


def payable(o):
    fee = 40 if o.is_cod else 0
    return o.total - o.total * o.discount + fee


def spent(c):
    return sum(x.payable for x in c.orders)


def build():
    orders = rr.table({"total": [6649.0, 3000.0, 10.0], "is_cod": [True, False, False],
                       "who": [7, 7, 7]}, [discount, payable], name="orders")
    people = rr.table({"id": [7], "years": [6]}, [spent], name="people")
    orders.link("customer", people, on="who", key="id", back="orders")
    return orders, people


def test_text():
    orders, _ = build()
    assert str(orders.why(0, "payable")) == """\
payable = 5691.65
  | if o.is_cod  -> yes
  | fee = 40 if o.is_cod else 0  -> 40
  | return o.total - o.total * o.discount + fee
    is_cod = True
    total = 6649.0
    discount = 0.15
      | if o.total > 5000 and o.customer.years > 2  -> yes  (6649.0 > 5000: yes, 6 > 2: yes)
      | return 0.15
        total = 6649.0
        customer = people row 0  (id=7)
        customer.years = 6"""


def test_branches_on_one_line_and_not_taken():
    orders, _ = build()
    assert orders.why(1, "discount").steps == [
        "if o.total > 5000 and o.customer.years > 2  -> no  (3000.0 > 5000: no)",
        "if o.total > 2000  -> yes  (3000.0 > 2000)",
        "return 0.05"]
    assert orders.why(2, "discount").steps[-1] == "return 0.0"


def test_through_many():
    _, people = build()
    why = people.why(0, "spent")
    assert [r.field for r in why.reads] == [f"orders[{i}].payable" for i in range(3)]
    assert why.reads[0].reads[-1].reads[-1].field == "customer.years"
    text = str(why)  # the first order is explained, the others are only listed
    assert text.count("return o.total - o.total * o.discount + fee") == 1
    assert "\n    orders[2].payable = 10.0" in text


def test_long_lists_are_shortened():
    orders = rr.table({"v": [1] * 500, "who": [1] * 500}, name="o")

    def spent(c):
        return sum(x.v for x in c.items)

    people = rr.table({"id": [1]}, [spent], name="p")
    orders.link("owner", people, on="who", key="id", back="items")
    text = str(people.why(0, "spent"))
    assert "... and 494 more like items.v" in text and text.count("\n") < 12


def test_attributes_and_json():
    orders, _ = build()
    why = orders.why(0, "payable")
    assert why.value == 5691.65 and why.kind == "rule"
    assert json.loads(json.dumps(why.to_dict()))["reads"][0] == {
        "field": "is_cod", "value": True, "kind": "input", "table": "orders", "row": 0,
        "label": 0}
    assert str(orders.why(1, "total")) == "total = 3000.0"
    assert str(orders.why(0, "payable")).isascii()
    assert repr(why) == str(why)


def test_why_agrees_after_an_edit():
    orders, _ = build()
    orders.set(0, "is_cod", False)
    assert orders.why(0, "payable").value == orders.payable[0] == 5651.65


BASE = 0.05
LIMITS = {"A": 660}


def test_variables_constants_and_the_part_that_decided():
    def rate(o):
        r = BASE
        if o.city == "Pune" or o.years > 3 or not o.ok:
            r += 0.01
        if o.score < LIMITS.get(o.state, 620):
            return None
        return r

    t = rr.table({"city": ["Goa"], "years": [5], "ok": [True], "score": [700], "state": ["A"]},
                 [rate])
    why = t.why(0, "rate")
    assert why.steps == [
        "r = BASE  -> 0.05",
        'if o.city == "Pune" or o.years > 3 or not o.ok  -> yes  '
        "('Goa' == 'Pune': no, 5 > 3: yes)",
        f"r += 0.01  -> {0.05 + 0.01!r}",
        "if o.score < LIMITS.get(o.state, 620)  -> no  (700 < 660)",
        "return r"]
    assert "    BASE = 0.05  (constant)" in str(why)
    assert "    LIMITS['A'] = 660  (constant)" in str(why)


def test_other_python_is_explained_too():
    def total(o):
        out = 0
        for step in range(100):
            out += step
        lowest, highest = 0, 10
        match o.x:
            case 1:
                out += lowest
        with_default = [v if v > 1 else 0 for v in (1, 2)]
        return out + len(with_default) if 0 <= o.x < highest else -1

    t = rr.table({"x": [1]}, [total])
    why = t.why(0, "total")
    assert why.value == total(type("O", (), {"x": 1})) == 4952
    assert why.steps[-1].endswith("more steps") and len(why.steps) == 61


def linked(rules, rows=((100.0, 1), (200.0, 9), (300.0, None)), **more):
    pd = pytest.importorskip("pandas")
    orders = rr.table(pd.DataFrame({"total": [r[0] for r in rows], "cid": [r[1] for r in rows]},
                                   index=[f"SO-{i}" for i in range(len(rows))]), rules,
                      name="orders")
    people = rr.table({"id": [5, 1], "rate": [0.2, 0.1]}, list(more.values()), name="people")
    orders.link("customer", people, on="cid", key="id", back="orders")
    return orders, people


def test_a_link_without_a_match():
    def is_none(o):
        if o.customer is None:
            return 0.0
        return o.total * o.customer.rate

    def truth(o):
        return o.total * o.customer.rate if o.customer else 0.0

    def variable(o):
        c = o.customer
        if c is None or c.rate > 1:
            return 0.0
        return o.total * c.rate

    def helper(o):
        return rate_of(o.customer) * o.total

    def rate_of(c):
        return c.rate if c is not None else 0.0

    rules = [is_none, truth, variable, helper]
    orders, _ = linked(rules)
    for rule in rules:
        name = rule.__name__
        assert orders[name].tolist() == [10.0, 0.0, 0.0]
        texts = [str(orders.why(i, name)) for i in range(3)]
        assert "    customer = people row 1  (id=1)\n" in texts[0], texts[0]
        assert "    customer = None  (no people row has id=9)" in texts[1]
        assert "    customer = None  (cid is missing)" in texts[2]
    why = orders.why(1, "is_none")
    assert why.steps == ["if o.customer is None  -> yes", "return 0.0"]
    assert why.reads[0].to_dict() == {"field": "customer", "value": None, "kind": "link",
                                      "table": "people", "row": None, "label": None}
    found = orders.why(0, "is_none").to_dict()
    assert (found["table"], found["row"], found["label"]) == ("orders", 0, "SO-0")
    assert found["reads"][0]["value"] == found["reads"][0]["row"] == 1


CAP = 250.0
SLABS = {"gold": 0.2, "silver": 0.1}


def test_the_amount_before_a_cap_and_the_rows_behind_a_sum():
    def pay(p):
        return min(sum(o.total for o in p.orders) + 1, CAP)

    def pay_all(p):
        return sum(o.total for o in p.orders)

    def loop(p):
        out = 0.0
        for o in p.orders:
            out = max(out, o.total, 5)
        return out

    def looked_up(p):
        return SLABS.get("gold") + SLABS.get("none", 0.0) + SLABS["silver"]

    _, people = linked([], [(100.0, 1), (200.0, 1), (300.0, 1)], a=pay, b=pay_all, c=loop,
                       d=looked_up)
    assert people.why(1, "pay").steps == [
        "return min(sum(o.total for o in p.orders) + 1, CAP)  "
        "(sum(o.total for o in p.orders) = 600.0, min(601.0, 250.0) = 250.0)"]
    assert people.why(1, "pay_all").steps == ["return sum(o.total for o in p.orders)"]
    assert "\n    orders[1].total = 200.0  (index label 'SO-1')" in str(people.why(1, "pay_all"))
    assert people.why(1, "loop").steps == [
        "out = 0.0  -> 0.0",
        "for o in p.orders  -> orders row 0, index label 'SO-0'",
        "out = max(out, o.total, 5)  -> 100.0  (max(0.0, 100.0, 5) = 100.0)",
        "for o in p.orders  -> orders row 1, index label 'SO-1'",
        "out = max(out, o.total, 5)  -> 200.0  (max(100.0, 200.0, 5) = 200.0)",
        "for o in p.orders  -> orders row 2, index label 'SO-2'",
        "out = max(out, o.total, 5)  -> 300.0  (max(200.0, 300.0, 5) = 300.0)",
        "return out"]
    assert [(r.field, r.value) for r in people.why(1, "looked_up").reads] == [
        ("SLABS['gold']", 0.2), ("SLABS.get('none')", 0.0), ("SLABS['silver']", 0.1)]


def test_words_for_dates_and_for_not_equal():
    def ok(o):
        if o.state != "paid" or o.when != o.when:
            return 0
        if o.state != "paid":
            return 1
        return o.when.year

    t = rr.table({"state": ["paid"], "when": [dt.datetime(2026, 11, 7, 1, 41)]}, [ok])
    why = t.why(0, "ok")
    assert why.steps[0].endswith(
        "-> no  ('paid' != 'paid': no, they are equal, "
        "2026-11-07 01:41:00 != 2026-11-07 01:41:00: no, they are equal)")
    assert why.steps[1].endswith("-> no  ('paid' and 'paid' are equal)")
    assert "\n    when = 2026-11-07 01:41:00" in str(why)


def test_a_condition_inside_a_condition():
    def rate(o):
        if o.total > 5000 and o.years > (1 if o.vip else 2):
            return 1
        return 0

    def caught(o):
        try:
            if o.total > 1 and max(o.total, 7) / o.zero > 1:
                return 1
        except ZeroDivisionError:
            out = min(o.years, 9)
        if o.vip or o.years > 5:
            return out
        return 0

    t = rr.table({"total": [6000], "years": [6], "vip": [False], "zero": [0]}, [rate, caught])
    assert t.why(0, "rate").steps == [
        "if o.vip  -> no",
        "if o.total > 5000 and o.years > (1 if o.vip else 2)  -> yes  "
        "(6000 > 5000: yes, 6 > 2: yes)",
        "return 1"]
    assert t.why(0, "caught").steps == [
        "out = min(o.years, 9)  -> 6  (min(6, 9) = 6)",
        "if o.vip or o.years > 5  -> yes  (o.vip: no, 6 > 5: yes)",
        "return out"]


def test_optional_fields():
    def pay(o):
        return getattr(o, "bonus", 0) + (o.extra if hasattr(o, "extra") else 1) + o.x

    t = rr.table({"x": [1]}, [pay])
    with pytest.warns(UserWarning, match="has no field 'extra'"):
        assert t.pay[0] == 2
    assert [r.field for r in t.why(0, "pay").reads] == ["x"]


def test_a_helper_inside_a_rule_keeps_its_steps_to_itself():
    def fee(o):
        def half(v):
            if v > 1:
                return v / 2
            return v
        double = lambda v: v * 2  # noqa: E731
        return half(o.x) + double(o.x)

    why = rr.table({"x": [4]}, [fee]).why(0, "fee")
    assert why.value == 10 and [s for s in why.steps if "half" in s or "v / 2" in s] == [
        "return half(o.x) + double(o.x)"]
    assert not any(s.startswith("if") for s in why.steps)


def test_a_failure_that_the_rule_caught():
    def ratio(o):
        return 1 / o.x

    def safe(o):
        try:
            return o.ratio
        except ZeroDivisionError:
            return 0.0

    t = rr.table({"x": [0, 2]}, [ratio, safe])
    assert t.safe.tolist() == [0.0, 0.5]
    assert "    ratio = failed with ZeroDivisionError: division by zero" in str(t.why(0, "safe"))
    assert t.why(1, "safe").value == 0.5


def test_index_label_is_shown():
    pd = pytest.importorskip("pandas")
    t = rr.table(pd.DataFrame({"x": [1, 2]}, index=[1, 2]))
    assert str(t.why(1, "x")) == "x = 2  (row 1, index label 2)"


def test_a_very_long_chain_of_rules(tmp_path, monkeypatch):
    lines = ["def r0(o):\n    return o.x"]
    lines += [f"def r{i}(o):\n    return o.r{i - 1} + 1" for i in range(1, 600)]
    (tmp_path / "long_chain.py").write_text("\n".join(lines))
    monkeypatch.syspath_prepend(tmp_path)
    import long_chain
    for n in (3, 200):
        t = rr.table({"x": [1] * n}, [getattr(long_chain, f"r{i}") for i in reversed(range(600))])
        assert t["r599"][0] == 600
        assert t.why(0, "r599").value == 600 and t.check()
        t.set(0, "x", 2)
        assert t["r599"].tolist()[:2] == [601, 600]
