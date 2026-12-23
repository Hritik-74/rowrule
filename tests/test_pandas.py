import datetime as dt

import numpy as np
import pytest

import rowrule as rr

pd = pytest.importorskip("pandas")


def frame():
    return pd.DataFrame({
        "i": [1, 2, 3], "f": [1.5, np.nan, 3.0], "b": [True, False, True],
        "s": ["x", None, "z"], "day": pd.to_datetime(["2024-01-31", None, "2024-03-01"]),
        "cat": pd.Categorical(["lo", "hi", "lo"]), "small": np.array([1, 2, 3], dtype="int8"),
        "null_int": pd.array([1, None, 3], dtype="Int64"),
        "null_bool": pd.array([True, None, False], dtype="boolean"),
        "gap": pd.to_timedelta(["1 day", "2 days", None]),
    }, index=["p", "q", "r"])


def test_round_trip_keeps_everything():
    df = frame()
    pd.testing.assert_frame_equal(rr.table(df).to_pandas(), df)


def test_values_a_rule_sees():
    def seen(o):
        return repr((o.i, o.f, o.b, o.s, o.day, o.cat, o.small, o.null_int, o.null_bool, o.gap))

    t = rr.table(frame(), [seen])
    assert t.seen[0] == repr((1, 1.5, True, "x", dt.datetime(2024, 1, 31), "lo", 1, 1, True,
                              dt.timedelta(days=1)))
    assert t.seen[1] == repr((2, None, False, None, None, "hi", 2, None, None,
                              dt.timedelta(days=2)))


def test_results_come_back_with_index_and_good_types():
    def half(o):
        return None if o.f is None else o.i

    def due(o):
        return None if o.day is None else o.day + dt.timedelta(days=30)

    def ok(o):
        return None if o.s is None else o.b

    out = rr.table(frame(), [half, due, ok]).to_pandas()
    assert list(out.index) == ["p", "q", "r"]
    assert out["half"].dtype == "Int64" and out["half"].tolist()[0] == 1
    assert out["due"].dtype.kind == "M" and out["due"]["p"] == pd.Timestamp("2024-03-01")
    assert out["ok"].dtype == "boolean" and out["ok"].isna().tolist() == [False, True, False]


def test_a_result_can_go_straight_into_a_dataframe():
    def twice(o):
        return o.i * 2

    df = frame()
    df["twice"] = rr.table(df, [twice]).twice
    df.loc["p", "twice"] = 100
    assert df["twice"].tolist() == [100, 4, 6]


def test_later_changes_to_the_dataframe_do_not_leak_in():
    df = pd.DataFrame({"a": [1.0, 2.0]})
    t = rr.table(df)
    df.loc[0, "a"] = 99
    df["a"] *= 2
    assert t.a.tolist() == [1, 2]


def test_messages_show_the_index():
    def bad(o):
        return 1 / (o.i - 2)

    with pytest.raises(rr.RuleError, match=r"row 1 \(index 'q'\)"):
        rr.table(frame(), [bad]).bad


def test_duplicate_and_odd_column_names():
    with pytest.raises(ValueError, match="two columns named"):
        rr.table(pd.DataFrame([[1, 2]], columns=["a", "a"]))
    with pytest.raises(TypeError, match="must be text"):
        rr.table(pd.DataFrame([[1, 2]]))


def test_set_from_a_series():
    t = rr.table(pd.DataFrame({"a": [1, 2], "d": pd.to_datetime(["2024-01-01"] * 2)}))
    t["a"] = pd.Series([7.5, 8.5])
    t.set(0, "d", pd.Timestamp("2025-01-01"))
    out = t.to_pandas()
    assert out["a"].tolist() == [7.5, 8.5] and out["d"].tolist()[0] == pd.Timestamp("2025-01-01")


def test_dtypes_survive_edits_and_new_rows():
    df = frame()
    t = rr.table(df)
    t.set(0, "cat", "hi")
    t.set(1, "null_int", 9)
    t.set(0, "small", 5)
    t.append({"i": 4, "cat": "new"})
    out = t.to_pandas()
    assert out["null_int"].dtype == "Int64" and out["null_int"].tolist()[:3] == [1, 9, 3]
    assert out["cat"].tolist() == ["hi", "hi", "lo", "new"]
    assert out["day"].dtype == df["day"].dtype
    assert list(out.index) == ["p", "q", "r", 3] and out["i"].tolist() == [1, 2, 3, 4]


def test_labels_and_positions():
    t = rr.table(pd.DataFrame({"x": [5, 6]}, index=[10, 20]))
    assert t.position(20) == 1
    with pytest.raises(IndexError, match=r"use table.position\(20\)"):
        t.set(20, "x", 1)
    with pytest.raises(LookupError):
        t.position(1)
    with pytest.raises(ValueError, match="different index"):
        t["x"] = pd.Series([1, 2], index=[20, 10])
    t["x"] = pd.Series([1, 2], index=[10, 20])
    assert t.x.tolist() == [1, 2]


def test_pandas_habits_get_a_hint():
    t = rr.table(frame(), name="t")
    with pytest.raises(AttributeError, match="use table.to_pandas"):
        t.groupby("s")
    with pytest.raises(TypeError, match="to_pandas"):
        pd.DataFrame(t)


def test_all_date_forms_become_python_dates():
    def seen(o):
        return type(o.d).__name__ + type(o.e).__name__

    day = dt.datetime(2024, 5, 6)
    stamps = pd.Series([pd.Timestamp(day)] * 2)
    for values in (stamps, list(stamps), [day] * 2, stamps.to_numpy(),
                   stamps.to_numpy().astype("datetime64[D]"), stamps.tolist()):
        t = rr.table({"d": values, "e": pd.to_timedelta(["1h", "2h"])}, [seen])
        assert t._column("d").tolist() == [day, day] and t.seen[0] == "datetimetimedelta"
    t.set(0, "d", np.datetime64("2025-01-01"))
    t.set(1, "d", pd.Timestamp("2025-01-02"))
    assert t.d.tolist() == [dt.datetime(2025, 1, 1), dt.datetime(2025, 1, 2)]
    zoned = pd.Series([pd.Timestamp("2024-01-01", tz="Asia/Kolkata")])
    assert rr.table({"d": zoned}).d[0].utcoffset() == dt.timedelta(hours=5, minutes=30)


def test_a_mask_or_series_in_another_order_is_refused():
    frame = pd.DataFrame({"amount": [100.0, 200.0, 300.0], "ok": [True, True, False]},
                         index=["c", "b", "a"])
    t = rr.table(frame)
    with pytest.raises(ValueError, match="mask has a different index"):
        t.set(~frame.sort_index()["ok"], "amount", 0.0)
    with pytest.raises(ValueError, match="'amount' has a different index"):
        t.set([0, 1, 2], "amount", frame["amount"].sort_index())
    assert t.amount.tolist() == [100.0, 200.0, 300.0]
    t.set(~frame["ok"], "amount", 0.0)
    t.set(frame["ok"].to_numpy(), "amount", frame.loc[frame["ok"], "amount"] * 2)
    assert t.amount.tolist() == [200.0, 400.0, 0.0]
    t.set([2, 0], "amount", pd.Series([7.0, 8.0]))
    assert t.amount.tolist() == [8.0, 400.0, 7.0]
    t.set(pd.array([True, None, False], dtype="boolean"), "amount", 1.0)
    assert t.amount.tolist() == [1.0, 400.0, 7.0]

    plain = rr.table({"x": [1, 2, 3]})
    with pytest.raises(ValueError, match="different index"):
        plain.set([2, 1, 0], "x", pd.Series([10, 20, 30]))
    with pytest.raises(ValueError, match="'a' and 'b' have different indexes"):
        rr.table({"a": frame["amount"], "b": frame["amount"].sort_index()})


def test_number_labels_are_not_positions():
    frame = pd.DataFrame({"x": [1, 2, 3, 4]}, index=[1, 2, 4, 7])
    t = rr.table(frame)
    few = frame.index[frame.x < 3]
    with pytest.raises(ValueError, match="look like index labels"):
        t.set(few, "x", 0)
    t.set(t.position(few), "x", 0)
    assert t.x.tolist() == [0, 0, 3, 4]
    assert t.position([7, 1]).tolist() == [3, 0] and t.position(4) == 2
    with pytest.raises(LookupError, match="0 rows of .* index label 3"):
        t.position([1, 3])
    twice = rr.table(pd.DataFrame({"x": [1, 2]}, index=["a", "a"]))
    with pytest.raises(LookupError, match="2 rows of .* index label 'a'"):
        twice.position("a")
    assert rr.table({"x": [5, 6]}).position([1]).tolist() == [1]


def test_labels_of_new_rows():
    t = rr.table(pd.DataFrame({"x": [1, 2]}, index=["a", "b"]))
    t.append({"x": 3}, index="c")
    t.append([{"x": 4}, {"x": 5}], index=["d", "e"])
    assert t.to_pandas().index.tolist() == ["a", "b", "c", "d", "e"]
    with pytest.raises(ValueError, match="index label 'c' would be there twice"):
        t.append({"x": 6}, index="c")
    with pytest.raises(ValueError, match="1 index labels for 2 new rows"):
        t.append([{"x": 4}, {"x": 5}], index=["f"])
    assert len(t) == 5
    numbers = rr.table(pd.DataFrame({"x": [1, 2]}, index=[1, 2]))
    numbers.append({"x": 3})
    numbers.append(pd.DataFrame({"x": [4]}))
    assert numbers.to_pandas().index.tolist() == [1, 2, 3, 4]


def test_results_are_read_only_with_missing_values_too():
    t = rr.table({"x": [1.0, None], "n": [1, None], "s": ["a", None]})
    for name in t.fields:
        with pytest.raises(ValueError, match="read-only"):
            t[name][0] = t[name][0]


def test_messages_for_habits_from_apply():
    def gets(row):
        return row.get("x", 0)

    def contains(row):
        return "x" in row

    def weekday(row):
        return row.when.dayofweek

    def unlinked(row):
        return row.customer.rate

    t = rr.table(pd.DataFrame({"x": [1], "when": pd.to_datetime(["2026-01-01"])}),
                 [gets, contains, weekday, unlinked])
    for rule, words in ((gets, "not a pandas row: read a field with"),
                        (contains, "`in` does not work on a record"),
                        (weekday, "Python datetimes, not pandas Timestamps"),
                        (unlinked, "has to be made with link")):
        with pytest.raises(rr.RuleError, match=words):
            t[rule.__name__]


def test_np_where_gives_plain_numbers():
    def kind(o):
        return np.where(o.x > 1, 10, 20)

    def after(o):
        return o.kind + 1

    for n in (1, 100):
        t = rr.table({"x": [1, 2] * n}, [kind, after])
        assert t.kind.tolist() == [20, 10] * n and t.kind.dtype == np.int64
        assert t.after.tolist() == [21, 11] * n and t.check()


def test_messages_show_plain_labels_and_say_what_to_do():
    frame = pd.DataFrame({"a": [1, 2]}, index=[5, 9])
    with pytest.raises(ValueError, match=r"index label 9 would be there twice.*index=\["):
        rr.table(frame).append(pd.DataFrame({"a": [3]}, index=[9]))
    with pytest.raises(LookupError, match="index label 7;"):
        rr.table(frame).position(np.array([7]))
    with pytest.raises(ValueError, match="two columns named 'a'"):
        rr.table(pd.DataFrame([[1, 2]], columns=["a", "a"]))

    years = pd.DataFrame([[1, 2]], columns=[2024, 2025])
    with pytest.raises(TypeError, match=r"not 2024\. .*str\(c\)"):
        rr.table(years)
    years.columns = [str(c) for c in years.columns]  # what the message says to do
    assert rr.table(years)["2024"].tolist() == [1]

    two_headers = pd.DataFrame([[1]], columns=pd.MultiIndex.from_tuples([("pay", 2024)]))
    with pytest.raises(TypeError, match='"_".join'):
        rr.table(two_headers)
    two_headers.columns = ["_".join(map(str, c)) for c in two_headers.columns]
    assert rr.table(two_headers).fields == ["pay_2024"]
