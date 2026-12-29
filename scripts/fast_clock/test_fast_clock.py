"""Hand-made bars with known answers."""
import numpy as np, pandas as pd
import fast_clock as F
D = int(np.datetime64("2024-03-05").astype("datetime64[D]").astype(int)); DAY = 1440


def bars(rows):
    b = pd.DataFrame(rows, columns=["stock", "day", "m", "h", "usd"]).sort_values(["stock", "day", "m"])
    return {"stock": b["stock"].to_numpy(np.int32), "t": (b["day"] * DAY + b["m"]).to_numpy(), "h": F.B.cents(b["h"]), "usd": b["usd"].to_numpy(float)}


def test_sparks():
    b = bars([(0, D, 235, 2.0, 5), (0, D, 240, 1.0, 100), (0, D, 600, 1.10, 50), (0, D, 605, 3.0, 9), (1, D, 960, 2.0, 1), (1, D, 955, 1.099, 1), (2, D, 955, 1.2, 7), (2, D + 1, 300, 1.1, 8)])
    S = F.sparks_of(b, {0 * 100000 + D: 1.0, 1 * 100000 + D: 1.0, 2 * 100000 + D: 1.0, 2 * 100000 + D + 1: 1.2}).set_index("code")
    assert list(S.index) == [0, 2] and S.at[0, "m5"] == 600 and abs(S.at[0, "line"] - 1.1) < 1e-9 and S.at[0, "usd"] == 155 and S.at[2, "m5"] == 955                # 3:55 and 16:00 do not count as sparks
    assert list(F.evening_up(bars([(0, D, 965, 1.1, 1), (1, D, 960, 1.5, 1), (2, D, 1195, 1.09, 1)]), {0 * 100000 + D: 1.0, 100000 + D: 1.0, 200000 + D: 1.0})) == [D]


def test_draw():
    S = pd.DataFrame({"watch": np.arange(9000) % 3 == 0, "x": np.arange(9000)}); X = F.draw(S)
    assert X["a"].sum() == 4000 and X["w"].sum() == 2000 and X.loc[X["w"], "watch"].all() and X.equals(F.draw(S)) and X["x"].iloc[0] != 0


class Fake:
    """SIP: AA reaches 1.10 at 9:31, IEX at 9:36; BB only under today's ticker B2, never on IEX; CC sparks at 5:02"""
    def __init__(self): self.asked = []
    def pages(self, what, symbols, feed, start, end, asof=None, **q):
        self.asked.append((what, symbols, feed, start, asof)); u = lambda m: F.utc(D, m); out = {}
        P = {("AA", "sip"): [(570, 1.05), (571, 1.10), (572, 9)], ("AA", "iex"): [(570, 1.2), (576, 1.12)], ("B2", "sip"): [(573, 2.3)], ("CC", "sip"): [(302, 1.5)]}
        for s in symbols.split(","):
            if (s, feed) in P:
                out[s] = [{"t": u(m), "h": h, "p": h} for m, h in P[s, feed]]
        return out


def test_clock():
    g = pd.DataFrame({"day": D, "m5": [570, 570, 300], "line": [1.1, 2.2, 1.4], "symbol_day": ["AA", "BB", "CC"], "symbol": ["AA", "B2", "CC"]}); api = Fake(); got = F.one_day(api, g)
    assert got == [(571, 576, "symbol_day"), (573, -1, "symbol"), (302, -1, "symbol_day")], got
    assert not any(f == "iex" and "CC" in s for _, s, f, _, _ in api.asked) and api.asked[0][3] == "2024-03-05T10:00:00Z"
    x = g.assign(sip=[571, 573, 302], how=["symbol_day", "symbol", "symbol_day"], iex=[576, -1, -1]); assert F.one_trade(Fake(), x.loc[0]) == 576 and F.one_trade(Fake(), x.loc[1]) == -1


def test_tables():
    S = pd.DataFrame({"sip": [571, 571, 600, 302, -1], "iex": [571, 576, 616, -1, -1], "usd": 1e5, "mcap": 1e7, "day": D}); T = F.tables(S)
    assert T["all_hours"]["n"] == 4 and T["all_hours"]["within_1"] == .25 and T["all_hours"]["within_5"] == .5 and T["all_hours"]["within_15"] == .5 and T["regular_hours"]["n"] == 3 and T["4:00-8:00"]["within_15"] == 0
    assert T["all_hours"]["minutes_earlier_median_when_seen_in_15"] == 12.5 and F.clock_of(["2024-07-05T13:30:00Z"])[0] == 570


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print(k)
