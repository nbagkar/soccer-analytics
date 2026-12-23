"""Is there any betting edge in this project's data? Rules fixed before the first run.

RULES (committed 2026-12-22 before any result was seen)
-------------------------------------------------------
Flat 1-unit stakes, at most one bet per match and market (the pick with the largest expected
value). Bet when price x fair probability - 1 >= threshold. The threshold is the one of
{0, 2, 4, 6, 8}% with the best tune ROI among those giving 300+ tune bets; the test seasons
are scored once with it. Tune: seasons starting 2019-2021 (extra leagues: up to 2021).
Test: seasons starting 2022 onwards.

Nine strategies:
  A  best price, 1X2, fair = Pinnacle pre-match           18 main leagues
  B  best price, 1X2, fair = market average pre-match     18 main leagues
  C  best price, over/under 2.5, fair = Pinnacle          18 main leagues
  D  our model at the best price, 1X2                     5 top divisions
  E  our model at the best price, 1X2                     13 smaller divisions
  F  our model at Bet365's price, 1X2                     13 smaller divisions
  G  best closing price, 1X2, fair = Pinnacle closing     14 extra leagues
  H  our model at the best closing price, 1X2             14 extra leagues
  I  our model at the best price, over/under 2.5          13 smaller divisions

"Best price" is football-data.co.uk's Max column: the top of dozens of books, which nobody
gets reliably. So each is re-scored on the SAME bets at a realistic price: the best of the big
fixed-odds books listed by name (Bet365, bwin, William Hill, ...); for G/H, Bet365 closing.

Fair probabilities remove the margin by the power method. CLV = price x fair closing
probability - 1 (Pinnacle closing, else the market average closing); it is far less noisy than
profit. Standard errors are clustered by week. With nine tests, bounds are one-sided 5% after
Bonferroni (z = 2.54).

Verdicts, on the test seasons:
  PASS   ROI lower bound > 0, and still profitable at the realistic price
  PAPER  CLV lower bound > 0 at the realistic price and ROI > 0 there: worth a paper trial
  FAIL   anything else

No future information: pre-match prices are collected on Friday (for Fri-Mon matches) and
Tuesday (Tue-Thu), so for those bets the model sees only matches played BEFORE that day.
Closing-price bets (G, H) use matches before the match day.

Controls, to show the machinery works: betting every match blind must lose about the margin,
and a cheat who already knows the closing line must win.

RESULTS (first and only scored run, 2026-12-22; rules above unchanged)
----------------------------------------------------------------------
Controls behave: blind at the average price -7.5%, at the best price -2.5%; the cheat +8.9%.
Test ROI at the headline / realistic price:
  A  -25.9% / -32.6% (n=269)     D  -6.0% / -9.3%  (n=3,922)    G  +14.6% / +2.4% (n=1,221 / 157)
  B   +0.7% / -12.0% (n=227)     E  -2.4% / -5.0%  (n=19,476)   H   -3.6% / -11.3% (n=17,711)
  C   +1.3% /  -5.7% (n=727)     F  -10.6%         (n=5,546)    I   -2.6% / -5.3% (n=14,826)
All FAIL except G, which meets the PASS rule as written. The rule was too weak: "still
profitable at the realistic price" rested on 157 bets at +2.4% +/- 16.0%. Our model loses in
every form tried (D, E, F, H, I).

Follow-up on G (exploratory, chosen after seeing the results, so weaker evidence):
  * the same 1,221 bets lose 3.2% at the average price; some best prices are plain errors
    (River Plate at 11.0 with Pinnacle at 1.23)
  * same idea in the main leagues, one named book's closing price above Pinnacle's fair price:
    pooled +2.1% +/- 1.6% (2019-21, 13,319 bets) and +3.2% +/- 1.7% (2022+, 10,767 bets), but
    -10.3% +/- 4.1% in 2025/26. Suggestive, not significant. William Hill is the most
    consistent (+5.7% +/- 2.9%, then +8.5% +/- 3.0%), but is the best of eight books looked at.
  * not usable here: it needs Pinnacle's live price, which this source stopped carrying during
    2025/26 (0% coverage in 2026/27), and closing prices exist only as the match starts.

Usage: python scripts/betting_edge_backtest.py      (needs the raw snapshots and the store)
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import forecast_experiment as fe

TOP = ("E0", "D1", "I1", "SP1", "F1")
SMALL = tuple(d for d in fe.DIVISIONS if d not in TOP)
EXTRA = ("ARG", "AUT", "BRA", "CHN", "DNK", "FIN", "IRL", "JPN", "MEX", "NOR", "POL", "ROU")
EXTRA = (*EXTRA, "SWE", "USA")
THRESHOLDS = (0.0, 0.02, 0.04, 0.06, 0.08)
MIN_TUNE_BETS = 300
TEST_FROM = 2022
Z = 2.54
NAMED = ("B365", "BW", "IW", "WH", "VC", "LB", "SKB", "PP", "BV", "BFD")
Row = dict[str, Any]


def odds(row: dict[str, str], keys: tuple[str, ...]) -> list[float]:
    out = []
    for k in keys:
        try:
            v = float((row.get(k) or "").strip())
        except ValueError:
            v = np.nan
        out.append(v if v > 1.0 else np.nan)
    return out if not np.isnan(out).any() else [np.nan] * len(keys)


def named_best(row: dict[str, str], suffixes: tuple[str, ...]) -> list[float]:
    quotes = np.array([odds(row, tuple(b + s for s in suffixes)) for b in NAMED])
    good = quotes[~np.isnan(quotes[:, 0])]
    return list(good.max(axis=0)) if len(good) else [np.nan] * len(suffixes)


def fair(price: np.ndarray) -> np.ndarray:
    """Margin-free probabilities by the power method: p_i = (1/o_i)^k, summing to 1."""
    inv = 1.0 / price
    lo, hi = np.full(len(inv), 0.5), np.full(len(inv), 3.0)
    for _ in range(60):
        k = (lo + hi) / 2
        big = (inv ** k[:, None]).sum(axis=1) > 1
        lo, hi = np.where(big, k, lo), np.where(big, hi, k)
    out: np.ndarray = inv ** ((lo + hi) / 2)[:, None]
    return out


def load_quotes(raw: Path) -> dict[tuple[str, int, str, str], Row]:
    from soccer.domain.names import normalize_name
    from soccer.sources.football_data_co_uk import CLUB_RENAMES

    out: dict[tuple[str, int, str, str], Row] = {}
    for folder in sorted(raw.iterdir()):
        head, _, div = folder.name.partition("_")
        extra = head == "new" and div in EXTRA
        if not extra and not (div in fe.DIVISIONS and head.isdigit() and "19" <= head[:2] < "90"):
            continue
        snaps = sorted(folder.rglob("*.json.gz"))
        if not snaps:
            continue
        with gzip.open(snaps[-1], "rt", encoding="utf-8") as fh:
            text = json.load(fh)["payload"]
        for r in csv.DictReader(io.StringIO(text.lstrip("\ufeff"))):
            day = None
            for fmt in ("%d/%m/%Y", "%d/%m/%y"):
                try:
                    day = datetime.strptime((r.get("Date") or "").strip(), fmt).date()
                    break
                except ValueError:
                    continue
            if day is None:
                continue
            h = (r.get("Home" if extra else "HomeTeam") or "").strip()
            a = (r.get("Away" if extra else "AwayTeam") or "").strip()
            h, a = CLUB_RENAMES.get((div, h), h), CLUB_RENAMES.get((div, a), a)
            x, xc = ("H", "D", "A"), ("CH", "CD", "CA")
            ou, ouc = (">2.5", "<2.5"), ("C>2.5", "C<2.5")
            out[(div, day.toordinal(), normalize_name(h), normalize_name(a))] = {
                "ps": odds(r, tuple("PS" + s for s in x)),
                "avg": odds(r, tuple("Avg" + s for s in x)),
                "max": odds(r, tuple("Max" + s for s in x)),
                "b365": odds(r, tuple("B365" + s for s in x)),
                "named": named_best(r, x),
                "psc": odds(r, tuple("PS" + s for s in xc)),
                "avgc": odds(r, tuple("Avg" + s for s in xc)),
                "maxc": odds(r, tuple("Max" + s for s in xc)),
                "b365c": odds(r, tuple("B365" + s for s in xc)),
                "ou_ps": odds(r, tuple("P" + s for s in ou)),
                "ou_avg": odds(r, tuple("Avg" + s for s in ou)),
                "ou_max": odds(r, tuple("Max" + s for s in ou)),
                "ou_named": odds(r, tuple("B365" + s for s in ou)),
                "ou_psc": odds(r, tuple("P" + s for s in ouc)),
                "ou_avgc": odds(r, tuple("Avg" + s for s in ouc)),
            }
    return out


def price_day(day: int) -> int:
    """The day the pre-match price was collected: Friday for Fri-Mon, Tuesday for Tue-Thu."""
    weekday = datetime.fromordinal(day).weekday()  # Monday 0
    return day - ((weekday - 4) % 7 if weekday in (4, 5, 6, 0) else weekday - 1)


def over_prob(lam: np.ndarray, mu: np.ndarray, rho: float) -> np.ndarray:
    """P(3+ goals) on the same Dixon-Coles grid as `fe.probs`. The low-score correction only
    moves 0-0, 1-0, 0-1 and 1-1, which keep their total, so under 2.5 stays Poisson."""
    t = lam + mu
    under: np.ndarray = np.exp(-t) * (1 + t + t * t / 2)
    return 1 - under


_DIVS: dict[str, fe.Division] = {}


def predict(args: tuple[str, bool]) -> tuple[str, dict[int, tuple[float, float]]]:
    """{row index: (home xG, away xG)}, refit for every information cut-off day."""
    code, at_close = args
    div, cfg = _DIVS[code], fe.live_config()
    out: dict[int, tuple[float, float]] = {}
    cut = div.day if at_close else np.array([price_day(int(d)) for d in div.day])
    start = np.array([start_year(s) for s in div.seasons])
    first = 2014 if at_close else 2019
    for s in range(2, len(div.seasons)):
        if start[s] < first:
            continue
        rows = np.flatnonzero(div.season_idx == s)
        for c in np.unique(cut[rows]):
            train = np.flatnonzero(
                (div.season_idx >= s - (fe.WINDOW_SEASONS - 1))
                & (div.season_idx <= s)
                & (div.day < c)
            )
            if len(train) < 60:
                continue
            att, dfn, ha, aa = fe.fit(div, train, cfg)
            for i in rows[cut[rows] == c]:
                lam = ha * att[div.home[i]] * dfn[div.away[i]]
                mu = aa * att[div.away[i]] * dfn[div.home[i]]
                if lam > 0 and mu > 0:
                    out[int(i)] = (float(lam), float(mu))
    return code, out


def start_year(season: str) -> int:
    from soccer.sources.football_data_co_uk import season_sort_key

    if len(season) == 4 and (int(season[:2]) + 1) % 100 == int(season[2:]):
        return 1900 + int(season[:2]) if int(season[:2]) >= 90 else 2000 + int(season[:2])
    assert season_sort_key(season)
    return int(season[:4])


def build(db: Path, raw: Path) -> dict[str, np.ndarray]:
    codes = (*fe.DIVISIONS, *EXTRA)
    _DIVS.update(fe._load_cached(db, codes))
    quotes = load_quotes(raw)
    jobs = [(c, c in EXTRA) for c in codes if c in _DIVS]
    with ProcessPoolExecutor(6, mp_context=mp.get_context("fork")) as ex:
        predicted = dict(ex.map(predict, jobs))
    cols: dict[str, list[Any]] = {}
    missing = 0
    for code, _x in jobs:
        div = _DIVS[code]
        for i in range(len(div.day)):
            year = start_year(div.seasons[div.season_idx[i]])
            if year < (2014 if code in EXTRA else 2019):
                continue
            q = quotes.get((code, int(div.day[i]), div.teams[div.home[i]], div.teams[div.away[i]]))
            if q is None:
                missing += 1
                continue
            lam, mu = predicted[code].get(i, (np.nan, np.nan))
            rec = {
                **q,
                "div": code,
                "year": year,
                "week": int(div.day[i]) // 7,
                "lam": lam,
                "mu": mu,
                "y": 0 if div.hg[i] > div.ag[i] else 1 if div.hg[i] == div.ag[i] else 2,
                "y_ou": 0 if div.hg[i] + div.ag[i] > 2 else 1,
            }
            for k, v in rec.items():
                cols.setdefault(k, []).append(v)
    print(f"{len(cols['y'])} matches with quotes; {missing} results had no matching quote row")
    return {k: np.array(v) for k, v in cols.items()}


def clustered(x: np.ndarray, week: np.ndarray) -> tuple[float, float]:
    """Mean and its week-clustered standard error."""
    if len(x) < 2:
        return float("nan"), float("nan")
    m = float(x.mean())
    _u, inv = np.unique(week, return_inverse=True)
    sums = np.bincount(inv, x - m)
    return m, float(np.sqrt((sums**2).sum()) / len(x))


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    d = build(root / "data/analytics.duckdb", root / "data/raw/football_data_co_uk")
    rho = fe.live_config().rho
    n = len(d["y"])
    ok = ~np.isnan(d["lam"])
    p_model = np.full((n, 3), np.nan)
    p_model[ok] = fe.probs(d["lam"][ok], d["mu"][ok], rho)
    over = over_prob(d["lam"], d["mu"], rho)
    p_ou = np.stack([over, 1 - over], axis=1)

    def close_fair(ps: str, avg: str) -> np.ndarray:
        a, b = fair(d[ps]), fair(d[avg])
        return np.where(np.isnan(a), b, a)

    close, close_ou = close_fair("psc", "avgc"), close_fair("ou_psc", "ou_avgc")
    top, small = np.isin(d["div"], TOP), np.isin(d["div"], SMALL)
    extra = np.isin(d["div"], EXTRA)
    main18 = top | small
    # name: (which matches, fair probs, best price, realistic price, closing fair, outcome)
    plan: dict[str, tuple[Any, ...]] = {
        "A best price v Pinnacle": (main18, fair(d["ps"]), d["max"], d["named"], close, d["y"]),
        "B best price v average": (main18, fair(d["avg"]), d["max"], d["named"], close, d["y"]),
        "C best O/U v Pinnacle": (
            *(main18, fair(d["ou_ps"]), d["ou_max"], d["ou_named"], close_ou, d["y_ou"]),
        ),
        "D model, top 5": (top, p_model, d["max"], d["named"], close, d["y"]),
        "E model, smaller": (small, p_model, d["max"], d["named"], close, d["y"]),
        "F model at Bet365": (small, p_model, d["b365"], d["b365"], close, d["y"]),
        "G extra, best close": (extra, fair(d["psc"]), d["maxc"], d["b365c"], None, d["y"]),
        "H extra, model": (extra, p_model, d["maxc"], d["b365c"], None, d["y"]),
        "I model O/U, smaller": (small, p_ou, d["ou_max"], d["ou_named"], close_ou, d["y_ou"]),
    }
    idx = np.arange(n)
    tune, test = d["year"] < TEST_FROM, d["year"] >= TEST_FROM

    def bets(
        where: np.ndarray, p: np.ndarray, price: np.ndarray, t: float
    ) -> tuple[np.ndarray, np.ndarray]:
        ev = p * price - 1
        usable = where & ~np.isnan(ev).any(axis=1)
        pick = np.where(usable, np.nanargmax(np.where(np.isnan(ev), -9, ev), axis=1), 0)
        chosen = usable & (ev[idx, pick] >= t)
        return np.flatnonzero(chosen), pick[chosen]

    def score(rows: np.ndarray, pick: np.ndarray, price: np.ndarray, y: np.ndarray, cl: Any) -> Any:
        got = price[rows, pick]
        has = ~np.isnan(got)
        rows, pick, got = rows[has], pick[has], got[has]
        profit = np.where(y[rows] == pick, got - 1, -1.0)
        roi = clustered(profit, d["week"][rows])
        if cl is None:
            return len(rows), roi, (float("nan"), float("nan")), rows, profit
        v = got * cl[rows, pick] - 1
        keep = ~np.isnan(v)
        return len(rows), roi, clustered(v[keep], d["week"][rows][keep]), rows, profit

    print("\nCONTROLS (all 18 main leagues, 1X2)")
    every = np.flatnonzero(main18 & ~np.isnan(d["avg"][:, 0]) & ~np.isnan(d["max"][:, 0]))
    for label, col in (("average", "avg"), ("Bet365", "b365"), ("best", "max")):
        r = [score(every, np.full(len(every), k), d[col], d["y"], close) for k in range(3)]
        got = np.concatenate([x[4] for x in r])
        print(f"  blind, every outcome at the {label} price: ROI {got.mean():+.2%}, n={len(got)}")
    rows, pick = bets(main18, close, d["max"], 0.04)
    c = score(rows, pick, d["max"], d["y"], close)
    print(f"  cheat who knows the close, best price, 4%+: ROI {c[1][0]:+.2%}, n={c[0]}")

    print(f"\nTEST SEASONS ({TEST_FROM}+). Bounds are one-sided 5% after Bonferroni (z={Z}).")
    for name, (where, p, price, real, cl, y) in plan.items():
        tuned = {t: score(*bets(where & tune, p, price, t), price, y, cl) for t in THRESHOLDS}
        eligible = {t: r for t, r in tuned.items() if r[0] >= MIN_TUNE_BETS}
        if not eligible:
            print(f"\n{name}: too few tune bets { {t: r[0] for t, r in tuned.items()} }")
            continue
        t = max(eligible, key=lambda k: eligible[k][1][0])
        rows, pick = bets(where & test, p, price, t)
        best, true = score(rows, pick, price, y, cl), score(rows, pick, real, y, cl)
        print(f"\n{name}: threshold {t:.0%} (tune ROI {eligible[t][1][0]:+.2%}, n={tuned[t][0]})")
        for label, r in (("headline price", best), ("realistic price", true)):
            m, se = r[1]
            text = f"  {label:16s} n={r[0]:6d}  ROI {m:+.2%} +/- {se:.2%} (bound {m - Z * se:+.2%})"
            if cl is not None:
                text += (
                    f"  CLV {r[2][0]:+.2%} +/- {r[2][1]:.2%} (bound {r[2][0] - Z * r[2][1]:+.2%})"
                )
            print(text)
        years = {
            int(v): f"{best[4][d['year'][best[3]] == v].mean():+.1%}"
            for v in np.unique(d["year"][best[3]])
        }
        print(f"  headline ROI by season start: {years}")
        passed = best[1][0] - Z * best[1][1] > 0 and true[1][0] > 0
        paper = cl is not None and true[2][0] - Z * true[2][1] > 0 and true[1][0] > 0
        print(f"  VERDICT: {'PASS' if passed else 'PAPER' if paper else 'FAIL'}")


if __name__ == "__main__":
    main()
