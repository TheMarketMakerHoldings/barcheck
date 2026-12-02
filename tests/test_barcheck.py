"""Faults are planted at known rows, and the report must name those rows and nothing else."""

import datetime as dt
import json
from collections.abc import Callable
from dataclasses import replace
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from synthetic import NEW_YORK, clean, new_york_minute, stamped, take

import barcheck
from barcheck import Bars, check, infer_clock, newyork_offset, opening_time, read_csv
from barcheck.__main__ import main

BASE = clean(days=60)
YEAR = clean(days=364)
THREE = ("open", "high", "low", "close")


def codes(report: barcheck.Report) -> set[str]:
    return {f.code for f in report.findings}


def pick(rng: np.random.Generator, n: int, k: int, gap: int = 5) -> np.ndarray:
    """K rows, sorted, at least ``gap`` apart and away from the ends."""
    while True:
        rows = np.sort(rng.choice(np.arange(gap, n - gap), k, replace=False))
        if (np.diff(rows) >= gap).all():
            return rows


# --- the clean file -------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(6))
def test_clean_bars_have_no_findings(seed: int) -> None:
    report = check(clean(days=60, seed=seed))
    assert report.findings == ()
    assert report.ok
    assert report.spacing == 60
    assert report.tick == 0.25


def test_clean_bars_survive_a_daylight_saving_change() -> None:
    # Two changes of the clock fall inside a year, and neither is a hole or a repeat.
    report = check(YEAR)
    assert report.findings == ()


# --- daylight saving ------------------------------------------------------------------------


def test_newyork_offset_matches_the_time_zone_database() -> None:
    hours = np.arange("2007-01-01", "2038-01-01", dtype="datetime64[h]").astype("datetime64[s]")
    expected = [
        h.replace(tzinfo=dt.UTC).astimezone(NEW_YORK).utcoffset().total_seconds() / 60
        for h in hours.tolist()
    ]
    assert len(hours) == 271_752
    np.testing.assert_array_equal(newyork_offset(hours), expected)


def test_newyork_offset_to_the_second() -> None:
    t = np.array(
        [
            "2025-03-09T06:59:59",
            "2025-03-09T07:00:00",
            "2025-11-02T05:59:59",
            "2025-11-02T06:00:00",
        ],
        dtype="datetime64[s]",
    )
    assert newyork_offset(t).tolist() == [-300, -240, -240, -300]


def test_newyork_offset_refuses_dates_before_its_rule() -> None:
    with pytest.raises(ValueError, match="2007"):
        newyork_offset(np.array(["2006-12-31T00:00:00"], dtype="datetime64[s]"))
    assert len(newyork_offset(np.array([], dtype="datetime64[s]"))) == 0


# --- the clock ------------------------------------------------------------------------------

CLOCKS: list[tuple[str | int, str]] = [
    ("America/New_York", "New York time"),
    ("America/Chicago", "Chicago time"),
    ("America/Denver", "Denver time"),
    ("America/Los_Angeles", "Los Angeles time"),
    (0, "UTC"),
    (-300, "UTC-5 all year"),
    (-360, "UTC-6 all year"),
    (120, "UTC+2 all year"),
    (330, "UTC+5:30 all year"),
    (540, "UTC+9 all year"),
    (600, "UTC+10 all year"),
]


@pytest.mark.parametrize(("zone", "name"), CLOCKS)
def test_every_clock_is_recognised_over_a_year(zone: str | int, name: str) -> None:
    assert infer_clock(stamped(YEAR, zone)).name == name


def test_a_clock_that_moves_with_new_york_hours_ahead() -> None:
    # Seven hours ahead of New York all year, as many broker platforms are ("New York close").
    ny = stamped(YEAR, "America/New_York")
    shifted = replace(ny, time=ny.time + np.timedelta64(7, "h"))
    name = "a clock 7 hours ahead of New York, changing with it"
    assert infer_clock(shifted).name == name
    behind = replace(ny, time=ny.time - np.timedelta64(5, "h"))
    assert infer_clock(behind).name == "a clock 5 hours behind New York, changing with it"


def test_an_impossible_mix_of_seasons_is_not_named() -> None:
    ny = stamped(YEAR, "America/New_York")
    winter = newyork_offset(ny.time) == -300
    odd = replace(ny, time=np.where(winter, ny.time + np.timedelta64(3, "h"), ny.time))
    assert "not with New York" in infer_clock(odd).name


@pytest.mark.parametrize(
    ("start", "first", "second"),
    [
        ("2025-06-01", "Chicago time", "UTC-5 all year"),
        ("2025-12-01", "Chicago time", "UTC-6 all year"),
    ],
)
def test_one_season_gives_both_possibilities(start: str, first: str, second: str) -> None:
    clock = infer_clock(stamped(clean(start, 40), "America/Chicago"))
    assert clock.name.startswith(f"{first} or {second} (")
    assert (clock.summer is None) != (clock.winter is None)


def test_the_clock_is_found_without_volume() -> None:
    no_volume = replace(YEAR, volume=None)
    assert infer_clock(stamped(no_volume, "America/Chicago")).name == "Chicago time"
    empty = replace(YEAR, volume=np.zeros(len(YEAR)))
    assert infer_clock(stamped(empty, 0)).name == "UTC"


def test_unknown_when_nothing_shows_it() -> None:
    few_days = clean(days=8)
    assert infer_clock(stamped(few_days, 0)).name == "unknown"
    rng = np.random.default_rng(1)
    flat = replace(BASE, volume=rng.poisson(50, len(BASE)).astype(float))
    assert infer_clock(stamped(flat, 0)).name == "unknown"
    assert infer_clock(flat).name == "unknown"
    weekend = take(
        BASE, np.flatnonzero((BASE.time.astype("datetime64[D]").astype(int) + 3) % 7 > 5)
    )
    assert infer_clock(stamped(weekend, 0)).name == "unknown"


def test_hourly_bars_are_too_coarse_to_tell() -> None:
    hourly = take(BASE, np.flatnonzero(BASE.time.astype(int) % 3600 == 0))
    assert infer_clock(stamped(hourly, 0)).name == "unknown"


def test_a_wrong_claim_is_caught_and_a_right_one_is_not() -> None:
    right = infer_clock(BASE)
    assert (right.name, right.claim_wrong) == ("as stated in the file", False)
    assert right.opening is not None
    assert right.opening.minute == 570
    assert right.opening.agreement > 0.99
    hour_off = replace(BASE, offset=BASE.offset + 60)
    report = check(hour_off)
    assert report.clock.claim_wrong
    assert "8:30" in report["clock_claim"].message


def test_opening_time_ignores_a_session_reopening() -> None:
    # 18:00 goes from nothing to trading every day, the largest relative jump of all.
    local = stamped(BASE, "America/New_York")
    volume = np.where(new_york_minute(BASE.time) == 1080, 5000.0, local.volume)
    opening = opening_time(local.time, volume)
    assert opening is not None
    assert opening.minute == 570


def test_clock_findings() -> None:
    for bars in (BASE, YEAR):
        report = check(stamped(bars, "America/New_York"))
        assert report.clock.is_new_york
        assert "clock" not in report
    assert not infer_clock(stamped(YEAR, -300)).is_new_york
    assert not infer_clock(stamped(clean(days=8), 0)).is_new_york
    assert "Chicago" in check(stamped(YEAR, "America/Chicago"))["clock"].message
    assert "clock_unknown" in check(stamped(clean(days=8), 0))


def test_another_markets_opening_time() -> None:
    chicago_open = infer_clock(stamped(YEAR, "America/Chicago"), open_minute=510)
    assert chicago_open.name == "New York time"


# --- planted faults -------------------------------------------------------------------------


def _set(bars: Bars, **columns: np.ndarray) -> Bars:
    return replace(bars, **columns)


def high_too_low(b: Bars, rows: np.ndarray) -> Bars:
    high = b.high.copy()
    high[rows] = np.minimum(b.open, b.close)[rows] - 0.25
    return _set(b, high=high)


def low_too_high(b: Bars, rows: np.ndarray) -> Bars:
    low = b.low.copy()
    low[rows] = np.maximum(b.open, b.close)[rows] + 0.25
    return _set(b, low=low)


def nan_close(b: Bars, rows: np.ndarray) -> Bars:
    close = b.close.copy()
    close[rows] = np.nan
    return _set(b, close=close)


def off_tick(b: Bars, rows: np.ndarray) -> Bars:
    high = b.high.copy()
    high[rows] += 0.1
    return _set(b, high=high)


def negative_volume(b: Bars, rows: np.ndarray) -> Bars:
    assert b.volume is not None
    volume = b.volume.copy()
    volume[rows] = -1
    return _set(b, volume=volume)


def zero_volume(b: Bars, rows: np.ndarray) -> Bars:
    assert b.volume is not None
    volume = b.volume.copy()
    volume[rows] = 0
    return _set(b, volume=volume)


def spike_up(b: Bars, rows: np.ndarray) -> Bars:
    high = b.high.copy()
    high[rows] += 2000
    return _set(b, high=high)


def spike_down(b: Bars, rows: np.ndarray) -> Bars:
    low = b.low.copy()
    low[rows] -= 2000
    return _set(b, low=low)


PLANTS: list[tuple[str, str, Callable[[Bars, np.ndarray], Bars]]] = [
    ("impossible_bar", "error", high_too_low),
    ("impossible_bar", "error", low_too_high),
    ("missing_price", "error", nan_close),
    ("off_tick", "warning", off_tick),
    ("bad_volume", "error", negative_volume),
    ("no_volume", "warning", zero_volume),
    ("spike", "warning", spike_up),
    ("spike", "warning", spike_down),
]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(("code", "severity", "plant"), PLANTS)
def test_planted_fault_is_found_at_exactly_its_rows(
    code: str, severity: str, plant: Callable[[Bars, np.ndarray], Bars], seed: int
) -> None:
    rng = np.random.default_rng(seed)
    rows = pick(rng, len(BASE), 12)
    if code == "spike":  # a spike needs a neighbour a minute away on both sides
        step = np.diff(BASE.time).astype(int)
        rows = rows[(step[rows - 1] == 60) & (step[rows] == 60)]
    report = check(plant(BASE, rows), tick=0.25 if code == "off_tick" else None)
    assert codes(report) == {code}
    assert report[code].rows == tuple(rows.tolist())
    assert report[code].count == len(rows)
    assert report[code].severity == severity
    assert not report.ok


def test_a_price_of_zero_or_less() -> None:
    down = BASE.low.min() - 1
    low = replace(BASE, open=BASE.open - down, high=BASE.high - down, low=BASE.low - down)
    low = replace(low, close=BASE.close - down)
    assert check(low).findings == ()
    under = replace(low, low=np.where(np.arange(len(low)) == 777, -0.25, low.low))
    finding = check(under, tick=0.25)["price_not_positive"]
    assert (finding.rows, finding.severity) == ((777,), "warning")


def test_inferred_tick_flags_the_stray_prices() -> None:
    rows = np.array([100, 5000])
    finding = check(off_tick(BASE, rows))["off_tick"]
    assert finding.rows == (100, 5000)
    assert "as nearly every other price is" in finding.message


@pytest.mark.parametrize("tick", [0.01, 0.005, 0.1, 0.25, 0.5, 1.0, 5.0, 0.0001, 0.00005])
def test_tick_is_inferred(tick: float) -> None:
    assert check(clean(days=20, tick=tick)).tick == pytest.approx(tick)


def test_tick_is_not_guessed_from_few_or_irregular_prices() -> None:
    few = take(BASE, np.arange(10))
    assert check(few).tick is None
    rng = np.random.default_rng(0)
    noise = rng.uniform(0, 1e-7, len(BASE))
    ragged = replace(BASE, **{c: getattr(BASE, c) * 1.0000001234567 + noise for c in THREE})
    assert check(ragged).tick is None


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_tick_must_be_positive(bad: float) -> None:
    with pytest.raises(ValueError, match="tick"):
        check(BASE, tick=bad)


# --- order and repeats ----------------------------------------------------------------------


def test_out_of_order_rows() -> None:
    order = np.arange(len(BASE))
    for i in (500, 9000):
        order[[i, i + 1]] = order[[i + 1, i]]
    report = check(take(BASE, order))
    assert report["out_of_order"].rows == (501, 9001)


def test_newest_first_is_one_warning_not_thousands_of_errors() -> None:
    report = check(take(BASE, np.arange(len(BASE))[::-1]))
    assert codes(report) == {"newest_first"}
    assert report["newest_first"].severity == "warning"


def test_repeated_rows() -> None:
    again = np.sort(np.concatenate((np.arange(len(BASE)), [40, 800, 800])))
    same = check(take(BASE, again))["duplicate"]
    assert (same.count, same.severity) == (3, "warning")
    assert same.rows == (41, 802, 803)
    b = take(BASE, again)
    differ = replace(b, close=np.where(np.arange(len(b)) == 802, b.low, b.close))
    if differ.close[802] == b.close[802]:
        differ = replace(b, close=np.where(np.arange(len(b)) == 802, b.high, b.close))
    found = check(differ)["duplicate"]
    assert found.severity == "error"
    assert "2 with different prices" in found.message  # 802 differs from 801, and 803 from 802


@pytest.mark.parametrize("seed", range(40))
def test_order_and_repeats_match_a_plain_python_version(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 60))
    minute = rng.integers(0, 25, n)
    symbol = rng.choice(["A", "B"], n)
    price = rng.integers(1, 3, n).astype(float)
    bars = Bars(
        time=np.datetime64("2025-01-06T00:00:00") + minute.astype("timedelta64[m]"),
        open=price,
        high=price,
        low=price,
        close=price,
        symbol=symbol,
    )
    try:
        report = check(bars)
    except ValueError:
        for s in "AB":
            assert len(set(minute[symbol == s].tolist())) < 2
        return
    back = tuple(i for i in range(1, n) if minute[i] < minute[i - 1])
    down = all(minute[i] <= minute[i - 1] for i in range(1, n))
    if back and not down:
        assert report["out_of_order"].rows == back
    seen: set[tuple[str, int]] = set()
    repeats = []
    for i in range(n):
        key = (str(symbol[i]), int(minute[i]))
        if key in seen:
            repeats.append(i)
        seen.add(key)
    assert (report["duplicate"].rows if "duplicate" in report else ()) == tuple(repeats)
    both = {int(m) for m in minute if {("A", int(m)), ("B", int(m))} <= seen}
    rows = tuple(i for i in range(n) if int(minute[i]) in both)
    assert (report["mixed_contracts"].rows if "mixed_contracts" in report else ()) == rows


# --- contracts ------------------------------------------------------------------------------


def test_one_contract_after_another() -> None:
    n = len(BASE)
    symbol = np.where(np.arange(n) < 20_000, "NQH5", "NQM5")
    lift = np.where(np.arange(n) < 20_000, 0.0, 200.0)
    bars = replace(BASE, symbol=symbol, **{c: getattr(BASE, c) + lift for c in THREE})
    report = check(bars)
    assert report.ok
    assert report["contract_change"].rows == (20_000,)
    jump = bars.open[20_000] - bars.close[19_999]
    assert f"by up to {jump:g}" in report["contract_change"].message


def test_mixed_contracts() -> None:
    both = np.sort(np.concatenate((np.arange(len(BASE)), np.arange(3000, 3100))))
    b = take(BASE, both)
    second = np.concatenate(([False], np.diff(both) == 0))
    bars = replace(b, symbol=np.where(second, "NQM5", "NQH5"))
    found = check(bars)["mixed_contracts"]
    assert found.severity == "error"
    assert len(found.rows) == 200
    assert "100 times" in found.message
    assert "duplicate" not in check(bars)


def test_one_symbol_is_no_finding() -> None:
    assert check(replace(BASE, symbol=np.full(len(BASE), "NQH5"))).findings == ()


# --- holes ----------------------------------------------------------------------------------


def _day_rows(bars: Bars, date: str, a: int, b: int) -> np.ndarray:
    """Rows of one New York date with a minute of the day in [a, b)."""
    local = bars.time + newyork_offset(bars.time).astype("timedelta64[m]")
    minute = new_york_minute(bars.time)
    same = local.astype("datetime64[D]") == np.datetime64(date)
    return np.flatnonzero(same & (minute >= a) & (minute < b))


def test_missing_bars_at_the_busy_time() -> None:
    gone = _day_rows(BASE, "2025-02-05", 575, 577)
    assert len(gone) == 2
    report = check(take(BASE, np.setdiff1d(np.arange(len(BASE)), gone)))
    assert codes(report) == {"missing_bars"}
    assert (report["missing_bars"].count, report["missing_bars"].rows) == (2, (int(gone[0]),))


def test_a_single_quiet_minute_is_a_note_and_an_outage_is_not() -> None:
    one = _day_rows(BASE, "2025-02-05", 200, 201)
    five = _day_rows(BASE, "2025-02-06", 200, 205)
    quiet = check(take(BASE, np.setdiff1d(np.arange(len(BASE)), one)))
    assert codes(quiet) == {"quiet"}
    assert quiet.ok
    outage = check(take(BASE, np.setdiff1d(np.arange(len(BASE)), five)))
    assert outage["missing_bars"].count == 5


def test_an_early_close_is_a_note() -> None:
    early = _day_rows(BASE, "2025-02-06", 780, 1020)
    report = check(take(BASE, np.setdiff1d(np.arange(len(BASE)), early)))
    assert codes(report) == {"long_hole"}
    assert report["long_hole"].count == 1


def test_a_holiday_is_a_note() -> None:
    holiday = _day_rows(BASE, "2025-02-05", 100, 900)
    report = check(take(BASE, np.setdiff1d(np.arange(len(BASE)), holiday)))
    assert codes(report) == {"short_day"}


def test_a_hole_at_the_end_of_a_day_points_at_the_bar_before_it() -> None:
    last = _day_rows(BASE, "2025-02-06", 1430, 1440)
    report = check(take(BASE, np.setdiff1d(np.arange(len(BASE)), last)))
    assert report["missing_bars"].rows == (int(last[0]) - 1,)


def test_minutes_that_often_have_no_trade_are_not_missing() -> None:
    # One overnight minute in five has no bar at all, as in a thin market.
    rng = np.random.default_rng(0)
    minute = new_york_minute(BASE.time)
    night = (minute < 570) | (minute >= 960)
    keep = np.flatnonzero(~night | (rng.random(len(BASE)) > 0.2))
    assert "missing_bars" not in check(take(BASE, keep))


@pytest.mark.parametrize("absent", [0.02, 0.06, 0.2, 0.4])
@pytest.mark.parametrize("seed", range(3))
def test_false_alarms_in_a_thin_market(absent: float, seed: int) -> None:
    # Minutes outside the day session are absent at random, so no absence there is a fault.
    rng = np.random.default_rng(seed)
    minute = new_york_minute(YEAR.time)
    night = (minute < 570) | (minute >= 960)
    keep = np.flatnonzero(~night | (rng.random(len(YEAR)) > absent))
    report = check(take(YEAR, keep))
    assert "missing_bars" not in report
    assert "short_day" not in report


@pytest.mark.parametrize("seed", range(4))
def test_holes_match_a_plain_python_version(seed: int) -> None:
    rng = np.random.default_rng(seed)
    keep = np.ones(len(BASE), dtype=bool)
    for start in rng.integers(0, len(BASE) - 60, 40):
        keep[start : start + int(rng.choice([1, 1, 2, 4, 5, 6, 29, 30, 45]))] = False
    keep[[0, -1]] = True
    bars = take(BASE, np.flatnonzero(keep))
    report = check(bars)
    got = {c: report[c].count if c in report else 0 for c in ("missing_bars", "quiet", "long_hole")}
    local = (bars.time + newyork_offset(bars.time).astype("timedelta64[m]")).tolist()
    volume = bars.volume
    assert volume is not None
    on: dict[dt.date, set[int]] = {}
    total: dict[int, list[float]] = {}
    for t, v in zip(local, volume.tolist(), strict=True):
        m = t.hour * 60 + t.minute
        on.setdefault(t.date(), set()).add(m)
        total.setdefault(m, []).append(v)
    mean = {m: sum(v) / len(v) for m, v in total.items()}
    often = max(len(v) for v in total.values()) * 0.5
    cut = float(np.quantile([mean[m] for m, v in total.items() if len(v) >= often], 0.65))
    dates = sorted(on)[1:-1]
    want = {"missing_bars": 0, "quiet": 0, "long_hole": 0}

    def runs(minutes: list[int]) -> list[list[int]]:
        found: list[list[int]] = []
        for m in minutes:
            if found and m == found[-1][-1] + 1:
                found[-1].append(m)
            else:
                found.append([m])
        return found

    for w in range(7):
        days = [d for d in dates if d.weekday() == w]
        if len(days) < 8:
            continue
        opened = [m for m in range(1440) if sum(m in on[d] for d in days) >= 0.5 * len(days)]
        counts = {d: sum(m in on[d] for m in opened) for d in days}
        whole = [d for d in days if counts[d] >= 0.8 * float(np.median(list(counts.values())))]
        shut: dict[dt.date, set[int]] = {d: set() for d in whole}
        for d in whole:
            for run in runs([m for m in opened if m not in on[d]]):
                if len(run) >= 30:
                    want["long_hole"] += 1
                    shut[d] |= set(run)
        for d in whole:
            share = []
            for m in range(1440):
                others = [e for e in whole if e != d and m not in shut[e]]
                seen = sum(m in on[e] for e in others)
                share.append(seen / len(others) if len(others) >= 7 else 0.0)
            usual, certain = [], set()
            for m in range(1440):
                near = [x for x in share[max(0, m - 15) : m + 16] if x >= 0.5]
                around = sum(near) / len(near) if near else 0.0
                if share[m] >= 0.95 and around >= 0.95:
                    usual.append(m)
                if around >= 0.995:
                    certain.add(m)
            for run in runs([m for m in usual if m not in on[d] and m not in shut[d]]):
                if len(run) >= 5 or any(mean[m] >= cut and m in certain for m in run):
                    want["missing_bars"] += len(run)
                else:
                    want["quiet"] += len(run)
    assert got == want


def test_what_could_not_be_checked_is_said() -> None:
    short = check(clean(days=40))
    assert short.findings == ()
    assert [w.split(" (")[0] for w in short.not_checked] == ["missing bars"]
    assert "NOT CHECKED: missing bars" in str(short)
    assert check(BASE).not_checked == ()
    tiny = check(stamped(take(BASE, np.arange(20)), 0))
    assert len(tiny.not_checked) == 3


def test_a_price_off_by_a_cent_is_not_rounded_away() -> None:
    high = BASE.high.copy()
    high[321] += 0.01
    assert check(replace(BASE, high=high))["off_tick"].rows == (321,)


def test_uneven_spacing_skips_the_hole_check() -> None:
    n = 50
    p = np.full(n, 10.0)
    time = np.datetime64("2025-01-06T00:00:00") + np.arange(n) * np.timedelta64(7 * 60, "s")
    moving = p + np.arange(n)
    bars = Bars(time=time, open=moving, high=moving, low=moving, close=moving)
    assert check(bars).spacing == 420
    assert "every 7 min" in str(check(bars))
    seconds = replace(bars, time=time[0] + np.arange(n) * np.timedelta64(5, "s"))
    assert "every 5 s" in str(check(seconds))


# --- frozen prices and spikes ---------------------------------------------------------------


def test_frozen_prices() -> None:
    first = int(_day_rows(BASE, "2025-02-05", 600, 601)[0])
    columns = {c: getattr(BASE, c).copy() for c in THREE}
    for c in columns.values():
        c[first : first + 30] = BASE.close[first]
    found = check(replace(BASE, **columns))["stale"]
    assert (found.rows, found.count, found.severity) == ((first,), 1, "warning")
    assert "1 stretch of" in found.message
    for c in columns:
        columns[c][first + 29] = getattr(BASE, c)[first + 29]
    assert "stale" not in check(replace(BASE, **columns))


def test_a_real_move_is_not_a_spike() -> None:
    # A jump that stays, and a big bar whose neighbours overlap it, are not spikes.
    at = int(_day_rows(BASE, "2025-02-05", 600, 601)[0])
    lift = np.where(np.arange(len(BASE)) >= at, 500.0, 0.0)
    moved = replace(BASE, **{c: getattr(BASE, c) + lift for c in THREE})
    assert "spike" not in check(moved)


def test_thin_one_price_bars_do_not_make_spikes() -> None:
    # Each bar holds one price, so its own size is zero; the moves between bars set the scale.
    rng = np.random.default_rng(3)
    n = 5000
    p = 29_000 + 0.25 * np.cumsum(rng.integers(-40, 41, n))
    time = np.datetime64("2025-01-06T00:00:00") + np.arange(n) * np.timedelta64(60, "s")
    bars = Bars(time=time, open=p, high=p, low=p, close=p)
    assert "spike" not in check(bars)


def test_two_bars_are_too_few_for_a_spike() -> None:
    assert "spike" not in check(take(BASE, np.arange(2)))


# --- reading files --------------------------------------------------------------------------

ROW = "10,12,9,11"
FORMATS = {
    "iso": ("time", "2025-01-06 09:30:00", None),
    "iso minute": ("time", "2025-01-06 09:30", None),
    "iso t": ("time", "2025-01-06T09:30:00", None),
    "z": ("time", "2025-01-06T09:30:00Z", 0),
    "nanoseconds": ("ts_event", "2025-01-06T09:30:00.000000000Z", 0),
    "offset": ("time", "2025-01-06T09:30:00-05:00", -300),
    "offset no colon": ("time", "2025-01-06T09:30:00+0530", 330),
    "us": ("DateTime", "1/6/2025 9:30:00 AM", None),
    "us 24": ("DateTime", "01/06/2025 09:30", None),
}


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize("delimiter", [",", ";", "\t"])
def test_time_formats(name: str, delimiter: str) -> None:
    head, stamp, offset = FORMATS[name]
    text = f"{head},Open,High,Low,Close\n{stamp},{ROW}\n".replace(",", delimiter)
    bars = read_csv(chr(0xFEFF) + text)
    assert bars.time.tolist() == [dt.datetime(2025, 1, 6, 9, 30)]
    assert (None if bars.offset is None else bars.offset.tolist()) == (
        None if offset is None else [offset]
    )
    assert [float(getattr(bars, c)[0]) for c in THREE] == [10, 12, 9, 11]
    if offset is not None:
        assert bars.utc is not None
        assert bars.utc[0] == bars.time[0] - np.timedelta64(offset, "m")


@pytest.mark.parametrize("stamp", ["1736155800", "1736155800000", "1736155800000000000"])
def test_unix_times(stamp: str) -> None:
    bars = read_csv(f"time,open,high,low,close\n{stamp},{ROW}\n")
    assert bars.utc is not None
    assert bars.utc.tolist() == [dt.datetime(2025, 1, 6, 9, 30)]


@pytest.mark.parametrize(
    ("hour", "want"), [("12:05:00 AM", 0), ("12:05:00 PM", 12), ("1:05 pm", 13)]
)
def test_twelve_hour_clock(hour: str, want: int) -> None:
    bars = read_csv(f"time,o,h,l,c\n1/6/2025 {hour},{ROW}\n")
    assert bars.time.tolist() == [dt.datetime(2025, 1, 6, want, 5)]


def test_separate_date_time_and_offset_columns() -> None:
    bars = read_csv(f"Date,Time,UTC,Open,High,Low,Close\n01/06/2025,09:30:00,-05:00,{ROW}\n")
    assert bars.time.tolist() == [dt.datetime(2025, 1, 6, 9, 30)]
    assert bars.offset is not None
    assert bars.offset.tolist() == [-300]


def test_rows_that_cannot_be_read_are_listed() -> None:
    text = (
        f"time,open,high,low,close\n2025-01-06 09:30,{ROW}\nyesterday,{ROW}\n\n"
        f"2025-01-06 09:31,ten,12,9,11\n2025-01-06 09:32,10\n1/6/2025 13:05 PM,{ROW}\n"
        f"2025-01-06 09:33,{ROW}\n"
    )
    bars = read_csv(text)
    assert len(bars) == 2
    assert bars.skipped == (3, 5, 6, 7)
    finding = check(bars)["unreadable"]
    assert (finding.count, finding.severity) == (4, "error")
    many = read_csv(text + "bad\n" * 6)
    assert "..." in check(many)["unreadable"].message
    one = read_csv("\n".join(text.split("\n")[:3] + text.split("\n")[-2:]))
    assert "1 row of the file could not be read and is" in check(one)["unreadable"].message


def test_the_filled_volume_column_is_used() -> None:
    head = "time,open,high,low,close,Volume(from bar),Volume\n"
    first = read_csv(head + f"2025-01-06 09:30,{ROW},50,0\n2025-01-06 09:31,{ROW},60,0\n")
    second = read_csv(head + f"2025-01-06 09:30,{ROW},0,70\n2025-01-06 09:31,{ROW},0,80\n")
    assert first.volume is not None
    assert second.volume is not None
    assert (first.volume.tolist(), second.volume.tolist()) == ([50, 60], [70, 80])
    assert read_csv(f"time,open,high,low,close\n2025-01-06 09:30,{ROW}\n").volume is None


def test_symbols_are_read() -> None:
    bars = read_csv(f"time,open,high,low,close,symbol\n2025-01-06 09:30,{ROW}, NQH5 \n")
    assert bars.symbol is not None
    assert bars.symbol.tolist() == ["NQH5"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("time,open,high,low\n2025-01-06,1,2,3\n", "no column for close"),
        ("a,b\n1,2\n", "no column for time"),
        ("time,open,high,low,close\nx,1,2,3,4\n", "no row could be read"),
        (
            f"time,open,high,low,close\n2025-01-06T09:30Z,{ROW}\n2025-01-06T09:31,{ROW}\n",
            "some rows give a UTC offset",
        ),
    ],
)
def test_files_that_are_refused(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        read_csv(text)


def test_an_unreadable_offset_column_counts_as_none() -> None:
    bars = read_csv(f"time,utc,open,high,low,close\n2025-01-06 09:30,local,{ROW}\n")
    assert bars.offset is None


def test_bars_are_checked_when_built() -> None:
    one = np.array([1.0])
    time = np.array(["2025-01-06T09:30:00"], dtype="datetime64[s]")
    with pytest.raises(ValueError, match="no bars"):
        Bars(time=time[:0], open=one[:0], high=one[:0], low=one[:0], close=one[:0])
    with pytest.raises(ValueError, match="volume has 2 values for 1 bars"):
        Bars(time=time, open=one, high=one, low=one, close=one, volume=np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="missing"):
        Bars(time=np.array(["NaT"], dtype="datetime64[s]"), open=one, high=one, low=one, close=one)
    with pytest.raises(ValueError, match="two bars"):
        check(Bars(time=time, open=one, high=one, low=one, close=one))


def test_a_file_survives_the_round_trip(tmp_path) -> None:
    b = take(YEAR, np.arange(4000))
    lines = ["time,open,high,low,close,volume"]
    lines += [
        f"{t}Z,{o},{h},{lo},{c},{v}"
        for t, o, h, lo, c, v in zip(b.time, b.open, b.high, b.low, b.close, b.volume, strict=True)
    ]
    path = tmp_path / "bars.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    back = read_csv(path)
    for c in ("time", *THREE, "volume"):
        np.testing.assert_array_equal(getattr(back, c), getattr(b, c))


# --- the report and the command line --------------------------------------------------------


def test_the_report_reads_and_sorts_worst_first() -> None:
    bars = high_too_low(replace(BASE, symbol=np.where(np.arange(len(BASE)) < 99, "A", "B")), [50])
    bars = zero_volume(bars, np.array([70]))
    report = check(bars)
    assert [f.severity for f in report.findings] == ["error", "warning", "note"]
    text = str(report)
    assert "ERROR" in text
    assert "one every 1 min" in text
    assert "1 bar whose high" in text
    with pytest.raises(KeyError):
        report["nothing"]
    assert "Nothing found" in str(check(BASE))


def test_command_line(tmp_path, capsys) -> None:
    good = tmp_path / "good.csv"
    good.write_text(
        "time,open,high,low,close\n2025-01-06T14:30Z,10,12,9,11\n2025-01-06T14:31Z,11,12,9,11\n",
        encoding="utf-8",
    )
    bad = tmp_path / "bad.csv"
    bad.write_text(good.read_text(encoding="utf-8").replace("11,12,9,11", "11,10,9,11"), "utf-8")
    assert main([str(good)]) == 0
    assert "2 bars" in capsys.readouterr().out
    assert main([str(bad), "--tick", "1"]) == 1
    assert "Tick: 1" in capsys.readouterr().out
    assert main([str(tmp_path / "none.csv")]) == 2
    assert main([str(good), "--tick", "-1"]) == 2
    assert "barcheck: " in capsys.readouterr().err


def test_the_zone_names_used_here_exist() -> None:
    assert str(ZoneInfo("America/Chicago")) == "America/Chicago"
    assert barcheck.__version__ == "0.0.1"


def test_calendar_spreads_are_named_and_may_be_negative() -> None:
    # A raw futures download: two contracts and the spread between them, all at once.
    n = 3000
    b = take(BASE, np.arange(n))
    third = np.arange(n) % 3
    spread = (b.close - b.close.mean()) * 0.01 - 0.35
    columns = {
        c: np.where(third == 2, np.round(spread / 0.05) * 0.05, getattr(b, c) + 100 * third)
        for c in ("open", "high", "low", "close")
    }
    columns["high"] = np.maximum.reduce([columns[c] for c in ("open", "high", "low", "close")])
    columns["low"] = np.minimum.reduce([columns[c] for c in ("open", "high", "low", "close")])
    rows = np.repeat(np.arange(n // 3), 3)
    bars = replace(
        b,
        time=b.time[rows],
        offset=None if b.offset is None else b.offset[rows],
        symbol=np.array(["NQH5", "NQM5", "NQH5-NQM5"])[third],
        **columns,
    )
    report = check(bars)
    assert "2 contracts and 1 calendar spread are mixed" in report["mixed_contracts"].message
    assert "price_not_positive" not in report
    assert "off_tick" not in report
    assert report.tick == 0.25


@pytest.mark.parametrize(
    ("zone", "day"), [("America/New_York", "2025-11-02"), ("Europe/London", "2025-10-26")]
)
def test_the_hour_repeated_when_clocks_go_back(zone: str, day: str) -> None:
    # A market open every minute of the day, stamped on a local clock.
    start = np.datetime64(f"{day}T00:00:00") - np.timedelta64(3, "D")
    utc = start + np.arange(6 * 1440) * np.timedelta64(60, "s")
    p = 100 + np.cumsum(np.sin(np.arange(len(utc)))) * 0.25
    p = np.round(p * 4) / 4
    bars = stamped(Bars(time=utc, open=p, high=p + 0.25, low=p - 0.25, close=p), zone)
    report = check(bars)
    found = report["clock_repeat"]
    assert found.count == 60
    assert "duplicate" not in report
    assert {str(bars.time[i])[:13] for i in found.rows} == {f"{day}T01"}


def test_a_repeat_outside_that_hour_is_still_a_duplicate() -> None:
    again = np.sort(np.concatenate((np.arange(len(BASE)), [40])))
    assert "duplicate" in check(stamped(take(BASE, again), "America/New_York"))


def test_the_report_as_plain_data(tmp_path, capsys) -> None:
    data = check(high_too_low(BASE, np.array([7]))).as_dict()
    assert json.loads(json.dumps(data)) == data
    assert data["findings"][0]["code"] == "impossible_bar"
    assert data["findings"][0]["rows"] == [7]
    assert (data["ok"], data["spacing_seconds"], data["tick"]) == (False, 60, 0.25)
    path = tmp_path / "bars.csv"
    path.write_text(
        "time,open,high,low,close\n2025-01-06T14:30Z,10,12,9,11\n2025-01-06T14:31Z,11,12,9,11\n",
        "utf-8",
    )
    assert main([str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["bars"] == 2


def test_a_file_of_spreads_alone() -> None:
    # Prices around zero in steps of 0.05, all one spread: its own steps set the tick.
    rng = np.random.default_rng(9)
    p = np.round(np.cumsum(rng.integers(-2, 3, 400)) * 0.05 - 1, 2)
    time = np.datetime64("2025-01-06T00:00:00") + np.arange(400) * np.timedelta64(60, "s")
    bars = Bars(time=time, open=p, high=p, low=p, close=p, symbol=np.full(400, "NQH5-NQM5"))
    report = check(bars)
    assert report.tick == 0.05
    assert "price_not_positive" not in report


def test_a_reader_that_stops_early(tmp_path, monkeypatch) -> None:
    path = tmp_path / "bars.csv"
    rows = [
        "time,open,high,low,close",
        "2025-01-06T14:30Z,10,12,9,11",
        "2025-01-06T14:31Z,11,12,9,11",
    ]
    path.write_text("\n".join(rows), "utf-8")

    def closed(*args, **kwargs):
        raise BrokenPipeError

    monkeypatch.setattr("builtins.print", closed)
    with (tmp_path / "err.txt").open("w", encoding="utf-8") as err:
        monkeypatch.setattr("sys.stderr", err)
        assert main([str(path)]) == 0
