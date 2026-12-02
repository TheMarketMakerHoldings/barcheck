"""The checks. Each one looks for a single fault and says which rows have it."""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from barcheck._bars import Bars, Floats, Ints
from barcheck._clock import DAY, OPEN_NEW_YORK, Clock, _sunday, infer_clock, newyork_offset

__all__ = ["Finding", "Report", "check"]

Severity = Literal["error", "warning", "note"]
Bools = NDArray[np.bool_]

_SPIKE = 20.0
_BLOCK = 60
_STALE_RUN = 30
_USUAL = 0.95
_CERTAIN = 0.995
_MIN_SAME_WEEKDAY = 8
_SHORT_DAY = 0.2
_BUSY = 0.35
_OPEN = 0.5
_OUTAGE = 5
_NEAR = 15
_CLOSED = 1800
_TICK_SHARE = 0.999
_LADDER = tuple(sorted((m * 10.0**e for e in range(-6, 3) for m in (1, 2, 2.5, 5)), reverse=True))


@dataclass(frozen=True)
class Finding:
    """One fault.

    Attributes
    ----------
    code
        A stable name for the check, e.g. ``"duplicate"``.
    severity
        ``"error"``: the file is wrong. ``"warning"``: probably wrong, look. ``"note"``: normal
        in many files, but it changes results if not handled.
    count
        How many rows, gaps or contracts it concerns.
    message
        One sentence for a reader.
    rows
        Indices into the bars, all of them, in order. For a gap, the first bar after it.

    """

    code: str
    severity: Severity
    count: int
    message: str
    rows: tuple[int, ...] = ()


@dataclass(frozen=True)
class Report:
    """Everything :func:`check` found, the worst first."""

    bars: int
    first: np.datetime64
    last: np.datetime64
    spacing: int
    tick: float | None
    clock: Clock
    findings: tuple[Finding, ...] = ()
    not_checked: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """True when nothing is an error or a warning."""
        return all(f.severity == "note" for f in self.findings)

    def as_dict(self) -> dict[str, Any]:
        """Return the report as plain data, ready for ``json.dumps``."""
        return {
            "bars": self.bars,
            "first": str(self.first),
            "last": str(self.last),
            "spacing_seconds": self.spacing,
            "tick": self.tick,
            "clock": self.clock.name,
            "ok": self.ok,
            "findings": [
                {
                    "code": f.code,
                    "severity": f.severity,
                    "count": f.count,
                    "message": f.message,
                    "rows": list(f.rows),
                }
                for f in self.findings
            ],
            "not_checked": list(self.not_checked),
        }

    def __getitem__(self, code: str) -> Finding:
        for f in self.findings:
            if f.code == code:
                return f
        raise KeyError(code)

    def __contains__(self, code: object) -> bool:
        return any(f.code == code for f in self.findings)

    def __str__(self) -> str:
        every = f"{self.spacing // 60} min" if self.spacing % 60 == 0 else f"{self.spacing} s"
        lines = [
            f"{self.bars:,} bars, one every {every}, {self.first} to {self.last}",
            f"Clock: {self.clock.name}" + (f"   Tick: {self.tick:g}" if self.tick else ""),
        ]
        if self.ok:
            lines.append("Nothing found that should stop you using this file.")
        lines += [f"{f.severity.upper():8} {f.message}" for f in self.findings]
        lines += [f"NOT CHECKED: {what}." for what in self.not_checked]
        return "\n".join(lines)


def _rows(mask: Bools) -> tuple[int, ...]:
    return tuple(int(i) for i in np.flatnonzero(mask))


def _s(n: int, word: str) -> str:
    return f"{n:,} {word}" + ("" if n == 1 else "s")


def _groups(bars: Bars) -> Ints:
    """Give every symbol a number; one number for all if the file has no symbols."""
    if bars.symbol is None:
        return np.zeros(len(bars), dtype=np.int64)
    inverse: Ints = np.unique(bars.symbol, return_inverse=True)[1].astype(np.int64)
    return inverse


def _seconds(bars: Bars) -> Ints:
    """Each bar's time, in UTC where the file says, so a daylight-saving change is not a fault."""
    t = bars.utc
    out: Ints = (bars.time if t is None else t).astype("datetime64[s]").astype(np.int64)
    return out


def _spacing(bars: Bars) -> int:
    """Find the usual number of seconds between one bar and the next of the same symbol."""
    g, t = _groups(bars), _seconds(bars)
    order = np.lexsort((t, g))
    steps = np.diff(t[order])[np.diff(g[order]) == 0]
    steps = steps[steps > 0]
    if len(steps) == 0:
        msg = "at least two bars at different times are needed"
        raise ValueError(msg)
    values, counts = np.unique(steps, return_counts=True)
    return int(values[np.argmax(counts)])


_SPREAD = re.compile(r"^[A-Za-z0-9.]+-[A-Za-z0-9.]+$")


def _spreads(bars: Bars) -> Bools:
    """Find calendar spreads such as NQH2-NQM2, whose price is a difference and may be negative."""
    if bars.symbol is None:
        return np.zeros(len(bars), dtype=bool)
    names, back = np.unique(bars.symbol, return_inverse=True)
    out: Bools = np.array([bool(_SPREAD.match(str(s))) for s in names], dtype=bool)[back]
    return out


def _prices(bars: Bars) -> Floats:
    return np.stack([bars.open, bars.high, bars.low, bars.close], axis=1)


def _unreadable(bars: Bars) -> list[Finding]:
    n = len(bars.skipped)
    if not n:
        return []
    shown = ", ".join(str(i) for i in bars.skipped[:5])
    msg = f"{_s(n, 'row')} of the file could not be read and {'is' if n == 1 else 'are'} left out"
    return [Finding("unreadable", "error", n, f"{msg}: line {shown}{' ...' if n > 5 else ''}.")]


def _bad_price(bars: Bars) -> list[Finding]:
    p = _prices(bars)
    out = []
    missing = np.asarray(~np.isfinite(p).all(axis=1), dtype=np.bool_)
    if missing.any():
        n = int(missing.sum())
        out.append(
            Finding("missing_price", "error", n, f"{_s(n, 'bar')} with no price.", _rows(missing))
        )
    low = np.isfinite(p).all(axis=1) & (p <= 0).any(axis=1) & ~_spreads(bars)
    if low.any():
        n = int(low.sum())
        msg = f"{_s(n, 'bar')} with a price of zero or less, which few markets ever trade at."
        out.append(Finding("price_not_positive", "warning", n, msg, _rows(low)))
    return out


def _impossible(bars: Bars) -> list[Finding]:
    top = np.maximum(bars.open, bars.close)
    bottom = np.minimum(bars.open, bars.close)
    bad = (bars.high < top) | (bars.low > bottom)
    if not bad.any():
        return []
    n = int(bad.sum())
    msg = f"{_s(n, 'bar')} whose high is not the highest price or whose low is not the lowest."
    return [Finding("impossible_bar", "error", n, msg, _rows(bad))]


def _volume(bars: Bars) -> list[Finding]:
    if bars.volume is None:
        return []
    out = []
    bad = ~(bars.volume >= 0)
    if bad.any():
        n = int(bad.sum())
        msg = f"{_s(n, 'bar')} with a missing or negative volume."
        out.append(Finding("bad_volume", "error", n, msg, _rows(bad)))
    none = bars.volume == 0
    if none.any() and not none.all():
        n = int(none.sum())
        msg = f"{_s(n, 'bar')} with no volume: filled in, not traded, so no fill there is real."
        out.append(Finding("no_volume", "warning", n, msg, _rows(none)))
    return out


def _order(bars: Bars) -> list[Finding]:
    d = np.diff(_seconds(bars))
    back = d < 0
    if not back.any():
        return []
    if (d <= 0).all():
        msg = "The file runs newest first. Reverse it before testing on it."
        return [Finding("newest_first", "warning", len(bars), msg)]
    n = int(back.sum())
    rows = tuple(int(i) + 1 for i in np.flatnonzero(back))
    msg = f"Time goes backward {_s(n, 'time')}, so a test run in file order sees the future."
    return [Finding("out_of_order", "error", n, msg, rows)]


def _fall_back(time: NDArray[np.datetime64]) -> Bools:
    """Find stamps in the repeated hour of autumn: 1:00 to 2:00 on the US or European change day."""
    day = time.astype("datetime64[D]")
    years = time.astype("datetime64[Y]").astype("datetime64[M]")
    minute = (time.astype("datetime64[m]") - day.astype("datetime64[m]")).astype(np.int64)
    us = _sunday(years, 11, 1)
    # The last Sunday of October: the first of November, less a week, moved back to a Sunday.
    october = _sunday(years, 11, 1) - 7
    hit: Bools = (
        (minute >= 60)
        & (minute < 120)
        & ((day.astype(np.int64) == us) | (day.astype(np.int64) == october))
    )
    return hit


def _duplicates(bars: Bars) -> list[Finding]:
    g, t = _groups(bars), _seconds(bars)
    order = np.lexsort((np.arange(len(bars)), t, g))
    same = (np.diff(g[order]) == 0) & (np.diff(t[order]) == 0)
    if not same.any():
        return []
    repeat = np.sort(order[1:][same])
    if bars.utc is None and _fall_back(bars.time[repeat]).all():
        n = len(repeat)
        msg = (
            f"{_s(n, 'bar')} repeat a time in the hour the clocks go back: the file is on a local "
            "clock with daylight saving, so one hour of each autumn is in it twice. UTC has no "
            "such hour."
        )
        return [Finding("clock_repeat", "warning", n, msg, tuple(int(i) for i in repeat))]
    p = _prices(bars)[order]
    agrees = (p[1:] == p[:-1]).all(axis=1)
    n, differ = len(repeat), int((same & ~agrees).sum())
    msg = f"{_s(n, 'bar')} at a time the file already has"
    msg += f", {differ:,} with different prices." if differ else ", all with the same prices."
    rows = tuple(int(i) for i in repeat)
    return [Finding("duplicate", "error" if differ else "warning", n, msg, rows)]


def _contracts(bars: Bars) -> list[Finding]:
    if bars.symbol is None:
        return []
    names, g = np.unique(bars.symbol, return_inverse=True)
    if len(names) == 1:
        return []
    t = _seconds(bars)
    order = np.lexsort((g, t))
    clash = (np.diff(t[order]) == 0) & (np.diff(g[order]) != 0)
    if clash.any():
        at = np.unique(t[order][1:][clash])
        n = len(at)
        spreads = sum(bool(_SPREAD.match(str(s))) for s in names)
        what = _s(len(names) - spreads, "contract")
        if spreads:
            what += f" and {_s(spreads, 'calendar spread')}"
        msg = (
            f"{what} are mixed: {_s(n, 'time')} with more than one. A test on the file as it "
            "stands jumps between them."
        )
        return [Finding("mixed_contracts", "error", n, msg, _rows(np.isin(t, at)))]
    change = np.flatnonzero(np.diff(g[order]) != 0)
    jump = bars.open[order][change + 1] - bars.close[order][change]
    rows = tuple(int(i) for i in order[change + 1])
    worst = float(np.abs(jump).max())
    msg = (
        f"{len(names)} contracts one after another, changing {_s(len(change), 'time')}. Price "
        f"jumps by up to {worst:g} at a change, which is no profit or loss to anyone."
    )
    return [Finding("contract_change", "note", len(change), msg, rows)]


def _infer_tick(p: Floats) -> float | None:
    flat = p[np.isfinite(p)]
    if len(flat) < 100:
        return None
    for tick in _LADDER:
        if np.mean(_on_tick(flat, tick)) >= _TICK_SHARE:
            return float(tick)
    return None


def _on_tick(p: Floats, tick: float) -> Bools:
    # A price is stored to about 16 digits, so the division is off by a few parts in 10^16.
    multiple = p / tick
    slack = 1e-6 + 4 * np.finfo(np.float64).eps * np.abs(multiple)
    out: Bools = np.abs(multiple - np.rint(multiple)) < slack
    return out


def _off_tick(bars: Bars, tick: float | None) -> tuple[float | None, list[Finding]]:
    p = _prices(bars)
    outright = ~_spreads(bars)
    if outright.any():  # a spread can trade in finer steps than its legs
        p = np.where(outright[:, None], p, np.nan)
    given = tick is not None
    if tick is None:
        tick = _infer_tick(p[outright] if outright.any() else p)
    if tick is None:
        return None, []
    bad = np.asarray((np.isfinite(p) & ~_on_tick(p, tick)).any(axis=1), dtype=np.bool_)
    if not bad.any():
        return tick, []
    n = int(bad.sum())
    msg = f"{_s(n, 'bar')} with a price that is not a multiple of {tick:g}"
    msg += "." if given else ", as nearly every other price is."
    return tick, [Finding("off_tick", "warning", n, msg, _rows(bad))]


def _spikes(bars: Bars, spacing: int, tick: float | None) -> list[Finding]:
    """Bars whose high or low stands far outside both neighbours, then comes straight back."""
    g, t = _groups(bars), _seconds(bars)
    order = np.lexsort((t, g))
    hi, lo, gs, ts = bars.high[order], bars.low[order], g[order], t[order]
    n = len(order)
    if n < 3:
        return []
    # The usual size counts the move from the bar before, so thin bars holding one price each
    # do not make an ordinary move look huge.
    before = np.concatenate((hi[:1], bars.close[order][:-1]))
    before = np.where(np.concatenate(([True], np.diff(gs) != 0)), hi, before)
    size = np.maximum(hi, before) - np.minimum(lo, before)
    starts = np.arange(0, n, _BLOCK)
    typical = np.array([np.nanmedian(size[s : s + _BLOCK]) for s in starts])[np.arange(n) // _BLOCK]
    typical = np.maximum(typical, tick or 0.0)
    joined = (np.diff(gs) == 0) & (np.diff(ts) == spacing)
    inner = joined[:-1] & joined[1:]
    up = hi[1:-1] - np.maximum(hi[:-2], hi[2:])
    down = np.minimum(lo[:-2], lo[2:]) - lo[1:-1]
    with np.errstate(invalid="ignore"):
        bad = inner & (typical[1:-1] > 0) & (np.maximum(up, down) > _SPIKE * typical[1:-1])
    if not bad.any():
        return []
    rows = tuple(int(i) for i in np.sort(order[1:-1][bad]))
    msg = (
        f"{_s(len(rows), 'bar')} more than {_SPIKE:g} times the usual bar's size beyond both "
        "neighbours, then straight back. Compare with another source before trusting them."
    )
    return [Finding("spike", "warning", len(rows), msg, rows)]


def _stale(bars: Bars, spacing: int) -> list[Finding]:
    """Long runs of bars that never move, as a feed that froze or a file that was filled in."""
    g, t = _groups(bars), _seconds(bars)
    order = np.lexsort((t, g))
    p = _prices(bars)[order]
    flat = (p == p[:, :1]).all(axis=1)
    joined = np.diff(g[order]) == 0
    joined &= np.diff(t[order]) == spacing
    joined &= flat[1:] & flat[:-1] & (p[1:, 0] == p[:-1, 0])
    edge = np.flatnonzero(np.diff(np.concatenate(([False], joined, [False])).astype(np.int8)))
    first, last = edge[::2], edge[1::2]
    long = last - first + 1 >= _STALE_RUN
    if not long.any():
        return []
    rows = tuple(int(i) for i in np.sort(order[first[long]]))
    bars_in = int((last - first + 1)[long].sum())
    msg = (
        f"{_s(len(rows), 'stretch').replace('stretchs', 'stretches')} of {_STALE_RUN} or more bars "
        f"at one single price ({bars_in:,} bars): a frozen feed, or gaps filled in."
    )
    return [Finding("stale", "warning", len(rows), msg, rows)]


@dataclass
class _Holes:
    """Bars that a usual day would have had, sorted by what their absence probably means."""

    lost: list[tuple[int, int]] = field(default_factory=list)
    quiet: int = 0
    closed: int = 0
    short: int = 0
    weekdays: int = 0


def _runs(mask: Bools) -> list[tuple[int, int]]:
    """List the stretches of True, each as its first index and the index after its last."""
    step = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    ends = np.flatnonzero(step == -1).tolist()
    return list(zip(np.flatnonzero(step == 1).tolist(), ends, strict=True))


def _around(share: Floats) -> Floats:
    """Average the share of days with a bar over the minutes around each time of day.

    Minutes when the market is shut are left out. With few days a thin minute can have a bar every
    time by luck; thirty of them together can't.
    """
    open_ = share >= _OPEN
    window = np.ones(2 * _NEAR + 1)
    total = np.convolve(share * open_, window, "same")
    out: Floats = total / np.maximum(np.convolve(open_.astype(np.float64), window, "same"), 1.0)
    return out


def _holes(bars: Bars, spacing: int) -> _Holes:
    utc = bars.utc
    local = bars.time if utc is None else utc + newyork_offset(utc).astype("timedelta64[m]")
    seconds = local.astype("datetime64[s]").astype(np.int64)
    dates, day = np.unique(seconds // DAY, return_inverse=True)
    slot = (seconds % DAY) // spacing
    slots = DAY // spacing
    present = np.zeros((len(dates), slots), dtype=bool)
    present[day, slot] = True
    first = np.full(present.shape, len(bars), dtype=np.int64)
    np.minimum.at(first, (day, slot), np.arange(len(bars)))
    size = np.zeros(slots)
    activity = bars.high - bars.low if bars.volume is None else bars.volume
    np.add.at(size, slot, np.nan_to_num(activity))
    size /= np.maximum(present.sum(axis=0), 1)
    # Busy means busy in the whole file: the busiest of a quiet Sunday evening is still quiet.
    often = present.sum(axis=0) >= _OPEN * present.sum(axis=0).max()
    busy = size >= np.quantile(size[often], 1 - _BUSY)
    weekday = (dates + 3) % 7
    inside = (dates > dates[0]) & (dates < dates[-1])
    out = _Holes()
    for w in range(7):
        days = np.flatnonzero((weekday == w) & inside)
        if len(days) < _MIN_SAME_WEEKDAY:
            continue
        out.weekdays += 1
        here = present[days]
        share = here.mean(axis=0)
        open_ = share >= _OPEN
        counts = here[:, open_].sum(axis=1)
        short = counts < (1 - _SHORT_DAY) * np.median(counts)
        out.short += int(short.sum())
        # A stretch of half an hour with nothing is the market shut, not bars lost, so it says
        # nothing about how often the market trades at that time when it is open.
        valid = np.ones_like(here)
        valid[short] = False
        for i in np.flatnonzero(~short):
            for a, b in _runs(open_ & ~here[i]):
                if (b - a) * spacing >= _CLOSED:
                    valid[i, a:b] = False
                    out.closed += 1
        have, judged = (here & valid).sum(axis=0), valid.sum(axis=0)
        for i in np.flatnonzero(~short):
            # A day is judged by the others only, or its own hole would hide itself.
            others = judged - valid[i]
            rest = np.where(
                others >= _MIN_SAME_WEEKDAY - 1,
                (have - (here[i] & valid[i])) / np.maximum(others, 1),
                0.0,
            )
            near = _around(rest)
            certain = busy & (near >= _CERTAIN)
            for a, b in _runs((rest >= _USUAL) & (near >= _USUAL) & ~here[i] & valid[i]):
                if b - a >= _OUTAGE or certain[a:b].any():
                    d = days[i]
                    later = first[d, b:][present[d, b:]]
                    row = later[0] if len(later) else first[d, :a][present[d, :a]][-1]
                    out.lost.append((int(row), b - a))
                else:
                    out.quiet += b - a
    return out


def _missing(bars: Bars, spacing: int) -> tuple[bool, list[Finding]]:
    """Bars absent at a time of the week when nearly every other week has one.

    Feeds leave out a bar when nobody trades, so absence alone proves nothing. A hole counts as
    missing data when it falls in the busiest third of the day, around minutes that have a bar on
    99.5% of days, or lasts 5 bars or more. A file that lost bars evenly at all times looks like a
    thin market and is not told apart from one. Holes
    of half an hour or longer are reported apart, as early closes and halts look like that.
    """
    if DAY % spacing:
        return False, []
    h = _holes(bars, spacing)
    out = []
    if h.lost:
        n = sum(k for _, k in h.lost)
        msg = (
            f"{_s(n, 'bar')} missing in {_s(len(h.lost), 'hole')}, when the market is busy or for "
            f"{_OUTAGE} bars or more, at times at least {_USUAL:.0%} of the same weekdays have one."
        )
        out.append(Finding("missing_bars", "warning", n, msg, tuple(sorted(r for r, _ in h.lost))))
    if h.quiet:
        msg = f"{_s(h.quiet, 'bar')} absent where gaps are common, as when nobody trades."
        out.append(Finding("quiet", "note", h.quiet, msg))
    if h.closed:
        msg = f"{_s(h.closed, 'hole')} of half an hour or more: early closes, halts or lost data."
        out.append(Finding("long_hole", "note", h.closed, msg))
    if h.short:
        msg = f"{_s(h.short, 'day')} with far fewer bars than usual: holidays, or a partial file."
        out.append(Finding("short_day", "note", h.short, msg))
    return h.weekdays > 0, out


def _clock(bars: Bars, clock: Clock) -> list[Finding]:
    if clock.claim_wrong and clock.opening is not None:
        h, m = divmod(clock.opening.minute, 60)
        msg = (
            f"The file's own UTC offsets put the daily jump in trading at {h}:{m:02d} New York "
            "time, not 9:30. The offsets look wrong, or this is not a US stock-market product."
        )
        return [Finding("clock_claim", "warning", 1, msg)]
    if bars.offset is not None or clock.is_new_york:
        return []
    if clock.name == "unknown":
        msg = "The file does not say what clock it uses, and its trading does not show it."
        return [Finding("clock_unknown", "warning", 1, msg)]
    msg = (
        f"The file does not say what clock it uses. Its trading fits {clock.name}. "
        "A rule written in New York time would run at the wrong time on it."
    )
    return [Finding("clock", "warning", 1, msg)]


_ORDER: dict[Severity, int] = {"error": 0, "warning": 1, "note": 2}


def check(bars: Bars, *, tick: float | None = None, open_minute: int = OPEN_NEW_YORK) -> Report:
    """Run every check.

    Parameters
    ----------
    bars
        From :func:`barcheck.read_csv`, or built from your own arrays.
    tick
        The market's price step, such as 0.25 for NQ. Inferred if not given.
    open_minute
        See :func:`barcheck.infer_clock`.

    """
    if tick is not None and not (np.isfinite(tick) and tick > 0):
        msg = f"tick must be a positive number, not {tick}"
        raise ValueError(msg)
    spacing = _spacing(bars)
    clock = infer_clock(bars, open_minute)
    simple: tuple[Callable[[Bars], list[Finding]], ...] = (
        _unreadable,
        _bad_price,
        _impossible,
        _volume,
        _order,
        _duplicates,
        _contracts,
    )
    findings = [f for run in simple for f in run(bars)]
    tick, off = _off_tick(bars, tick)
    findings += off
    findings += _spikes(bars, spacing, tick)
    findings += _stale(bars, spacing)
    judged, missing = _missing(bars, spacing)
    findings += missing
    not_checked = []
    if not judged:
        not_checked.append(f"missing bars (needs {_MIN_SAME_WEEKDAY + 1} or more weeks)")
    if clock.name == "unknown":
        not_checked.append("the clock (needs 10 or more trading days and a clear daily open)")
    if tick is None:
        not_checked.append("prices off the tick (pass the tick size)")
    findings += _clock(bars, clock)
    findings.sort(key=lambda f: _ORDER[f.severity])
    return Report(
        bars=len(bars),
        first=bars.time.min(),
        last=bars.time.max(),
        spacing=spacing,
        tick=tick,
        clock=clock,
        findings=tuple(findings),
        not_checked=tuple(not_checked),
    )
