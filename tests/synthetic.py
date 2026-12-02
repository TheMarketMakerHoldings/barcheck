"""Made-up bars with a known truth: every fault in them is one a test put there."""

import datetime as dt
from dataclasses import replace
from zoneinfo import ZoneInfo

import numpy as np

from barcheck import Bars

NEW_YORK = ZoneInfo("America/New_York")


def utc_minutes(start: str, days: int) -> np.ndarray:
    """Every minute a futures session is open: 18:00 to 17:00 New York, Sunday to Friday."""
    out = []
    for k in range(days):
        date = dt.date.fromisoformat(start) + dt.timedelta(days=k)
        hours = {6: [(1080, 1440)], 4: [(0, 1020)], 5: []}.get(
            date.weekday(), [(0, 1020), (1080, 1440)]
        )
        midnight = dt.datetime.combine(date, dt.time(), NEW_YORK)
        for a, b in hours:
            at = (midnight + dt.timedelta(minutes=a)).replace(fold=0)
            first = np.datetime64(at.astimezone(dt.UTC).replace(tzinfo=None), "m")
            out.append(first + np.arange(b - a))
    return np.concatenate(out).astype("datetime64[s]")


def new_york_minute(utc: np.ndarray) -> np.ndarray:
    """Minutes after midnight in New York, by the time zone database."""
    hour = utc.astype("datetime64[h]")
    unique, back = np.unique(hour, return_inverse=True)
    offset = np.array(
        [
            int(
                h.item().replace(tzinfo=dt.UTC).astimezone(NEW_YORK).utcoffset().total_seconds()
                // 60
            )
            for h in unique
        ]
    )[back]
    return ((utc.astype("datetime64[m]").astype(np.int64) + offset) % 1440).astype(np.int64)


def clean(start: str = "2025-01-05", days: int = 90, seed: int = 0, tick: float = 0.25) -> Bars:
    """Bars with nothing wrong, stamped in UTC and saying so. Trading jumps at 9:30 New York."""
    rng = np.random.default_rng(seed)
    utc = utc_minutes(start, days)
    minute = new_york_minute(utc)
    level = np.where((minute >= 570) & (minute < 960), 12.0, 2.0)
    level = np.where((minute >= 570) & (minute < 600), 25.0, level)
    n = len(utc)
    volume = rng.poisson(level * 20) + 1.0
    step = np.rint(rng.standard_t(5, (n, 4)) * np.sqrt(level)[:, None])
    path = np.cumsum(step.ravel()).reshape(n, 4) + 80_000
    open_ = np.concatenate(([80_000.0], path[:-1, -1]))
    ticks = np.column_stack((open_, path))
    p = ticks * tick
    return Bars(
        time=utc,
        open=p[:, 0],
        high=p.max(axis=1),
        low=p.min(axis=1),
        close=p[:, -1],
        offset=np.zeros(n, dtype=np.int64),
        volume=volume,
    )


def stamped(bars: Bars, zone: str | int) -> Bars:
    """The same bars in another clock, without saying which. An int is minutes ahead of UTC."""
    if isinstance(zone, int):
        return replace(bars, time=bars.time + np.timedelta64(zone, "m"), offset=None)
    z = ZoneInfo(zone)
    hour = bars.time.astype("datetime64[h]")
    unique, back = np.unique(hour, return_inverse=True)
    offset = np.array(
        [
            int(h.item().replace(tzinfo=dt.UTC).astimezone(z).utcoffset().total_seconds() // 60)
            for h in unique
        ]
    )[back]
    return replace(bars, time=bars.time + offset.astype("timedelta64[m]"), offset=None)


def take(bars: Bars, keep: np.ndarray) -> Bars:
    """Keep some rows, in the order given."""
    return Bars(
        time=bars.time[keep],
        open=bars.open[keep],
        high=bars.high[keep],
        low=bars.low[keep],
        close=bars.close[keep],
        offset=None if bars.offset is None else bars.offset[keep],
        volume=None if bars.volume is None else bars.volume[keep],
        symbol=None if bars.symbol is None else bars.symbol[keep],
    )
