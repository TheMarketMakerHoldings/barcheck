"""Work out which clock a file is written in.

A bar file without a time zone is the most common silent fault: "9:30" on a file in Chicago time
is an hour after the US stock market opens. The market itself gives the clock away. Trading jumps
at 9:30 New York every day, so the stamp at which activity jumps says how far the file's clock is
from New York's, and comparing summer with winter says whether it follows daylight saving.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from barcheck._bars import Bars, Floats, Ints, Times

__all__ = ["Clock", "Opening", "infer_clock", "newyork_offset", "opening_time"]

DAY = 86_400
OPEN_NEW_YORK = 570
_STEP = 30
_WINDOW = 15
_MIN_DAYS = 10
_AGREEMENT = 0.5


def _sunday(year_starts: Times, month: int, nth: int) -> Ints:
    """Days from 1970 to the nth Sunday of a month, for each year."""
    first = (year_starts + np.timedelta64(month - 1, "M")).astype("datetime64[D]").astype(np.int64)
    weekday = (first + 3) % 7  # Monday is 0; 1970-01-01 was a Thursday
    out: Ints = first + (6 - weekday) % 7 + 7 * (nth - 1)
    return out


def newyork_offset(utc: Times) -> Ints:
    """Minutes New York is ahead of UTC at each moment: -240 in summer, -300 in winter.

    The rule in force since 2007: summer time runs from 2:00 on the second Sunday of March to
    2:00 on the first Sunday of November.
    """
    if len(utc) and utc.min() < np.datetime64("2007-01-01"):
        msg = "the daylight-saving rule used here starts in 2007"
        raise ValueError(msg)
    seconds = utc.astype("datetime64[s]").astype(np.int64)
    years = utc.astype("datetime64[Y]").astype("datetime64[M]")
    start = _sunday(years, 3, 2) * DAY + 7 * 3600  # 2:00 EST
    end = _sunday(years, 11, 1) * DAY + 6 * 3600  # 2:00 EDT
    return np.where((seconds >= start) & (seconds < end), -240, -300).astype(np.int64)


@dataclass(frozen=True)
class Opening:
    """The time of day at which activity jumps most.

    Attributes
    ----------
    minute
        Minutes after midnight on the clock that was passed in.
    agreement
        Share of days on which that same half hour had the biggest jump.
    days
        Days it was measured on.

    """

    minute: int
    agreement: float
    days: int


def opening_time(clock: Times, activity: Floats) -> Opening | None:
    """Find the half hour at which activity jumps most, day after day.

    For each day and each half hour, take the activity in the 15 minutes after it less the 15
    minutes before it, as a share of that day's activity. The half hour with the largest median
    over days is the open. Windows the market is closed for on most days are left out, so a
    session reopening after a break is not mistaken for the jump.

    Returns None when there are fewer than 10 days, or unless most days agree: an
    uncertain clock is reported as unknown, not guessed.
    """
    seconds = clock.astype("datetime64[s]").astype(np.int64)
    dates, day = np.unique(seconds // DAY, return_inverse=True)
    quarter = (seconds % DAY) // (_WINDOW * 60)
    total = np.zeros((len(dates), DAY // (_WINDOW * 60)))
    seen = np.zeros_like(total)
    np.add.at(total, (day, quarter), activity)
    np.add.at(seen, (day, quarter), 1.0)
    whole = total.sum(axis=1)
    weekday = (dates + 3) % 7 < 5
    use = weekday & (whole > 0)
    if use.sum() < _MIN_DAYS:
        return None
    total, seen, whole = total[use], seen[use], whole[use]
    candidates = np.arange(_STEP // _WINDOW, total.shape[1], _STEP // _WINDOW)
    both = (seen[:, candidates] > 0) & (seen[:, candidates - 1] > 0)
    candidates = candidates[both.mean(axis=0) > 0.5]
    if len(candidates) == 0:
        return None
    jump = (total[:, candidates] - total[:, candidates - 1]) / whole[:, None]
    best = int(np.argmax(np.median(jump, axis=0)))
    agreement = float(np.mean(np.argmax(jump, axis=1) == best))
    if agreement <= _AGREEMENT:
        return None
    return Opening(int(candidates[best]) * _WINDOW, agreement, len(total))


@dataclass(frozen=True)
class Clock:
    """What a file's clock appears to be.

    Attributes
    ----------
    name
        In words, for a reader: "New York time", "UTC", "unknown".
    summer, winter
        Minutes the file's clock is ahead of UTC while New York is on summer and winter time.
        None when that half of the year could not be measured.
    opening
        The jump the answer rests on (the summer one if both were measured).
    claim_wrong
        True when the file states its UTC offset and the market disagrees with it.

    """

    name: str
    summer: int | None
    winter: int | None
    opening: Opening | None
    claim_wrong: bool = False

    @property
    def is_new_york(self) -> bool:
        """True when every season measured agrees with New York, and at least one was."""
        measured = {(self.summer, -240), (self.winter, -300)}
        return (
            self.name != "unknown"
            and all(a in (None, b) for a, b in measured)
            and (self.summer is not None or self.winter is not None)
        )


_FOLLOWS = {
    0: "New York time",
    -60: "Chicago time",
    -120: "Denver time",
    -180: "Los Angeles time",
}


def _follows(ahead: int) -> str:
    """Name a clock that stays the same number of minutes ahead of New York's."""
    if ahead in _FOLLOWS:
        return _FOLLOWS[ahead]
    side = "ahead of" if ahead > 0 else "behind"
    return f"a clock {abs(ahead) / 60:g} hours {side} New York, changing with it"


def _utc_name(minutes: int) -> str:
    if minutes == 0:
        return "UTC"
    sign = "+" if minutes > 0 else "-"
    hours, rest = divmod(abs(minutes), 60)
    return f"UTC{sign}{hours}" + (f":{rest:02d}" if rest else "") + " all year"


def _ahead(minutes: int) -> int:
    """Bring a difference between two clocks into the range -12 hours to +12 hours."""
    return (minutes + 720) % 1440 - 720


def _name(summer: int | None, winter: int | None) -> str:
    if summer is not None and winter is not None:
        if summer == winter:
            return _utc_name(summer)
        if summer + 240 == winter + 300:
            return _follows(summer + 240)
        return "a clock that changes with the seasons, but not with New York"
    for offset, base in ((summer, -240), (winter, -300)):
        if offset is not None:
            both = f"{_follows(offset - base)} or {_utc_name(offset)}"
            return f"{both} (the file covers one season, so it can't say which)"
    return "unknown"


def infer_clock(bars: Bars, open_minute: int = OPEN_NEW_YORK) -> Clock:
    """Work out which clock a file is written in from when its market opens.

    Parameters
    ----------
    bars
        The bars, in any clock. Volume is used if present, otherwise the size of each bar.
    open_minute
        When the market's daily jump happens, in minutes after midnight New York. The default is
        9:30, right for US stocks and index futures and **wrong** for markets that wake up at
        another time.

    """
    activity: NDArray[np.float64]
    if bars.volume is not None and float(np.nansum(bars.volume)) > 0:
        activity = np.nan_to_num(bars.volume)
    else:
        activity = np.nan_to_num(bars.high - bars.low)
    utc = bars.utc
    if utc is not None:
        new_york = utc + newyork_offset(utc).astype("timedelta64[m]")
        opening = opening_time(new_york, activity)
        if opening is None:
            return Clock("unknown", None, None, None)
        wrong = opening.minute != open_minute
        return Clock("as stated in the file", None, None, opening, claim_wrong=wrong)
    # No offset: read the same stamps as if they were New York's, only to split the seasons.
    # The answer is off by the clock's own error, hours at most, around the two changes a year.
    daylight = newyork_offset(bars.time) == -240
    found: list[Opening | None] = []
    offsets: list[int | None] = []
    for mask, base in ((daylight, -240), (~daylight, -300)):
        opening = opening_time(bars.time[mask], activity[mask])
        found.append(opening)
        offsets.append(None if opening is None else _ahead(opening.minute - open_minute + base))
    return Clock(_name(offsets[0], offsets[1]), offsets[0], offsets[1], found[0] or found[1])
