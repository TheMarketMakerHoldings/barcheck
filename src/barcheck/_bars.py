"""The bars themselves: a checked container, and a reader for the CSV files platforms export."""

import csv
import datetime as dt
import io
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Times = NDArray[np.datetime64]

__all__ = ["Bars", "read_csv"]


@dataclass(frozen=True)
class Bars:
    """OHLC bars in file order, one entry per row.

    Attributes
    ----------
    time
        The stamp as written in the file, to the second, with no time zone applied.
    open, high, low, close
        Prices.
    offset
        Minutes the stamp is ahead of UTC (New York in winter is -300). None if the file does
        not say, which is the common case and the reason :func:`barcheck.infer_clock` exists.
    volume, symbol
        None if the file has no such column.
    skipped
        Rows of the file that could not be read as a bar, as 1-based line numbers.

    """

    time: Times
    open: Floats
    high: Floats
    low: Floats
    close: Floats
    offset: Ints | None = None
    volume: Floats | None = None
    symbol: NDArray[np.str_] | None = None
    skipped: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        n = len(self.time)
        if n == 0:
            msg = "no bars"
            raise ValueError(msg)
        for name in ("open", "high", "low", "close", "offset", "volume", "symbol"):
            a = getattr(self, name)
            if a is not None and len(a) != n:
                msg = f"{name} has {len(a)} values for {n} bars"
                raise ValueError(msg)
        if np.isnat(self.time).any():
            msg = "time holds missing values"
            raise ValueError(msg)

    def __len__(self) -> int:
        return len(self.time)

    @property
    def utc(self) -> Times | None:
        """The stamps in UTC, or None when the file gives no offset."""
        if self.offset is None:
            return None
        utc: Times = self.time - self.offset.astype("timedelta64[m]")
        return utc


_NAMES = {
    "time": ("time", "datetime", "timestamp", "date", "ts_event", "date time", "bar time"),
    "clock": ("time", "time of day"),
    "offset": ("utc", "utc offset", "gmt offset"),
    "open": ("open", "o"),
    "high": ("high", "h"),
    "low": ("low", "l"),
    "close": ("close", "c", "last", "close price"),
    "volume": ("volume", "vol", "v", "volume(from bar)"),
    "symbol": ("symbol", "contract", "ticker"),
}
_OFFSET = re.compile(r"^([+-])(\d{1,2}):?(\d{2})?$")
_ISO = re.compile(
    r"^(\d{4})-(\d\d)-(\d\d)[T ](\d\d):(\d\d)(?::(\d\d)(?:\.\d+)?)?\s*(Z|[+-]\d\d:?\d\d)?$"
)
_US = re.compile(
    r"^(\d{1,2})/(\d{1,2})/(\d{4})[ T]+(\d{1,2}):(\d\d)(?::(\d\d))?(?:\.\d+)?\s*([AaPp][Mm])?$"
)
_EPOCH = re.compile(r"^\d{10}(?:\d{3}|\d{6}|\d{9})?$")


def _offset_minutes(text: str) -> int | None:
    text = text.strip()
    if text in ("Z", "0", "UTC"):
        return 0
    m = _OFFSET.match(text)
    if not m:
        return None
    minutes = int(m[2]) * 60 + int(m[3] or 0)
    return -minutes if m[1] == "-" else minutes


def _stamp(text: str) -> tuple[dt.datetime, int | None]:
    """Read one time. The second value is its offset from UTC in minutes, if written."""
    text = text.strip()
    if m := _ISO.match(text):
        zone = None if m[7] is None else _offset_minutes(m[7])
        return dt.datetime(*(int(m[i] or 0) for i in range(1, 7))), zone  # type: ignore[arg-type]
    if m := _US.match(text):
        hour = int(m[4])
        if m[7]:
            if not 1 <= hour <= 12:
                msg = f"{text!r} is not a 12-hour time"
                raise ValueError(msg)
            hour = hour % 12 + (12 if m[7].lower() == "pm" else 0)
        stamp = dt.datetime(int(m[3]), int(m[1]), int(m[2]), hour, int(m[5]), int(m[6] or 0))
        return stamp, None
    if _EPOCH.match(text):
        seconds = int(text[:10])
        return dt.datetime(1970, 1, 1) + dt.timedelta(seconds=seconds), 0
    msg = f"{text!r} is not a time this reader knows"
    raise ValueError(msg)


def _find(header: Sequence[str], field: str, taken: set[int]) -> int | None:
    for name in _NAMES[field]:
        for i, h in enumerate(header):
            if h == name and i not in taken:
                return i
    return None


def _columns(header: Sequence[str]) -> dict[str, int]:
    found: dict[str, int] = {}
    taken: set[int] = set()
    if "date" in header and "time" in header:
        found["time"], found["clock"] = header.index("date"), header.index("time")
        taken |= {found["time"], found["clock"]}
    for field in ("time", "offset", "open", "high", "low", "close", "symbol"):
        if field in found:
            continue
        i = _find(header, field, taken)
        if i is not None:
            found[field] = i
            taken.add(i)
    missing = [f for f in ("time", "open", "high", "low", "close") if f not in found]
    if missing:
        msg = f"no column for {', '.join(missing)} in: {', '.join(header)}"
        raise ValueError(msg)
    return found


def read_csv(source: str | Path) -> Bars:
    """Read a bar file, or the text of one, as it stands: nothing is sorted, filled or dropped.

    A row whose time or price cannot be read is left out and listed in ``Bars.skipped``, never
    silently. Dates written with slashes are read month first.

    Parameters
    ----------
    source
        A path, or the file's text if it holds a line break.

    """
    if isinstance(source, str) and "\n" in source:
        text = source
    else:
        text = Path(source).read_text(encoding="utf-8-sig")
    text = text.removeprefix(chr(0xFEFF))
    first = text.split("\n", 1)[0]
    delimiter = max((",", ";", "\t"), key=first.count)
    rows = csv.reader(io.StringIO(text), delimiter=delimiter)
    header = [h.strip().lower() for h in next(rows)]
    at = _columns(header)
    # Some platforms write two volume columns and fill only one; the fuller one is used.
    volume_at = [i for i, h in enumerate(header) if h in _NAMES["volume"]]
    times: list[dt.datetime] = []
    offsets: list[int | None] = []
    prices: list[tuple[float, float, float, float]] = []
    volumes: list[list[float]] = []
    symbols: list[str] = []
    skipped: list[int] = []
    for line, row in enumerate(rows, start=2):
        if not any(c.strip() for c in row):
            continue
        try:
            raw = row[at["time"]]
            if "clock" in at:
                raw = f"{raw.strip()} {row[at['clock']].strip()}"
            stamp, zone = _stamp(raw)
            if zone is None and "offset" in at:
                zone = _offset_minutes(row[at["offset"]])
            price = (
                float(row[at["open"]]),
                float(row[at["high"]]),
                float(row[at["low"]]),
                float(row[at["close"]]),
            )
            volume = [float(row[i]) for i in volume_at]
            symbol = row[at["symbol"]].strip() if "symbol" in at else ""
        except (ValueError, IndexError):
            skipped.append(line)
            continue
        times.append(stamp)
        offsets.append(zone)
        prices.append(price)
        volumes.append(volume)
        symbols.append(symbol)
    if not times:
        msg = "no row could be read as a bar"
        raise ValueError(msg)
    p = np.array(prices, dtype=np.float64)
    known = [z for z in offsets if z is not None]
    if known and len(known) < len(offsets):
        msg = "some rows give a UTC offset and some do not"
        raise ValueError(msg)
    v = np.array(volumes, dtype=np.float64)
    return Bars(
        time=np.array(times, dtype="datetime64[s]"),
        open=p[:, 0],
        high=p[:, 1],
        low=p[:, 2],
        close=p[:, 3],
        offset=np.array(known, dtype=np.int64) if known else None,
        volume=v[:, int(np.argmax((v != 0).sum(axis=0)))] if volume_at else None,
        symbol=np.array(symbols, dtype=np.str_) if "symbol" in at else None,
        skipped=tuple(skipped),
    )
