r"""Find out whether a price file can be trusted.

``barcheck`` reads a file of OHLC bars and reports the faults that change a backtest without
saying anything: a clock in the wrong time zone, missing bars, contracts mixed together, bad
ticks, frozen prices.

>>> from barcheck import check, read_csv
>>> text = "time,open,high,low,close\n2026-01-05 09:30,10,11,9,10\n2026-01-05 09:31,10,9,9,10"
>>> check(read_csv(text))["impossible_bar"].rows
(1,)
"""

from barcheck._bars import Bars, read_csv
from barcheck._checks import Finding, Report, check
from barcheck._clock import Clock, Opening, infer_clock, newyork_offset, opening_time

__version__ = "0.0.1"

__all__ = [
    "Bars",
    "Clock",
    "Finding",
    "Opening",
    "Report",
    "check",
    "infer_clock",
    "newyork_offset",
    "opening_time",
    "read_csv",
]
