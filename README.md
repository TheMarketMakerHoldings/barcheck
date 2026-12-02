# barcheck

**Can you trust this price file?**

A backtest is only as good as its bars, and a bad file says nothing. `barcheck` reads a file of
OHLC bars and reports the faults that change results: a clock in the wrong time zone, missing bars,
contracts mixed together, bad ticks, frozen prices.

## Why this matters

<!-- Daniel: your words go here. -->

## Use it

```bash
barcheck bars.csv --tick 0.25
```

```text
358,793 bars, one every 1 min, 2025-01-05T17:00:00 to 2026-01-02T15:59:00
Clock: Chicago time   Tick: 0.25
WARNING  1 bar more than 20 times the usual bar's size beyond both neighbours, then straight back. Compare with another source before trusting them.
WARNING  7 bars missing in 1 hole, when the market is busy or for 5 bars or more, at times at least 95% of the same weekdays have one.
WARNING  The file does not say what clock it uses. Its trading fits Chicago time. A rule written in New York time would run at the wrong time on it.
```

```python
from barcheck import check, read_csv

report = check(read_csv("bars.csv"))
report.ok  # False: something needs a look
report["missing_bars"].rows  # the first bar after each hole
report.clock.name  # "Chicago time"
report.as_dict()  # plain data for json.dumps; `barcheck bars.csv --json` prints it
```

## What it checks

| Code | Level | What it means |
| --- | --- | --- |
| `unreadable` | error | Rows that are not bars. They are left out and listed, never dropped in silence |
| `missing_price`, `bad_volume` | error | A price or volume that is not a number, or a negative volume |
| `impossible_bar` | error | The high is not the highest price, or the low is not the lowest |
| `out_of_order` | error | Time goes backward, so a test in file order sees the future |
| `duplicate` | error or warning | A time the file already has: an error if the prices differ |
| `mixed_contracts` | error | Two contracts at the same time. Calendar spreads (NQH2-NQM2) are named as such |
| `clock_repeat` | warning | The hour repeated when clocks go back: the file is on a local clock with daylight saving |
| `newest_first` | warning | The whole file runs backward |
| `clock`, `clock_claim`, `clock_unknown` | warning | What clock the file is in, or that its stated offset is wrong |
| `missing_bars` | warning | Holes where the market nearly always trades |
| `spike` | warning | A bar far outside both neighbours that comes straight back |
| `stale` | warning | 30 or more bars at one single price |
| `off_tick`, `no_volume`, `price_not_positive` | warning | Prices off the tick, filled-in bars, prices of zero or less |
| `contract_change` | note | Where one contract follows another, and by how much price jumps |
| `quiet`, `long_hole`, `short_day` | note | Gaps that are normal: thin minutes, early closes, holidays |

A report also lists what it could **not** check, so a clean result is never mistaken for a full one.

## How the clock is found

Trading in US stocks and index futures jumps at 9:30 New York every day. The stamp at which it jumps
says how far the file's clock is from New York's. Summer and winter are measured apart, which tells
Chicago time (always an hour behind) from UTC-5 (an hour behind in summer only). If most days do not
agree, the clock is reported as unknown rather than guessed.

## Limits

- **The clock needs a market that opens at 9:30 New York.** Pass `open_minute` for another.
- **The thresholds are judgment calls**, chosen on real ES and NQ one-minute bars and written as
  constants at the top of `_checks.py`. On five years of each, 296 of 300 bars removed at random
  from the day session were reported. Before any were removed, each real file showed 3 missing.
- **Spikes are suspects, not proof.** A news release can look the same. Of 200 bad highs planted
  in each market, 159 (NQ) and 176 (ES) were found at 1% too high, 191 and 197 at 2%, and all
  at 5%. Bars beside a gap are not judged.
- **A file that lost bars evenly at every time of day looks like a thin market.** The two are not
  told apart.
- **Daylight saving follows the US rule in force since 2007.** Older dates are refused.
- Slash dates are read month first.

## How it is tested

Every check is run on made-up bars with faults planted at known rows, and must name those rows and
nothing else. The order, repeat, contract and hole checks are compared with separate plain-Python
versions on random data, and the daylight-saving rule with the time zone database for every hour
from 2007 to 2037.

MIT License. Copyright (c) 2026 Daniel Heidary.
