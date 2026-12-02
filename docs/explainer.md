# Explainer: Bar Check

Package: `barcheck`. Functions: `read_csv(source)`, `check(bars, *, tick=None, open_minute=570)`,
`infer_clock(bars, open_minute=570)`.

## The question it answers

"Before I believe a backtest, can I believe the prices under it?" A bad price file rarely fails
loudly. It just gives a different answer.

## The ideas, in words

**The clock.** A file that does not name its time zone still gives it away. Trading in US index
futures jumps at 9:30 New York every day. If the jump sits at 8:30 in the file, the file is an hour
behind New York. One more step tells two look-alikes apart: Chicago is an hour behind all year, while
UTC-5 is an hour behind in summer and level with New York in winter. So summer and winter are
measured separately.

**Missing bars.** Most feeds write no bar for a minute nobody traded, so a missing bar proves nothing
by itself. Three comparisons make it evidence:
1. Other weeks: at least 95% of the same weekdays have a bar at that time. The day being judged is
   left out, or its own hole would hide itself.
2. The minutes around it: they must nearly always have a bar too. With few weeks, one thin minute
   can be there every time by luck. Thirty together can't.
3. How busy it is: a lone gap counts only in the busiest 35% of the day. A gap of 5 bars or more
   counts anywhere. Half an hour or more is treated as the market being shut.

**Bad ticks.** A bar is a suspect when its high or low stands more than 20 times the usual bar's size
beyond both neighbours. Price has to come straight back, so a real move that stays is not flagged.
The usual size counts the move from the previous bar, because thin overnight bars often hold one price.

**Mixed contracts.** A raw futures download holds several contracts at once. Tested as it stands, the
file jumps between them. One contract after another is normal, but the price jump at the change is
nobody's profit.

**Spreads.** A raw download also holds calendar spreads such as NQH2-NQM2. Their price is the
difference between two contracts, so it can be zero or negative and moves in finer steps. They are
named as spreads and left out of the price and tick checks. On one real month of raw NQ data the
report reads "4 contracts and 5 calendar spreads are mixed".

**The repeated hour.** On a local clock with daylight saving, the hour from 1:00 to 2:00 happens twice
on the night clocks go back. In a market that trades then, those bars look like repeats. They are
reported as that, not as duplicate data.

## A worked example

One year of made-up bars, stamped in Chicago time with no label, one bad high, seven bars removed:
- Clock: "Chicago time". The jump sits at 8:30 in both seasons.
- Spike: 1 bar. Its high is 2,000 points beyond both neighbours.
- Missing: 7 bars in 1 hole, because the hole lasts 5 bars or more.

On real five-year NQ and ES files, with the clock hidden on purpose, it named UTC, Chicago, New York,
UTC-5 and UTC+9 correctly for both. Two of the holes it found in the real NQ file are real events:
8:31 on 2022-12-13 (a minute after an inflation report) and 18:00 on 2025-04-02 (tariff news).

## When it misleads

- **Another market.** Pass the right `open_minute`, or the clock comes out wrong.
- **London.** It changes its clocks on other dates than New York, so it reads as "5 hours ahead of
  New York", which is off for a few weeks a year.
- **Bars lost evenly at all hours** look like a thin market, and are only noted.
- **A spike can be real.** The one in the real NQ file is the 8:30 inflation report of 2025-09-11.
- **Clean does not mean right.** It cannot see prices that are wrong but plausible.

## How to say it in an interview

> "Backtests fail quietly when the data is wrong, so I built a checker. It works out a file's time
> zone from when the market opens, separately for summer and winter, and it tells missing data
> from quiet minutes by comparing the same weekday across weeks with that day left out. I planted
> faults at known rows and required it to report those rows and nothing else, then checked it
> against slow plain-Python versions and on five years of ES and NQ."

## Self-check questions

1. Why measure summer and winter separately?
2. Why is a single missing bar not evidence on its own?
3. Why leave out the day being judged?
4. Why must a spike be beyond *both* neighbours?
5. Two contracts follow each other with a 300-point jump. Why is that only a note?

### Answers

1. Chicago time and UTC-5 both sit an hour behind New York in summer. Only winter tells them apart.
2. Feeds leave out minutes with no trades, so quiet minutes look exactly like lost ones.
3. With 8 weeks, the day with the hole would pull its own average to 7 of 8, below 95%, and the hole
   would be excused by itself. The tests caught this mistake.
4. A real move is beyond the bar before it and stays there. Only a bad print is beyond the bar after
   it as well.
5. The file is right: the contracts trade at different prices. It matters only to a test that holds
   a position across the change.
