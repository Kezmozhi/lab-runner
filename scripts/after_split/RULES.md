# After a reverse split: do stocks with very few shares left spike more often in the next 20 sessions?

Research only, not trading advice. US micro and nano caps, buying only. Written 28 December 2026 before any number of this count exists. One read, one result file; no change of a word afterwards.

**Where the question comes from.** Posts named such stocks before their run several times, and the same pitch failed as well. The posts used for the idea are of September 2025 to December 2026; the count uses July 2024 to June 2025 only, so none of those cases is in it. Known before: a reverse split in the last 90 days stood before 15.1% of spikes and 7.4% of look-alikes (2.0 times), without the share count and without the day.

**Rows.** Round 2 of amendment 111 stores every stock-day of the Day line (day_all_rows): list days 1 July 2024 to 30 June 2025, ranked or not. Used: market value of the night before under $60M, outcome known, bars for every session of the outcome's window (a window with a session without bars is left out for all stocks, touch or not, and counted). A recorded split moves the line; a window with an unrecorded one is left out. Outcome touch30: a print 30% above the last price before 9:25, within 5 sessions, 4:00 to 20:00, with $10,000 traded at or above the line.

**The split.** splits.parquet; ratio = 1 / split_ratio = old shares for one new; reverse = above 1.2. Two records of one stock on neighbouring sessions are one split when their ratios agree within 0.1% (the earlier day counts); otherwise none of the two is used and the stock's rows of the 20 sessions from the first record on are left out and counted. Session 1 = the first session on or after the effective day. A row belongs to the last split at or before its day.

**Shares left.** Market value of the night before over that night's close; divided by the ratio when the split takes effect after that night and by the list day. It is the newest report's count, so shares sold since are missing: a known fault, in the direction of too few.

**Groups.** Sessions 1; 2 to 5; 6 to 10; 11 to 20. Shares under 1 million; 1 to 3; 3 to 10; 10 or more.
**The group that decides: sessions 1 to 20, under 3 million shares.**

**Like stocks.** Stocks without a reverse split in the 20 sessions before, on the same day, in the same band of market value (under $5M, $5M to $20M, $20M to $60M) and the same third of 20-day volatility of that day (thirds among all rows under $60M that have it; without it: a fourth class). Volatility: the stock's last stored value, at most 5 sessions old; thirds are made before any row is left out for its outcome. Each row of the group is held against the mean of its cell; a row whose cell is empty is left out and counted.

**Equally few shares.** Stocks under 3 million shares without a reverse split in the 20 sessions before, same day, same band of market value. A row without such a stock is left out of this comparison only.

**It stays only if all four hold** (intervals: 90%, stocks drawn anew 2,000 times, seed 20261228):
1. against its like stocks the interval of the ratio lies above 1.3;
2. at least 1.5 times in at least 3 of the 4 quarters, a quarter counting only with 30 rows or more;
3. at least 300 stock-days of at least 60 stocks;
4. against equally few shares without a split the interval lies above 1.0: only this shows that the split adds something to the few shares.

**Beside, deciding nothing:** every group, also 3 million shares and more; **few shares as a level, without any split**, in the same four classes against the like stocks (if under 3 million touches at least 1.5 times as often as its like stocks and 10 million or more does not, that is a question for its own registration); the ratio with tenths of volatility instead of thirds; the same for spikes that had not begun (no touch in the 5 sessions before the list day, and the first print 10% above the night's close comes after 9:25); +100%; the median highest gain; how many of the group's rows lie in sessions 1 to 7, which the lists of today leave out as "very recent split"; the share of all such new spikes that the group holds. The fall after the spike is not stored in these rows and is not judged.

**What follows.** Stays: a mark "fresh split, few shares" and a look at the lists' filter for very recent splits, both only with the user's yes; the group may enter a later model by its own registration, never amendment 111 (its lock of 27 December forbids it). Falls: closed, written down.

**Checked before the run** by a model that did not write it (28 December): fix, then run. It found the ratio of the split file read upside down (the count would have found no reverse split at all), the split day without like stocks, and half-covered windows that favoured touches. All five changes are in; no number existed.

**Changed after an independent audit** (28 December, before the run, no number existed): the bar of 2.0 times was the value already known for any split, so passing it was a coin flip; it is replaced by the lower end of the interval, and the comparison with equally few shares without a split is new.
