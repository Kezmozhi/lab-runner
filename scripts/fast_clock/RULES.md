# Fast clock: how soon does the free real-time feed (IEX) see a spark?

US micro and nano caps, buying only. Written 29 December 2026 before any number of this count. **Inputs only: nothing about how far a price went on is computed or stored.**

- **Spark:** a stock under $60M (the evening's mark before), first five-minute bar of the day from 4:00 to 15:55 New York with a high 10% above the last close, on that day's share scale; odd prints out (amendment 113's second program, whose code is imported). 3 January 2024 to 30 May 2025. Left out and counted: stocks that printed 10% up in the evening before already.
- **Sample:** all sparks in one order drawn by seed 20261229. The first 4,000 speak for all sparks; the first 2,000 re-starts not begun (+30% touch within 10 sessions, a quiet session since, the last session and evening without a print at +10%) speak for the names we would watch. The 20 widest of them each evening stand beside.
- **First full-market minute:** the first one-minute bar (Alpaca history, feed=sip) at the line inside the spark's five minutes. None: not reproduced, counted, left out.
- **First IEX minute:** the first one-minute bar (feed=iex) at the line from that minute on, to 20 minutes later. Delay = the difference in minutes. Shares within 1, 2, 5 and 15 minutes; a stock that IEX never shows stays in the denominator.
- **Beside:** 1,000 of the first sample with a spark from 8:00 on: IEX trades instead of bars, odd lots included, because a live stream shows them and a bar's high does not.
- **By:** hour, dollars traded from 4:00 to the end of the spark's five minutes, market value, month.
- **Calls:** at most 60 a minute, none from 00:30 to 07:30 UTC.
- **Line (master plan, C1):** half or more within 5 minutes in regular hours: stream the named stocks. Less: stay 15 minutes late.
