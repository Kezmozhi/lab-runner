# Data check of the reverse-split count (28 December 2026)

Research only. Written before any of these numbers exists. It checks the prices and share counts behind after_split_v1/result.json; it changes nothing in its verdict (falls). Same stored rows, July 2024 to June 2025, under $60M. One run, one file.

1. **Old splits.** First day of the stored rows; the most rows with session 1 on one day. Fault if the rows begin after 1 April 2024.
2. **Price scale, session 1.** Among rows that touched +30% with a ratio of 5 or more: the share whose highest gain is at least 0.7 times the ratio, less 1 (what a price left on the old scale would give). **Over a third: "first session about double" is a price fault. Under a tenth: this fault does not explain it. Between: open.**
3. **The same rows without those**, against like stocks, with the 90% interval. Session 1 is worth its own registration only if the lower end is above 1.3.
4. **When.** First print 10% above the night's close: before 9:25, 9:25 to 9:35, later that day, later days, among touches of session 1.
5. **Share count.** For stocks with session 1 and session 2 on neighbouring rows, any market value: shares on session 2 over shares on session 1. Fault if over 5% stand outside 0.5 to 2; beside it, how many go from under $60M to $60M and more.

Not answered here: the +30% from the 9:30 to 9:35 price, and whether a broker let anybody buy.
