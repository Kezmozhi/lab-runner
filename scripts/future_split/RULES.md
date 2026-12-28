# An input that knows later splits: how much does it matter?

Research only. Written 28 December 2026 before any number exists. One read; `future_split_v1/result.json`, totals only.

**The fault, read in the code.** `turnover` of amendment 72's 40 inputs (a72/inputs_w/w_night_main.parquet) is the day's volume over the share count. The volume is scaled by LATER splits (s1_prices.py: v = raw_v x fac), the share count is not. For a stock that will do a 1-for-20 reverse split the ratio is 20 times too small. Dollars over market value, which stand beside it in the same row, are right, so a tree can find the difference. The input is in the base of the stocks below the floors in amendment 111 (all rounds, versions V1 to V5 and the base alone), in amendment 72's model of the hard-to-trade side, and nowhere in the plain lists (range, re-starts, volatility).

**Measured** on the Night rows of round 2 that start from the below-floor base, to 30 June 2025, touch30 as stored:
1. How many rows have a ratio of true to stored turnover above 1.5 or under 0.67, and how often they touch +30% against the others of the same day.
2. The base fitted again by the lab's settings (learning rate 0.05, 300 trees, 31 leaves, 200 rows a leaf; earlier quarters less 5 sessions; test quarters Q3 2024 to Q2 2025), once with the stored input and once with the right one: area under the curve, touches among the first 10 and first 20 of these stocks a day, and new spikes named before +10% by their first 20. Three seeds each, by drawing the training rows of 90% anew.

**The line,** on touches among the first 20: the right input loses under 2%: noted, no number is redone. 2% to 5%: every number that holds this base gets a mark. Over 5%: rounds 1 to 3 are not used for any choice.
**In every case** the input is made right before a model goes on, and round 3 is not opened before this count is read.
