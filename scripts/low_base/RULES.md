# Low morning price: how many touches never rose above the evening before?

Research only. Written 28 December 2026 before any number exists. One read; `low_base_v1/result.json`, totals only. The rows of amendment 111's round 2 as stored (module `restart_looks`, its 192 numbers first), list days 1 July 2024 to 30 June 2025, Day and Night line.

**Suspect.** The Day line measures +30% from the last price before 9:25. If that is one thin low print, a stock that never moved gets a touch, and the model learns it.

**Counted.** Touching rows, and round 2's new spikes under $60M, for which no print up to the touch stands 10% above the close before the list day. This is the upper limit of the fault: a stock that really fell in the morning and came back is in it too. Beside: the same for the Night line, which starts from the 16:00 close and must show nearly none; how many of them the light model's first 20 fresh names are credited with; by market value under $5M, $5M to $20M, $20M to $60M.

**The line,** on new spikes under $60M of the Day line: under 1%: closed, nothing is repaired. 1% to 3%: the new model leaves such rows out of its training, no old number is redone. Over 3%: the last bars before 9:25 are looked at first (dollars traded at the low price), and the new model waits for it.
