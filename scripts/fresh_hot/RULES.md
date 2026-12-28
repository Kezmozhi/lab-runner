# Freshest re-starts first, and hot days: two small counts

Research only, not trading advice. US micro and nano caps, buying only. Written 29 December 2026 before any number of these two counts existed. One read, one result file (`fresh_hot_v1/result.json`, private, totals only); no change of a word afterwards.

**Known before.** The months were read before: a diagnosis, never a proof. From restart_looks (28 December): 8,068 new spikes under $60M in 229 sessions; re-starts within 5 sessions are 24.5% of them, within 10 sessions 39.7%; the re-start list of 60 names under $60M, widest range first, names 1,396 before the first +10%. An audit guessed 65% and 40% for the lines of question 1 and 55% for question 2.

**Rows, words, spikes, candidates, start:** those of scripts/restart_looks (its program is imported, its check against round 2's 192 stored numbers and its own stored 1,396 and 8,068 come first; one off and nothing is stored). 2 July 2024 to 30 May 2025. Names and spikes under $60M. Nothing of July 2025 or later beyond the stored outcome windows, nothing of 2026.

## Question 1: do the freshest go again most?
A candidate-evening is one candidate on one evening. Its **distance** is the number of sessions from the last complete touch to the coming session (2 to 10; at least one quiet session lies between). It **hits** when a new spike of the stock has its first +10% after that evening's list (20:40) and before the next evening's, and the list could name it (from the spike's first list day on). So a spike hits at most one candidate-evening.
- **Line A:** hits per candidate-evening at distance 2 to 4, over those at distance 7 to 10. Yes: at least 1.5 and the lower end above 1.2. No: the upper end under 1.5. Else open.
- **Line B:** 60 names a day, freshest first, then widest range, then stock; spikes named before the first +10%, against the same 60 places widest range first (1,396). Yes: at least 1.1 times as many and the interval of the difference wholly above 0. No: the interval's upper end under 1.1 times. Else open.
- Beside: every distance alone; distance 2 left out (a "re-start" after one flat day is often the same run); 20 and 100 names; before +30%.

## Question 2: do spikes come on hot days?
**Heat** of an evening: the new spikes under $60M whose +30% touch came in the session that ends with it, up to 20:40. **Hot:** more than in at least 15 of the 20 sessions before. **Cold:** fewer than in at least 15 of them. Both are known that evening.
- **Line C:** new spikes of **other** stocks (none that is in the heat) with their first +10% in the next session, a hot evening over a cold one. Yes: at least 1.5 and the lower end above 1.2. No: the upper end under 1.5. Else open. Fewer than 25 evenings of either kind: open.
- Beside: hot and cold by quarters inside the calendar month (cannot be used live); hits per 100 places of the re-start list of 60 on hot, middle and cold evenings.

**Intervals:** 90%, blocks of 5 sessions in a row drawn anew, 2,000 times, seed 20261229.

## What follows
Nothing changes a list without the owner's yes. A and B both yes: "freshest first" is proposed as the second order of the re-start record, judged beside the first on the same evenings; the TEST message keeps its order until then. Only A: a note. C yes: one line on the evening message ("hot" or "cold") is proposed. No or open: closed in this form.

**Known faults.** Candidates leave the pool when they spike or pass 10 sessions, so far distances hold other stocks than near ones. One market-wide day can make both ends of question 2 move; the 20 sessions before take out slow changes only. Three lines are read without a correction: one of them can say yes by luck in about 1 of 10 such readings.
