# False prints: how many spikes of the record rest on cancelled, late or otherwise bad trades?

Research only, not trading advice. US micro caps, buying only. Written 28 December 2026 before any number of this check exists. One result file; no change of a word afterwards.

**The record.** `spikes3y_a_v1/catalogue.parquet`: +30% (`prev30`) and +100% (`prev100`) over the close before, first of its episode, under $60M, 2 October 2023 to 31 December 2025. The program must find 13,190 and 2,749, or it stops before any call. The record counts any touch, however short, in Alpaca's stored five-minute bars.

**What the lab already leaves out**
- Alpaca builds bars from trades by a table of codes [1]. A bar's high ignores Z and U (out of sequence), P (prior reference price), 4 (derivatively priced), average prices (B on tapes A and B, W on C), G on C, C N R H V 7, odd lots (I) and official prints (M Q 9). Alpaca's staff say that cancelled and "incorrect" trades are not in bars either [2].
- The lab takes out a day's highest bar when it stands alone (1.2 times the next one) with under $2,500 traded, up to three times; and days that its daily price table marks as a bad print.

**What is left, and is checked here**
1. L (sold last: reported late) still sets a high.
2. All codes above except M Q 9 still count as **volume**, so the $10,000 at the line may be made of them.
3. Whether the stored bars really hold no cancelled price: tested, not believed.
4. Trades of the night that are reported off exchange when those facilities open at 8:00. Alpaca's staff say they cannot be told apart [3]. No code shows them, so they stand beside only.

**Trades.** Alpaca `/v2/stocks/trades`, feed `sip`, `asof` the day itself, from 04:00 New York. `c` = codes, `z` = tape, `x` = exchange, `u` = update: `canceled`, `incorrect` or `corrected` [4].

**Bad trades (the five kinds that decide)**

| kind | mark |
|---|---|
| cancelled | `u` = canceled or incorrect |
| late or out of sequence | Z, U, L on every tape; G on C |
| average price | B on A and B; W on C (B on C is an ordinary bunched trade and stays) |
| prior reference price | P |
| derivatively priced | 4 |

**The question, for each spike.** The line stands when a trade that may set a bar's high is at or above it **and** all trades at or above it, odd lots included, come to $10,000 that day (04:00 to 20:00). Asked with every trade, then without the five kinds.
- *Under $10,000 with every trade:* never such a spike; counted apart. *Not reproduced:* no trade at the line at all; counted apart, never called vanished.
- *Vanished:* stands with every trade, not without the bad ones. By kind: left out alone, it ends the spike (several can; else "only several together").
- *Moved* (spikes that stay): the first price 10% up, looked for from the record's own five minutes on, comes more than 5 minutes later. Both shown by hour of the start, by quarter and by kind.
- *Touch gone:* the same without the $10,000 rule, because the record has none.

**How much is read.** From 04:00 page by page until the answer cannot change (the line stands even with every doubtful trade left out), else to 20:00. This is mostly less than "first touch plus 30 minutes". Where the touch fails, the rest of the day is needed: a later true touch moves the spike, it does not end it.

**Beside, deciding nothing.** The same shares when these are left out too: off-exchange trades (`x` = D) from 8:00 to 8:15, an upper limit because true ones go as well; C N R H V 7; replacements (`corrected`; Alpaca gives no definition, the staff's words suggest valid trades). And for 500 like stock-days without a spike (`spike_groups_v1`, "same-day alike", seed 20261228): only how many such trades they hold from 04:00 to the end of their spike's starting five minutes, against the spikes' own.

**The fixed line.** Share = vanished / spikes of +30% that hold $10,000 with every trade. **Under 1%: closed. 1% to 3%: the record is repaired, no result is redone. Over 3%: repaired before any new count.**
**No verdict** when over 3% of the spikes are not reproduced, or when under 95% of the compared five-minute bars have the high that the trades give under the table of codes (judgement): then the table or the match of tickers is wrong.

**Size (an estimate).** At most 16,439 stock-days, at least one request each. An earlier stored fetch of 400 windows of halted stocks held 9,000 trades a window; a page holds 10,000. Guess: 28,000 to 45,000 requests, about 3 to 4.5 hours at 170 a minute (the free limit is 200 [5]).
**Time.** At most 165 minutes a run and 330 in all, in parts of 400 stock-days; each part is stored and a finished one is skipped. The stock-days stand in an order drawn by seed 20261228, so if the time ends first, what is done is a random sample. It is read at the upper end of its 95% interval, and needs 2,000 spikes; with fewer there is no result.

**Locks.** Nothing of 2026 is read. Parts and result hold sums; the private list (`vanished.json`: vanished, moved, touch gone) names stocks up to May 2025 only. July to December 2025 is in the sums alone; a repair makes those months again by the same rule. The public log prints one word: STORED, PART (start it again), SHORT, REFUSED (done before), CHECK or ERROR. The reason of a stop lies in the private archive.

**Not seen here.** Trades reported late without a code outside 8:00 to 8:15, and spikes that a wrong previous close made.

Sources, read 28 December 2026 (a helper's reading of the pages): [1] docs.alpaca.markets/us/docs/market-data-faq. The tapes' own rule differs: UTP lets Z, P, 4 and G set a high (utpplan.com/DOC/UtpBinaryOutputSpec-3.0a.pdf); Alpaca's table is used because the record is made of its bars. [2] forum.alpaca.markets/t/19339. [3] forum.alpaca.markets/t/minute-bars-with-wrong-prices/18169. [4] docs.alpaca.markets, changelog of 27 November 2026, stock trade update. [5] docs.alpaca.markets/us/docs/about-market-data-api.
