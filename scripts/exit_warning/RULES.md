# Heavy volume with a stuck price, and a filed share sale: do they warn after a run?

Research only, not trading advice. US stocks under $300M; the main group is under $60M. Buying only: this is about leaving, not shorting. Written 28 December 2026 before any number of this count exists. One read, one result file (`exit_warning_v1/result.json`, private); no change of a word afterwards.

**Known before, not repeated.** As a BUY sign, heavy volume with a stuck price is answered: no. An open way to sell (live shelf, at-the-market programme, equity line) does not warn: falls of 35% within 5 sessions, evening movers 31.9% with against 31.5% without, Day list 21.0 against 20.3, all rows 7.8 against 7.8 (lab PR #978, commit 6b1b43b7, `dilution_flag_v1`). So an open programme is here neither the sign nor a share sale; only a sale actually filed counts.

**Days.** Touches and signs from 2 October 2023 to 30 May 2025, and July to December 2025. June 2025 is read only as the tail of May's windows (the lab's data-window rule). Of July to December 2025 only totals leave the program, and a yes or no for each of its two quarters. Nothing of 2026 is loaded; a window that would reach it is left out and counted. A total of under 10 cases or 5 stocks shows its number of cases and nothing else.

**Stocks.** Common shares, no duplicate line, no shell; market value of the evening before the touch known and under $300M; at least 10 traded sessions among the 20 before. Delisted stocks included.

**Run.** Session 0 is the first +30% touch with none in the 5 sessions before: from 4:00 to the close, $10,000 or more traded in five-minute bars whose average price stands 30% or more above the close before. Without regular bars that day the day's own high decides. What is reached after the close belongs to the next session.

**Far above normal: at least half the volume of the run's own session 0.** Someone sold as many shares as in half of the run's biggest day, and the price did not move: that points to a seller who meets the buyers. Half, because volume usually falls off quickly after such a day. The stock's own past volume (median of the 20 sessions before the run) is kept for the first draft below: nearly every session after a +30% day passes five times that, so it would sort only by the day's swing. Share counts are not used.
**About where it stood:** the close lies within 5% of the close before, up or down: an ordinary day of such a stock, small against the 30% that is asked about.
**The sign:** both, in the first of sessions 1 to 5 that has them. Session 0 is its own class, judged against 5 times the volume before the run, and decides nothing. Sign and like sessions need $100,000 traded that day (one could leave) and no halt still in force at the close (a frozen price is no stuck one).
**Two versions beside, deciding nothing:** the first draft (5 times the volume before the run, like stocks without the day's range); a close within 2%.

**Like stocks.** Runs that have shown no sign up to and with the same session after the touch; what they show later is not looked at. Same calendar month, same session number, same size of run (close against the close before the touch: under 10%, 10 to 40%, 40% and more; highest price: under 50%, 50 to 100%, 100% and more), **same range of that day** (high less low against the close before: under 10%, 10 to 20%, 20 to 40%, 40% and more), same market value (under $15M, $15M to $60M, $60M to $300M). Each case is held against the mean of its cell; a case with an empty cell is left out and counted. Beside: only against sessions as heavy whose close moved more.

## Question 1: does the stock fall?
Fall: a low 30% or more under the sign's close within the next 5 sessions, regular hours. Rise: a high 30% or more over it. Beside: all hours, with $10,000 traded in bars whose average stands at or beyond the line. All five sessions must have trades on one price scale; the others are counted, and shown beside by the sessions there are.

**It is a warning only if all hold,** under $60M, sessions 1 to 5 (intervals: 90%, stocks drawn anew 2,000 times on both sides, seed 20261228):
1. the fall is at least 1.3 times as frequent as among like stocks, and the lower end of the interval lies above 1.1;
2. at least 1.3 times in at least 6 of the 9 quarters, a quarter counting only with 30 cases or more;
3. at least 500 cases of at least 200 stocks;
4. another +30% is less than 1.3 times as frequent, its whole interval under 1.3. With the whole interval at 1.3 or above the answer is ONLY WIDE SWINGS: the stock moves more both ways.

**OPEN** when the numbers allow both: 1 or 2 fails but the fall's interval still reaches 1.3, or the interval of the rise holds 1.3. **NO WARNING** only when the fall's whole interval lies under 1.3. **TOO FEW** when 3 fails.

## Question 2: how often is a share sale filed?
**Share sale:** a 424B5 with a stated offering price that is not preliminary, or a 424B4 without selling holders on its first page; an 8-K with item 1.01 whose stored text speaks of a priced, closed or direct offering, private placement, securities purchase agreement or warrant inducement; an 8-K with item 3.02; a 6-K with such words. The wording is the lab's stored reading (v11r, stage 2). Each kind is also shown alone. **Never a sale:** 424B3 and 424B7 (resales, routine supplements), open shelves, programmes and equity lines. **Unclear, shown apart:** 424B1, other 424B4 and 424B5, item 1.01 without stored text, sale words under other items, convertibles, announced offerings.
**Times.** `exact`: EDGAR's acceptance time. `stored`: that time or up to five hours late, never early; it counts only where its whole span lies in the window, else "too vague". `date only`: never counted, shown apart.
**After the sign:** from its close to the close of the fifth session after it, same cases and like stocks.
**Every +30% spike** (session 0 of each run): from midnight of the spike session to the end of the next one; the two to five sessions after it; and the evening before, which never counts as after. Against all stock-days without a touch that day or in the 5 sessions before: same day, same market value, same third of 20-day volatility. `with_a_sale` and `without` answer the "130 for, 21 against" told online. "No sale" is said only of stocks with any filing in the 500 days before.

## Question 3: what follows once the sale is public?
Case: the run's first share sale after the first five-minute bar at +30% and up to the close of session 5, exact times only, none filed since the close before the run. Start: the close of the first five-minute bar with $2,000 traded that begins 5 minutes or more after the acceptance time, at the latest in the next session. This price can be had from the stored bars, to five minutes; for `stored` and `date only` times it cannot, and those are counted.
Like stocks: runs without a share sale up to that clock, priced from the same slot of the same session number; same month, market value and size of run at that price. Fall and rise as in question 1, over the rest of that session and the next 5. **The same four lines and the same answers decide** whether a mark "share sale filed" is worth showing.
Beside, what a holder loses before he can act: the gap from the last five-minute bar with $2,000 that had ended when the sale was accepted to the first that began then or later: median, share below -10% and below -30%, also by regular session or outside it.

**What follows.** WARNING: at most a mark beside a name, with the owner's yes. Never a ranking change, never a removed stock. OPEN: said as open, no mark, no second read of these months. NO WARNING, ONLY WIDE SWINGS or TOO FEW: closed, written down. Question 2 describes and decides nothing.

**Known faults.** Sales under an at-the-market programme appear only in later reports and cannot be seen: every rate of sales is too low. Item 3.02 also holds shares given for debts or purchases; a 424B5 may price notes. The stored reading of wording makes mistakes, and texts are missing for some 8-K and 6-K. Market values rest on share counts that may be stale (used only for bands). A session without trade may be a halt or a missing bar. A suspended stock's later fall is not seen. An unrecorded split is known only by a jump of 1.8 times on flat trading; a stock with one is cut there. Bars cannot order two events within five minutes. Three questions are asked: one could pass by luck.

**Changed after an independent audit of the draft** (28 December, no number existed): the sign is measured against the run itself, the day's range is matched, the gap and the answer OPEN are new.
