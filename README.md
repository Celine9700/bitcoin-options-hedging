# Do better volatility models hedge bitcoin options better?

Not in my test. I hedged 9,909 bitcoin options for one day each between January and November 2026. Black's old formula, using each option's own volatility, left a typical error of 25 basis points of the bitcoin price. A basis point is a hundredth of a percent.

Before opening 2026, I picked the best rival on 2025 data. It was Heston's model with a correction for how volatility moves when the price moves. Its squared error came out **10% larger than Black's, with a 95% interval from 30% larger to 9% smaller**. I had asked for at least 5% smaller. The answer is no, and the data can't tell the two apart.

| How I set the hedge | Typical one-day error, basis points | Squared error removed, against Black | 95% interval |
|---|---:|---:|---:|
| No hedge | 77.1 | | |
| **Black, own volatility** | **24.7** | | |
| Heston, minimum variance (picked on 2025) | 25.9 | −10% | −30% to +9% |
| Regression on all past days | 24.7 | 0% | −7% to +7% |
| SVI, local-volatility rule | 24.7 | −1% | −13% to +10% |
| Regression on the last 90 days | 26.9 | −19% | −43% to +1% |
| SVI, smile moves with price | 27.0 | −20% | −31% to −9% |
| Heston | 27.6 | −25% | −37% to −12% |

The last two are clearly worse, even after correcting for the number of comparisons. "Typical" means the root of the mean squared error, averaging within each day first.

![Hedging error removed by each model for twenty kinds of option](reports/hedge_error_test.png)

## What a hedge is here

If I own a call option, I gain when bitcoin rises. To cancel that, I sell some perpetual futures. The delta says how much to sell. Black's delta treats volatility as if it stays put. In reality it moves with the price, and each rival has its own idea of how.

| Model | What it assumes |
|---|---|
| SVI, smile moves with price | I draw a curve of volatility against strike, and the curve slides along with the price |
| SVI, local-volatility rule | The same correction with the opposite sign |
| Heston | Volatility is random and drifts back to an average |
| Heston, minimum variance | Heston, plus the volatility change that usually comes with a price change |
| Regression | No theory. It learns the correction from hedges that have already finished ([Hull and White, 2017](https://doi.org/10.1016/j.jbankfin.2017.05.006)) |

## Why Black was hard to beat

Changing the delta only fixes the part of the volatility move that follows the price. Most of the error has nothing to do with it.

- About 59% of the variance in Black's error comes from gamma, the cost of standing still while the price moves. Hedging more often cuts it.
- About 48% comes from volatility itself moving. The remaining parts are small and slightly negative, so the total is 100%.
- Selling a second option to cancel the volatility risk worked much better. It removed 82% of the squared error before costs and 62% after option fees and spreads (48% to 70%).

## After costs

Costs hardly separate the models. A one-day hedge costs about 3 basis points whichever one I use, at 5 basis points in fees and half a basis point of spread on each perpetual trade.

| Held to expiry, hedged daily | One week, 700 options | One month, 345 options |
|---|---:|---:|
| Spread of final profit with no hedge | 338 | 575 |
| Black | 89 | 127 |
| Heston, minimum variance | 91 | 122 |
| Average cost of Black's hedge | 5 | 9 |
| Worst 5% for a seller hedging with Black | −285 | −391 |

All in basis points, after hedging costs and funding. The spread is a standard deviation. The two models can't be told apart here either. Hedging every eight hours cut Black's figures to 66 and 84 and raised the cost to 8 and 13. Waiting until the delta had moved by a set amount didn't help in 2025, so I left that out.

In the one-month group, the regression on all past days beat Black, by 10% with daily hedging and 21% every eight hours. I hadn't chosen that comparison in advance, and it didn't happen in 2025. I treat it as something to check on new data.

## Forecasting volatility

I also asked which forecast of bitcoin's volatility was best over the next 1, 7 and 30 days. The baseline was HAR, a regression on the last day, week and month. Adding DVOL, Deribit's volatility index, gave a lower error at all three horizons, but none of those gains survived correcting for 18 comparisons. The only clear result was that GARCH did worse for the next day. The 30-day test has only ten separate months in it. The numbers are in [volatility_test.json](reports/volatility_test.json).

## How I kept it fair

- I used every public Deribit option trade from 21 November 2024, the first day available, to 30 November 2026. That's 9.3 million trades over 740 days.
- Rules, costs and the chosen model were in [protocol.json](protocol.json) and committed before I computed anything about 2026. I scored 2026 once.
- Each model sees only trades from the eight hours before the decision. A test changes everything that happens later and checks that no hedge moves.
- Every model hedges the same contracts at the same times.
- Half of the contracts I wanted didn't trade again a day later. I rebuilt their prices from the rest of the market and got the same answer: −9%, from −28% to +10%.
- A [separate script](recheck.py) recomputes the main result from raw trades. It agrees to twelve digits.

**One thing about Deribit.** These options are paid for and settled in bitcoin. If I count in dollars, the delta is the usual one. If I count in bitcoin, I have to subtract the option's price from it, because the premium was already bitcoin I gave up. The tests work through an example by hand.

## Run it

You need Python 3.13, CMake, Ninja and a C++20 compiler. The tests are offline and take under a minute.

~~~powershell
python -m pip install -r requirements.txt
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=g++
cmake --build build
ctest --test-dir build
python -m pytest -q
~~~

To rebuild the study, download about 200 MB of public data. No account is needed. It took me about 45 minutes, plus up to 20 for each period.

~~~powershell
python download.py
python panel.py development
python evaluate.py development
python volatility.py development
python panel.py test
~~~

The saved test reports are final, so `evaluate.py test` and `volatility.py test` refuse to replace them. Move them aside first if you want to reproduce them.

| File | What's inside |
|---|---|
| [note.md](note.md) | The research note, with method and what could be wrong |
| [review.md](review.md) | Mistakes I found in my own work, and what caught them |
| [cpp/](cpp) | Black, SVI, Heston, calibration and simulation in C++20 |
| [panel.py](panel.py) | From raw trades to decisions and outcomes |
| [evaluate.py](evaluate.py) | Scores, intervals and costs |

## Limits

- **The test could miss a small gain.** With 2025's noise it had an 80% chance of finding a 9.7% improvement. A real 5% gain could easily have been missed.
- **A few days dominate.** Five days hold 30% of Black's squared error in 2026. Without them the chosen model is 3% worse instead of 10%.
- **Prices are the exchange's marks,** its own estimate of fair value printed on each trade. I didn't have order books, so I couldn't trade at a real bid or ask.
- **My Heston fit is rough.** One set of numbers has to cover every expiry, and it misses by about 2 volatility points. It hit one of my limits in 37% of the 2026 fits. A richer model could do better.
- **Fees are assumed constant.** I charge 5 basis points for perpetuals. Deribit's own listing now shows 3.5.
- One exchange, one coin, 23 months. No real orders.

## License

Copyright 2026 Celine Sana. The [Apache License 2.0](LICENSE) covers the original source code, tests and build scripts, subject to the exclusions below. See [NOTICE](NOTICE) for attribution.

The Apache license excludes documentation, reports, figures, data and third-party material. Third-party materials remain subject to their own terms.

Celine Sana
