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

## Development history

The [original commits](https://github.com/Celine9700/bitcoin-options-hedging/commits/33dcf524fad2e563bb57acd65000da2695dc961f) record the December 2026 study. The [step-by-step history](https://github.com/Celine9700/bitcoin-options-hedging/commits/7cc172401e7c9e1fe484de40e5cd8cc90e256250) reconstructs the option pricers, hedge calculations and variance forecasts from that work. The dates in this sequence are illustrative.

<details>
<summary>Browse all 39 changes by date</summary>

| Illustrative date | Change |
| --- | --- |
| [2022-03-03](https://github.com/Celine9700/bitcoin-options-hedging/commit/36a5278f18a9bb801efcf260a1e24ea82c215966) | Price calls and puts on forwards with Black-76 |
| [2022-03-05](https://github.com/Celine9700/bitcoin-options-hedging/commit/4031ee50bcc886b00d2a2ae80eaffcd5afe07afc) | Test put-call parity and check delta and vega by repricing |
| [2022-03-09](https://github.com/Celine9700/bitcoin-options-hedging/commit/2f20c8ca60a3050fa5f434758be195c869d81c0e) | Solve for implied volatility even at tiny premiums |
| [2022-03-14](https://github.com/Celine9700/bitcoin-options-hedging/commit/fde776f4a22b12addddb12667c371b07b7f91a93) | Calculate prices and Greeks for a grid of strikes in NumPy |
| [2022-03-16](https://github.com/Celine9700/bitcoin-options-hedging/commit/2e558debe6584a6902d5734cf1f6336f7f710442) | Back out implied volatility for a batch of quotes |
| [2022-03-19](https://github.com/Celine9700/bitcoin-options-hedging/commit/4ca2d81e625dd50dd7195b8fcea0acbab95200b4) | Infer the forward from a premium quoted in bitcoin |
| [2022-03-23](https://github.com/Celine9700/bitcoin-options-hedging/commit/1d39cf801417f7d8f192433007689b1d54a2f779) | Track option gains in dollars and perpetual gains in bitcoin |
| [2022-04-02](https://github.com/Celine9700/bitcoin-options-hedging/commit/f83dd78abaaa20d70d1dd0623c44477f7563c3d4) | Model the volatility smile for one expiry with raw SVI |
| [2022-04-06](https://github.com/Celine9700/bitcoin-options-hedging/commit/3c29a0579eca5a6ac20e60ad3b371527cc1e627b) | Catch butterfly and calendar arbitrage in SVI curves |
| [2022-04-10](https://github.com/Celine9700/bitcoin-options-hedging/commit/e2ff42f5f77885221b6aca1370e0bf51fad2564d) | Add a Nelder-Mead search for the five SVI parameters |
| [2022-04-15](https://github.com/Celine9700/bitcoin-options-hedging/commit/79f082c5cbf2e9968715b0c138dcd7bb53b2942d) | Start SVI fits with both positive and negative skew |
| [2022-04-16](https://github.com/Celine9700/bitcoin-options-hedging/commit/07023e1d9cc533a48a670eb716ae1800e8b1ad6f) | Ask the SVI fitter to recognize its own smile |
| [2022-04-19](https://github.com/Celine9700/bitcoin-options-hedging/commit/a9c7aa364d0b86ab5368ea85678305cc23dcd7db) | Compute SVI variance and its slope in NumPy |
| [2022-05-02](https://github.com/Celine9700/bitcoin-options-hedging/commit/b52e2d09c5ea96f37e37d0bd4c910f62a384c5ad) | Compute Heston's log characteristic function and mean variance |
| [2022-05-06](https://github.com/Celine9700/bitcoin-options-hedging/commit/29726c43c5b1b3f8607ee1d0d4b15c9d4460cbd7) | Generate Gauss-Legendre nodes and weights for integration |
| [2022-05-12](https://github.com/Celine9700/bitcoin-options-hedging/commit/f9842e66632d5fcf91a0af5fd0a38ab935e6b032) | Reuse Heston pricing terms across strikes at one expiry |
| [2022-05-14](https://github.com/Celine9700/bitcoin-options-hedging/commit/a4157063a9a2a1f6fb3b83b08e18c257a1fae3cd) | Check Heston calls and puts against Alan Lewis's prices |
| [2022-05-18](https://github.com/Celine9700/bitcoin-options-hedging/commit/344f763fdfc7eb375e6eb6987a7d16882a63a817) | Test Heston sensitivities and the constant-volatility limit |
| [2022-05-24](https://github.com/Celine9700/bitcoin-options-hedging/commit/bbc2985f6e6980fd4c4c2501ea8276a40e468b0b) | Cross-check Heston call prices with Monte Carlo paths |
| [2022-06-02](https://github.com/Celine9700/bitcoin-options-hedging/commit/a3cdc8e28a492608a3c7abcfd3a27ebe646eafa5) | Calibrate one Heston model across expiries |
| [2022-06-05](https://github.com/Celine9700/bitcoin-options-hedging/commit/6a9744b913f0b409b8186e8ab0610b92ac8507e9) | Recover Heston parameters from synthetic option quotes |
| [2024-01-09](https://github.com/Celine9700/bitcoin-options-hedging/commit/9a580928545d01772982e20bfbb1db2a1637de7f) | Price batches of options from the command line and emit CSV |
| [2024-01-13](https://github.com/Celine9700/bitcoin-options-hedging/commit/86139e29b2e51ae624c4ed89f63470fbf40dbc78) | Check Black prices across C++, NumPy and direct integration |
| [2024-01-18](https://github.com/Celine9700/bitcoin-options-hedging/commit/1ef76134bf617d0c3b702f32121e5344d949922e) | Verify Heston prices and deltas with a second formula |
| [2024-01-24](https://github.com/Celine9700/bitcoin-options-hedging/commit/b3486190532ab225ca534338b697ccc34ce4793e) | Fit volatility surfaces in parallel across market snapshots |
| [2024-01-26](https://github.com/Celine9700/bitcoin-options-hedging/commit/5028e49fbc17270d055e7309a66f350789e6af42) | Benchmark the C++ pricers and surface fits |
| [2024-02-02](https://github.com/Celine9700/bitcoin-options-hedging/commit/9ca4f3cd1991a9364e12413604e109261261c210) | Check a bitcoin hedge by hand in both currencies |
| [2024-02-08](https://github.com/Celine9700/bitcoin-options-hedging/commit/49fb5de0ed4a8b96f7f2c19846c39bbac10b4ac1) | Run an inverse perpetual hedge through option settlement |
| [2024-02-10](https://github.com/Celine9700/bitcoin-options-hedging/commit/5a1793360b8819aa162b12011be13c95ce5bc211) | Check funding and fees down to the closing trade |
| [2024-02-15](https://github.com/Celine9700/bitcoin-options-hedging/commit/29bb7f15634b98d806e57985a7776b5bdb323ed4) | Adjust delta for the slope of the volatility smile |
| [2024-02-21](https://github.com/Celine9700/bitcoin-options-hedging/commit/d668f4bb5a50783cce312ebad5e75963988a26a4) | Learn separate delta corrections for calls and puts |
| [2024-02-23](https://github.com/Celine9700/bitcoin-options-hedging/commit/e935547e18056f69543e5e0fa126986cb86be213) | Make sure tomorrow's prices can't change today's hedge |
| [2024-03-04](https://github.com/Celine9700/bitcoin-options-hedging/commit/a4413db403e76749e9a87757776cae7f5678cdaf) | Give each day one vote and average the worst losses |
| [2024-03-07](https://github.com/Celine9700/bitcoin-options-hedging/commit/7fb977a3abc363ab68e9cd9806e9c7cfb8355c48) | Estimate uncertainty in hedge gains with a block bootstrap |
| [2024-03-11](https://github.com/Celine9700/bitcoin-options-hedging/commit/a1712e8a74103ed037cafcf833bbfb284f09d885) | Adjust p-values across hedge comparisons with Holm's method |
| [2024-03-19](https://github.com/Celine9700/bitcoin-options-hedging/commit/1dca3fcb37a9395aa005cfa825b76fc435f069ae) | Pair trailing variance averages with future targets |
| [2024-03-26](https://github.com/Celine9700/bitcoin-options-hedging/commit/33a545f6e139615de5d20960fd01c19d9a0f7d62) | Fit log variance using only completed forecast windows |
| [2024-04-04](https://github.com/Celine9700/bitcoin-options-hedging/commit/d2b6e4b31e41bf951e8a1bc30b82eabdcaf8b1ef) | Update GARCH variance daily and refit every 30 days |
| [2024-04-09](https://github.com/Celine9700/bitcoin-options-hedging/commit/7cc172401e7c9e1fe484de40e5cd8cc90e256250) | Compare variance forecasts with HAR by horizon |

</details>

## License

Copyright 2026 Celine Sana. The [Apache License 2.0](LICENSE) covers the original source code, tests and build scripts, subject to the exclusions below. See [NOTICE](NOTICE) for attribution.

The Apache license excludes documentation, reports, figures, data and third-party material. Third-party materials remain subject to their own terms.

Celine Sana
