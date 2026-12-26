# Hedging bitcoin options with better volatility models

Celine Sana, December 2026

## Question

An option hedge needs a delta, the amount of bitcoin that offsets a small price move. Black's delta holds volatility fixed. Traders know that volatility moves with price, and richer models put a number on that. Do those models leave less risk on real bitcoin options, before and after costs?

## Data

I used every bitcoin option trade in Deribit's public history: 9.27 million trades from 21 November 2024 to 30 November 2026, with no missing days. Each record has the trade price, the exchange's mark price, the index price and the volatility implied by the trade price. The history has nothing before 21 November 2024. Hourly perpetual prices, hourly funding, the volatility index DVOL and official delivery prices also come from Deribit. Realised variance uses five-minute BTCUSDT returns from Binance since 2021, checked against the published digests. BTCUSDT is quoted in Tether, so I use its returns and never its level.

2025 was for choices and 2026 for the test. The late 2024 trades only train the regressions.

**Forward prices.** A trade record doesn't state the forward for its expiry. It does give the volatility for its own price, and only one forward makes the two agree, so I solve for it. Within an eight-hour window these forwards agreed to a few basis points per expiry in the days I inspected.

## Method

**Surface.** At 00:00, 08:00 and 16:00 UTC, I take each contract's last trade in the previous eight hours and get volatility from its mark. Fresher trades count more. Each expiry gets one raw SVI curve with penalties for negative probabilities, falling total variance and wings that are too steep. On a finer grid, 98.5% of the 2026 curves pass all three checks. Heston is fitted to all expiries at once. Median errors in 2026 were 0.3 volatility points for SVI and 2.0 for Heston.

**One-day hedges.** At 16:00, I choose up to three of the most traded contracts in each of 20 buckets of expiry and strike. A position opens at the contract's first trade within two hours. It closes at the trade nearest 24 hours later, within two hours. The option mark and the index come from the same record, so they are never out of step. With *S* for the index and *V* for the option's dollar value, the error is

(V₁ − V₀ − delta × (S₁ − S₀)) / S₀.

**Held to expiry.** Every day at 08:00, I choose contracts about one week and one month from expiry, at three strikes. They run to the official delivery price against the perpetual, with funding, fees and half-spreads. This needs no later option trade, so it can't be biased by which contracts trade again.

**Dollars and bitcoin.** Deribit's options are priced and settled in bitcoin. The dollar delta is N(d₁). A trader who counts in bitcoin needs N(d₁) minus the option's bitcoin price. An inverse perpetual with a fixed dollar size gains exactly in proportion to price when its bitcoin profit is valued at the new price, so the dollar hedge has no extra curvature. Scoring Black's daily hedge in bitcoin, the premium-adjusted delta gave the lower standard deviation in both years: 86 against 88 basis points at one week and 124 against 130 at one month in 2026.

**Statistics.** I average squared errors within a day, then compare days in pairs. Intervals come from 10,000 draws of seven-day blocks. Trades held to expiry overlap, so their blocks are 14 and 42 days. The primary comparison is one model picked on 2025. Eight secondary comparisons share a Holm correction.

## Results

On 2025, no model beat Black. The best was the minimum-variance Heston delta, at 1.0% worse (from 7.5% worse to 5.3% better). The protocol sent it to the test anyway.

On 2026, over 9,909 contracts and 333 days, it was 10.3% worse (30.3% worse to 9.0% better, p = 0.32). It did better than Black on 49% of days. By mean absolute error the two were level: 0.0%, from 6.6% worse to 6.0% better. The large errors made the difference.

| Secondary comparison, 2026 | Squared error removed | p after Holm |
|---|---:|---:|
| SVI, smile moves with price | −20.1% | 0.0008 |
| SVI, local-volatility rule | −0.6% | 1.00 |
| Heston | −24.8% | 0.0008 |
| Regression, 90 days | −19.2% | 0.48 |
| Regression, all past days | 0.0% | 1.00 |
| Chosen model to expiry, one week (variance) | −4.1% | 1.00 |
| Chosen model to expiry, one month (variance) | +7.9% | 1.00 |
| Vega hedge with a second option, after costs | +62.0% | 0.0008 |

**Why sliding the smile fails.** In both years the smile was a poor guide to where volatility went next. Moving the curve with the price raised the average delta by 0.023 in 2026. Lowering it by the same amount was level with Black. The chosen model lowered it by more, 0.039 on average. It was slightly better than Black for strikes below the forward and worse above, though both intervals include zero.

**Where the error comes from.** Gamma accounts for 59% of the variance of Black's one-day error, vega for 48% and theta for 1%. What's left is −8%. Delta models can only reach the part of vega that follows price. A vega hedge with the most central option of the same expiry took the typical error from 27.6 to 11.6 basis points on 7,058 contracts. It cost 10.3 basis points on average.

**After hedge costs.** One-day net standard deviations were 27.8 basis points for Black and 28.8 for the chosen model. For an option seller, the worst 5% of contracts averaged −94 and −100.

**Contracts that never trade again.** Of 19,859 eligible contracts, 11,844 traded within two hours and 9,909 again a day later. For contracts more than 100 days from expiry only 27% did. I rebuilt marks for all of them at exactly 16:00 on both days. The chosen model came out 8.8% worse over all contracts (28.1% worse to 9.7% better) and 2.4% worse over those with no later trade. Where a contract had both, the surface's price was within 3.7 basis points of its own mark, as a standard deviation.

**Forecasts.** Adding DVOL to HAR lowered the loss at every horizon in 2026, by 4% at one day, 11% at seven and 26% at thirty, but no gain survived correction. The option surface's own one-day volatility had the lowest one-day loss in both years, also not significant in 2026.

**Simulated check.** In a simulated Black world, the error falls with the square root of the number of hedges, close to the formula of Derman and Kamal, while costs keep rising.

![Simulated hedging error and cost](reports/simulated.png)

## What could be wrong

- Power. The test was built to see a 9.7% gain with 80% probability. The interval still allows gains up to 9%.
- Concentration. Five days carry 30% of the squared error in 2026. I looked at this after the test.
- Marks. The exchange smooths its marks, and its smoothing could favour one delta. The settlement study doesn't have this problem and also shows no gain, though it has fewer independent periods.
- Entry marks for options held to expiry are rebuilt from the contract's last volatility, since most don't trade at exactly 08:00. All models share the same entry.
- The Heston fit reached a limit in 37% of the 2026 fits. The median pull-back speed was 27 a year, which means it is mostly fitting the shortest expiries. A model with jumps or two factors might hedge better.
- The regressions keep learning during 2026 from outcomes that had already finished. That was in the design.
- The option half-spread is the median distance between trades and marks in 2025. That can understate the cost of trading at size.

## Decision

I would keep Black's delta with the option's own volatility. If the remaining risk matters, the next dollar should go to hedging vega or to hedging more often, not to a richer model for delta. Before trusting the regression on long-dated trades, I would test it on 2027 data with that comparison named first.

## Sources

Black (1976). Heston (1993). Albrecher, Mayer, Schoutens and Tistaert (2007), for the stable form of Heston's formula. Lewis (2000), for the single integral. Andersen (2008), for the simulation. Gatheral and Jacquier (2014), for SVI without arbitrage. Derman and Kamal (1999), for hedging at intervals. Hull and White (2017), for the regression delta. Corsi (2009), for HAR.
