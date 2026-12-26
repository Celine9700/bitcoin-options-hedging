# Mistakes I found in my own work

All of these were found and fixed on 2025 data or on invented test data, before 2026 was scored. The test period was scored once and never rerun.

| What was wrong | What caught it | Fix |
|---|---|---|
| The scoring dropped one 2025 contract because its closing mark had no implied volatility. That is a choice based on the outcome. It moved Black's typical error from 24.11 to 24.06 basis points | `recheck.py`, which rebuilds the result from raw trades and didn't match | Closing volatility is now needed only for the gamma, vega and theta split. The two scripts agree to twelve digits |
| A fitted SVI curve could cross the next expiry's curve between two points of the checking grid, by about 0.00001 of variance | The C++ test "the fit respects the later expiry" | The grid is three times finer near the forward price, where curves bend |
| The variance regressions worked in levels. On a quiet day one could forecast almost no variance, and its average loss came out at 45 when the others were near 0.4 | Reading the first 2025 forecast scores | The regressions now work in logs, which can't go to zero or below |
| The Heston integral ran far past the point where it mattered, because the stopping rule ignored part of the integrand. One year of fits hadn't finished after 20 minutes | Timing the first full run | The rule now uses the whole integrand. The published reference prices still match to 1e-10 |
| Two copies of the downloader could write the same temporary file. One crashed when they met | The crash | Each copy names its own temporary file. I then read every daily file and checked its dates |
| A long surface run stopped partway with no message and lost its work | The missing output | Fits are saved in batches and a rerun picks up where it stopped |
| The invented market in the no-lookahead test took its index price from the next trade instead of the last one, so the test failed | The test itself | The invented index now uses the last trade. The study's own code didn't have this problem |

Two checks passed the first time and are worth keeping: Heston prices against Alan Lewis's published values, and Heston deltas against bumped prices from a separate formula.
