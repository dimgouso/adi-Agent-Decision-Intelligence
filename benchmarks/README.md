# ADI on public data

**The scoring implementations agree to numerical precision under matched conventions.** Predicting a national public ballot is a different task. Across 393 held-out ballots, the public points from other voters alone identified the favorite more often than an equal blend of jury and public scores. The evidence checks also have a measurable review cost.

[Summary](results/summary.json) · [Per-case scores and leaders](results/orders.csv) · [Annual results](results/yearly.csv) · [Maximum errors by case](results/parity.csv) · [Input revisions and hashes](sources.json)

## 1. Do independent implementations agree?

The benchmark compares four pairs of score vectors on 405 matrices. Two are published cases, ten are complete finals and 393 reuse a final with a voting country removed. That gives 10,142 option rows including repeats and 40,568 scalar comparisons. The largest absolute difference was **3.33 × 10⁻¹⁶**. The runner fails above 10⁻¹² with zero relative tolerance.

| Independent calculation | ADI counterpart | Matching rule |
|---|---|---|
| [PyMCDM](https://github.com/kotbaton/pymcdm) WSM | `decide()` weighted sum | Select min–max normalization in PyMCDM |
| PyMCDM TOPSIS | `decide()` with TOPSIS | Min–max normalization in both |
| [pyDecision](https://github.com/Valdecy/pyDecision) SAW | `decide()` weighted sum | Translate benefits by subtracting the minimum, costs by subtracting from the maximum. SAW then divides by the range |
| pyDecision TOPSIS | ADI `topsis_score` kernel | Divide each column by its Euclidean norm and reflect cost columns for ADI. This bypasses ADI's default scaling |

All observations have confidence 1. Every alternative is retained and scores are compared by input identity. These cases have no constant columns. Parity covers this arithmetic only. It gives no evidence of superior choices or faster execution.

## 2. How close are the rankings to published results?

All three methods identified the same leader and top-three set as each reference. Lower places differed. Kendall's τ-b measures agreement over the full ranking, accounting for ties.

| Published case | Reference leader | ADI weighted sum | ADI TOPSIS | Vector TOPSIS |
|---|---|---:|---:|---:|
| [Renovation alternatives](https://github.com/pleonardas/mcdm-renovation-ranking) | A9 | 0.745 | 0.782 | 1.000 |
| [HSAUR heptathlon](https://vincentarelbundock.github.io/Rdatasets/doc/HSAUR/heptathlon.html) | Joyner-Kersee | 0.870 | 0.870 | 0.863 |

For renovation, we verified the nine published weights against the rank sums from ten experts and used all eleven alternatives. The target is a spreadsheet TOPSIS ranking based on the same inputs. Its vector normalization helps explain the exact rank match. The experts ranked the criteria. There is no separate assessment of the eventual renovation outcomes.

For the 1988 heptathlon, we assigned the seven events equal weights for 25 athletes. Lower times and higher distances or heights are preferable. The recorded points serve only as the reference. Both rankings depend on the same performances, and the exercise does not reproduce the sport's points formula.

## 3. Can the methods recover a held-out public ballot?

We used the [EurovisionAPI archive](https://github.com/EurovisionAPI/dataset) for ten finals from 2016 through 2026, excluding 2020. These are archived point awards, which may include substitute results. No individual voter records are used. The task reconstructs a missing ballot after the other votes are available. It cannot forecast a future contest.

For each national voter we removed **both** its jury and public points, omitted its own entry if present and recomputed every total and scale. The target was its archived public ballot. We identified entries from the absent self-vote, sorted by country code and checked totals and national point schedules. World votes enter the public totals where available and never serve as a target. The two-criterion methods give each channel weight 0.5. We did no fitting or tuning.

| Method | Favorite match | Top-three overlap | Kendall τ-b |
|---|---:|---:|---:|
| Other public votes only | **30.53%** | **48.43%** | **0.509** |
| Raw sum of both channels | 18.32% | 41.39% | 0.444 |
| ADI weighted sum | 17.81% | 40.03% | 0.433 |
| ADI TOPSIS | 17.30% | 38.59% | 0.426 |
| Vector TOPSIS | 18.07% | 38.76% | 0.433 |
| Other jury votes only | 7.12% | 25.01% | 0.244 |

Each ballot has equal weight here. Favorite match gives fractional credit for tied leaders. Top-three overlap is the expected fraction of three entries in common under independent uniform tie breaking. Predictions are rounded to 12 decimals for ties. Unawarded entries share zero points in the target.

The public-only baseline does best on all three measures. Adding a jury channel changes the objective. Equal representation of two groups can be a reasonable policy choice even when it reduces agreement with one group. In the separate full-finals check, all three multi-criteria methods recovered the raw combined leader in 10/10 finals. That comparison reuses the target inputs and measures aggregation agreement only.

**Dependence matters.** Ballots within a final share most of their inputs. Giving each final equal weight, ADI weighted sum tied public-only on favorite match in four finals and trailed it in six. Its mean gap was −13.15 percentage points. Resampling paired annual differences with replacement 10,000 times gave a central 95% range of −23.20 to −4.58 points (seed 20261213). This describes sensitivity to the ten observed finals. Repeated countries and changing rules also limit independence across years.

## 4. What does the evidence gate catch?

For 2024–2026 we matched 5,448 comparable point records to [eurovision-maps](https://github.com/fortify-flowerdewt/eurovision-maps) by final, voter, recipient and channel. All agreed. The archives may share upstream sources. We used the second archive as one registered origin with assumed quality 1, exact matching and the [default governance thresholds](../docs/GOVERNANCE.md).

**Unmodified inputs.** Coverage was 100% in all three finals. ADI released the 2024 leader and requested review in 2025 and 2026. All three leaders remained first under all four local weight changes (one weight at a time, ±10% relative, then renormalize). In the latter two finals, changes further down the ranking triggered review every time. Applications choosing one winner should distinguish leader stability from stability of the complete order.

**Injected errors.** Each trial changes a single entry's aggregate score in a single channel, resetting to the original before the next trial. The comparator is the unmodified ADI weighted-sum winner.

| Intervention | Trials | Core winner changed | Evidence requested | Human review | Released | Different winner released |
|---|---:|---:|---:|---:|---:|---:|
| Remove one value | 152 | 6 | 152 | 0 | 0 | 0 |
| Replace one nonzero value with zero | 145 | 6 | 145 | 0 | 0 | 0 |
| Repeat that zero in the register too | 145 | 6 | 0 | 116 | 29 | 0 |

When only the request changed, the gate withheld all 297 cases, including 285 in which the core leader stayed the same. With shared errors the consistency check lost its signal. Other review rules withheld 116 cases. All 29 released decisions agreed with the original winner despite containing a wrong value. These tests quantify the cost of abstention under a specified fault model. They cannot establish a real-world failure rate or guarantee source accuracy.

## 5. When should a lower-rank change trigger review?

We reran the same three finals and fault injections with two opt-in policies. Winner scope requires the same unique leader in every local check. The third policy also checks the total points allocated per channel. Each ballot distributes 58 points. The expected total uses the original roster size for each channel before injection, including the world ballot where present. This assumes the roster and allocation rule are correct. We added the totals check after seeing failures in the shared-zero trials. These are exploratory stress tests on reused cases.

| Policy | Unmodified cases sent for review | Evidence requests for request-only errors | Evidence requests for shared zeros | Different winners released for shared zeros | Different winners released for shared swaps |
|---|---:|---:|---:|---:|---:|
| Full order (default) | 2/3 | 297/297 | 0/145 | 0/145 | 1/3 |
| Winner | 0/3 | 297/297 | 0/145 | 5/145 | 3/3 |
| Winner with expected totals | 0/3 | 297/297 | 145/145 | 0/145 | 3/3 |

**Shared swap** deliberately exchanges all scores of the leading two entries in both copies. Every sum remains valid. The local winner stays stable under changes to weights even though the scores belong to someone else. The full-order policy happened to withhold two of these cases due to unrelated changes among the lower ranks. None of the policies identified the swap itself.

Choose the [scope](../docs/GOVERNANCE.md#choosing-a-stability-scope) according to what the application releases. Use separate evidence to verify attribution. A decrease in review volume alone says little about reliability.

## 6. Can two publishers confirm the same claim?

We repeated the three clean finals and the three identity swaps from section 5. All runs used winner scope and expected totals. We simulated a second publisher by copying the mirror's values under a new origin. Each swap changed the request and both publications together. The upstream relationships here are controlled assumptions. They do not describe the actual provenance of the archives.

| Evidence configuration | Clean leaders released | Different winners released after swap | Swaps with detected disagreement |
|---|---:|---:|---:|
| Two different origin labels, no graph | 3/3 | 3/3 | 0/3 |
| Two publishers with a common upstream sheet | 0/3 | 0/3 | 0/3 |
| One publisher with unknown provenance | 0/3 | 0/3 | 0/3 |
| Both publishers share the claim's source | 0/3 | 0/3 | 0/3 |
| Linked publishers plus a simulated observer | 3/3 | 0/3 | 3/3 |
| Copies incorrectly declared as independent | 3/3 | 3/3 | 0/3 |

All scenarios required two supporting groups except the shared-claim scenario. That scenario required just one to isolate whether a copy could confirm its own input. The two linked publishers supplied zero groups there. With two linked publications alone and no claim link, the graph yielded one group. ADI requested more evidence on both clean and changed inputs. This is abstention due to insufficient corroboration.

The observer control uses the unmodified pre-injection values as a simulated separate record. Each swap contradicted the observer in four cells, covering two entrants and two channels. This isolates the behavior of the gate under a known discrepancy. No third independent archive was obtained. The three reused finals cannot estimate the reliability of real operators' provenance labels. [See the graph rules and host example](../docs/GOVERNANCE.md#source-independence).

## Reproduce from a checkout

Use a fresh virtual environment. The optional runner executes selected upstream Python modules. Review the [pinned files](sources.json) first. The ordinary ADI package and test suite need no downloads of benchmark inputs.

```bash
python -m pip install -e ".[benchmark]"
python -m benchmarks.sources
python -m benchmarks.run
```

The first module fetches missing files from GitHub by commit and checks SHA-256 for all 30 inputs. A digest mismatch stops execution. The second verifies the cache again and runs offline. It imports the unmodified scoring modules directly, so use an environment without separately installed PyMCDM or pyDecision packages. Generated tables replace the four files under `benchmarks/results/`. Source data and third-party Python files remain in the ignored local cache and retain their upstream terms.

The recorded run used Python 3.13.3, NumPy 2.2.6, SciPy 1.17.0, Pydantic 2.12.5, pandas 2.3.3 and Matplotlib 3.10.8. Library versions and hardware can affect last-place digits. See [problem construction](problems.py) and [the evaluation code](run.py) for exact conventions.

## ADI 2.0 audits

Run `python -m benchmarks.dominance` for the governance grid and `python -m benchmarks.routing` for offline held-out selection. The latter uses [published model scores and costs](routing.csv) from [RouterBench Table 1](https://arxiv.org/html/2403.12031v1) and [LLMRouterBench Tables 5 and 6](https://arxiv.org/html/2601.07206v1). The [draft manuscript](../docs/PAPER.md) details units, exclusions, assumptions, scale sensitivity and the historical comparison. No original prompts or model responses are included.
