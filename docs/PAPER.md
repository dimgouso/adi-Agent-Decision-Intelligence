# ADI: Evidence-Aware Robust Decision Intelligence for Autonomous AI Agents under Preference and Information Uncertainty

**Working manuscript for review · ADI 2.0 · 13 December 2026**

## Abstract

An agent choosing between suppliers or language models can face uncertainty about the measurements, the user's priorities, and the origins of the evidence. We implement a decision procedure that separates these three issues. It uses monotone utility functions, finite preference hypotheses, joint scenarios, interval bounds and a separate evidence check. An exhaustive two-criterion audit identified 209 instances of a dominated alternative ranking first across two earlier scoring policies. The revised policies produced zero such outcomes on the same grid. In a separate leave-one-task-out analysis of published results for 17 tasks, interactive elicitation attained the same mean regret as observing a simulated preference weight directly. Its selections incurred higher reported costs than a prior-based expected-utility rule. Static minimax regret did not outperform that rule on average. These results concern aggregate model selection and simulated preferences. The evaluation does not establish performance in autonomous deployment.

## 1. Research questions and scope

When can a rule designed to reward caution or exploration actually reverse an unambiguous comparison? When the user has several plausible preference profiles, how much can a single answer improve a choice? Can a threshold fitted to historical tasks prevent large losses on new ones?

Minimax regret and utility elicitation have an established literature [1]. Selective prediction motivates reporting risk jointly with coverage [2]. The contribution here is a reproducible integration of these decision rules with evidence checks and a set of falsifiable examples. We claim no new general solution to preference elicitation.

## 2. Model

Let $A$ be the options meeting every declared hard limit across every included scenario. A scenario $s$ specifies a joint configuration of readings, with optional independent intervals inside that configuration. A profile $p$ has nonnegative weights summing to one. Each criterion has a fixed, monotone, piecewise-linear utility function $u_k$ with values in $[0,1]$. A decreasing function represents cost. Additive separability is an assumption.

$$
U(a,s,p)=\sum_k w_{pk} u_k(x_{ask}).
$$

A raw interval maps to two utility endpoints. Sorting the transformed endpoints works for either curve direction. Write $L$ and $H$ for the resulting lower and upper additive utilities. For the finite set of scenarios and profiles the implemented worst-case loss is

$$
R(a)=\max_{s,p}\max\left(\{0\}\cup\{H(b,s,p)-L(a,s,p)\mid b\in A,\ b\ne a\}\right).
$$

**Why the bound is exact here.** Fix a distinct rival and a scenario-profile pair. By nonnegative weights and monotonicity, the rival can simultaneously attain every favorable endpoint while the chosen option attains every unfavorable endpoint within the independent box. Taking a finite maximum preserves attainability. The self-comparison is identically zero. If readings share a latent cause, this box may include impossible pairs of outcomes. Represent that dependence with separate joint scenarios or interpret the bound conservatively.

An option is removed from the potential winners if another option's worst values weakly exceed its best values on every active dimension in every scenario, with a strict advantage somewhere. The resulting winner minimizes $R$. Fixed utility scales preserve each existing utility when a rival enters. Regret can still change if the rival improves the attainable frontier. Tied minima within $10^{-12}$ never authorize an arbitrary choice.

### 2.1 Information and interaction

For point readings, independent discrete priors on worlds and profiles give expected utilities. For a signal $Z$, the expected value of information in utility units is

$$
\operatorname{VOI}(Z)=\sum_z P(z)\max_a E[U(a)\mid z]-\max_a E[U(a)].
$$

ADI calculates this quantity for a perfect observation of the world and for each candidate binary question. Feasibility stays fixed across observations in this calculation. With nondegenerate utility intervals, no within-interval density is assumed and the expectation fields are unavailable. A likelihood update multiplies each prior by the supplied likelihood and normalizes. Positive likelihoods retain hypotheses in the worst case even if their probability becomes small.

For a proposed weight threshold, partition the profiles into two nonempty groups. Compute the minimax regret in each group and take the larger residual. Among thresholds between successive distinct weights, choose the smallest such residual, breaking ties by expected information gain when defined and then by criterion name and threshold. Compare the reduction, net of question cost, with the corresponding reduction for identifying the joint scenario, net of verification cost. This is a one-step policy. It can miss useful sequences with no immediate gain.

Missing values trigger verification. A unique winner within budget permits a provisional decision. Otherwise a beneficial question or scenario check takes priority. Unresolved intervals above budget prompt a request for narrower measurements without a guaranteed benefit. Remaining ties or uneconomic interventions lead to abstention. The optional agent gate requires a compatible governed recommendation, matching measurements, supporting observations, and compliance with hard thresholds. Source independence relies on a host-supplied lineage graph [5]. Scenarios beyond the baseline remain host assumptions.

### 2.2 Implementation and checks

For $S$ scenarios, $P$ profiles, $N$ options and $K$ criteria, pairwise checks and regret take $O(SN^2(K+P)+SPNK)$ time after curve evaluation. Sweeping sorted thresholds takes $O(KP(N+\log P))$ after scenario reduction. Peak numerical storage includes $O(SN(K+P))$ elements. A test independently enumerates every corner in ten random six-dimensional boxes. The interactive example is compared with Python over 503 inputs, including 500 seeded random configurations.

## 3. Evaluation

### 3.1 Dominance

We enumerated all distinct comparable pairs on $\{0,1,\ldots,10\}^2$ with equal weights, equal confidence, identical scales and supported observations. The superior vector always had label A. Running the same harness against [the earlier implementation](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/tree/b6019b1a71da31dae3d7cf81040e1b91e9926f08) and ADI 2.0 yielded the following counts. Each row covers 4,235 pairs per version.

| Policy | Earlier weaker first | Earlier weaker released | Earlier ties | Revised weaker first | Revised weaker released | Revised ties |
|---|---:|---:|---:|---:|---:|---:|
| Balanced | 0 | 0 | 0 | 0 | 0 | 0 |
| Risk averse | 184 | 104 | 0 | 0 | 0 | 0 |
| Exploratory | 25 | 19 | 30 | 0 | 0 | 0 |

For a base score $s$, the risk rule now blends $s$ with the smaller of $s$ and its weakest active input using mixing weight $f/(1+f)$. Both terms are monotone in the complete benefit inputs. The exploratory score is $s+fs(M-s)$ for batch maximum $M$ and $0\le f\le1$. Its derivative for a fixed batch is bounded below by $1-fM\ge0$. This adjustment can narrow gaps and leave the leader unchanged. The grid tests alone do not prove global behavior under different evidence, penalties, constraints or nonmonotone fuzzy transformations.

### 3.2 Held-out model selection

[The input table](../benchmarks/routing.csv) contains 77 model-task rows from RouterBench [3, Table 1, oracle excluded] and 129 from LLMRouterBench [4, Tables 5 and 6, performance–cost setting]. We divided the latter performance percentages by 100. GPT-5-Chat lacked a score for Tau2. Restricting that suite to models available on all ten tasks yielded 120 rows. The complete comparison used **197 rows**, with 11 models on seven tasks and 12 on ten. The model pool uses availability across tasks. Held-out scores and costs never enter the choice function.

We held out each task in turn, using the other tasks within its suite as equally probable scenarios. We used published task performance $q$ and affordability $1/(1+c/b)$, with $b=1$ for RouterBench and $b=10$ for LLMRouterBench. The scales are illustrative choices. RouterBench reports task costs and LLMRouterBench labels Table 6 in dollars per million tokens. Raw costs are meaningful only within a suite. Performance aggregates heterogeneous scoring protocols.

Three equally likely user profiles assign quality weights 0.50, 0.75 or 0.95 and the remaining weight to affordability. For every held-out task and profile we compute the difference between the best attainable utility on that task and the chosen model's utility. Tables report unweighted means over task-profile pairs, with maximum individual regret in the last column. A shared task induces dependence across profiles and folds share training examples. These are descriptive contrasts.

Cheapest minimizes mean raw cost. Quality maximizes mean performance. Weighted and fixed-ideal TOPSIS use weight 0.75 on quality and training means of the two transformed features. Bayes maximizes prior expected utility. Minimax minimizes the maximum loss over training scenarios and profiles. Active uses a single scenario of training means and a zero loss budget, asking binary questions with truthful simulated answers. Known weight maximizes training mean utility at the simulated weight. These last two methods receive extra preference information. All methods returned choices for every evaluated pair.

#### RouterBench

| Method | Performance | Reported cost | Mean regret | Max regret |
|---|---:|---:|---:|---:|
| Cheapest | .5491 | .123 | .1466 | .3538 |
| Quality | .8339 | 7.578 | .1016 | .2724 |
| Weighted | .6721 | .450 | .0964 | .3054 |
| TOPSIS | .7514 | 7.233 | .1248 | .3054 |
| Bayes | .6764 | .449 | .0930 | .3054 |
| Minimax | .6791 | .493 | .0942 | .3054 |
| Active | .7272 | 2.798 | .0451 | .2355 |
| Known weight | .7272 | 2.798 | .0451 | .2355 |

#### LLMRouterBench

| Method | Performance | Reported cost | Mean regret | Max regret |
|---|---:|---:|---:|---:|
| Cheapest | .4332 | 1.623 | .1391 | .5755 |
| Quality | .6562 | 41.632 | .1237 | .4452 |
| Weighted | .5215 | 2.253 | .0800 | .2812 |
| TOPSIS | .6562 | 41.632 | .1237 | .4452 |
| Bayes | .5508 | 2.193 | .0570 | .2675 |
| Minimax | .5276 | 3.051 | .0902 | .2675 |
| Active | .5762 | 15.359 | .0404 | .2334 |
| Known weight | .5762 | 15.359 | .0404 | .2334 |

### 3.3 Interaction, sensitivity and abstention

Active required a mean of 1.476 questions on RouterBench and 1.067 on LLMRouterBench. The improvement relative to Bayes combines preference information and the objective used after questioning. It came with substantially higher raw cost. Halving and doubling $b$ yielded active mean regrets of .0454 and .0424 for RouterBench, and .0324 and .0400 for LLMRouterBench. Bayes had lower mean regret than static minimax in all six suite-scale combinations.

Thresholding training minimax regret yielded the following selective results. Risk is mean held-out regret conditional on an accepted choice. Dashes denote undefined risk.

| Budget | RouterBench coverage | Risk | LLMRouterBench coverage | Risk |
|---|---:|---:|---:|---:|
| .05 | 0/7 | — | 0/10 | — |
| .10 | 1/7 | .2313 | 0/10 | — |
| .15 | 3/7 | .1656 | 0/10 | — |
| .20 | 7/7 | .0942 | 0/10 | — |
| .25 | 7/7 | .0942 | 10/10 | .0902 |

The sole task accepted at .10 had mean loss .2313. The finite-scenario bound does not transfer automatically to new tasks. Selecting only historically favorable cases can increase held-out risk.

## 4. Limitations and next experiment

The aggregate tables cannot evaluate per-prompt routing, latency, within-task error dependence or actual token spend. The original task metrics, price conventions, completeness filter and chosen scales restrict generalization. The small number of tasks precludes strong inferential claims. The routing experiment evaluates the optimizer separately from source validation. The synthetic grid establishes neither the reliability of real provenance declarations nor the frequency of dominance failures in deployment. Users with noisy or changing preferences may require more interaction. The active experiment assigns zero interaction cost.

A prospective evaluation should freeze prices, utility scales and profile priors on a development partition, retain raw prompt identifiers for grouped holdout, compare against a fixed question order at equal interaction cost and measure abstentions, latency and realized expenditure. Include missing and shared-source observations and randomize which option is named first. Use a separate calibration partition before interpreting a threshold as a risk guarantee.

## 5. Reproducibility

From a repository checkout with development dependencies installed, run the following commands. The archived audit uses the current harness with the historical implementation in an isolated directory.

```sh
python -m benchmarks.dominance
python -m benchmarks.routing
python -m pytest -q
old=$(mktemp -d)
git archive b6019b1 adi | tar -xf - -C "$old"
cp benchmarks/dominance.py "$old/"
mkdir "$old/results"
(cd "$old" && PYTHONPATH=. python dominance.py)
diff "$old/results/dominance.json" benchmarks/results/dominance_v1.json
```

[Per-fold choices](../benchmarks/results/routing_folds.csv) · [Full metrics](../benchmarks/results/routing.json) · [Scale sensitivity](../benchmarks/results/routing_scales.json) · [Previous audit](../benchmarks/results/dominance_v1.json) · [Current audit](../benchmarks/results/dominance.json)

## References

1. Boutilier, C., Patrascu, R., Poupart, P., and Schuurmans, D. (2006). [Constraint-based optimization and utility elicitation using the minimax decision criterion](https://www.sciencedirect.com/science/article/pii/S0004370206000245). Artificial Intelligence.
2. Geifman, Y., and El-Yaniv, R. (2019). [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html). ICML.
3. [RouterBench, arXiv 2403.12031v1](https://arxiv.org/html/2403.12031v1). Table 1.
4. [LLMRouterBench, arXiv 2601.07206v1](https://arxiv.org/html/2601.07206v1). Tables 5 and 6.
5. [ADI source independence and governance protocol](GOVERNANCE.md#source-independence). Implementation documentation.

**Preparation note.** AI assistance was used to develop code, assemble reported measurements, run analyses and draft the text. Independent author review, source verification and venue-specific disclosures remain necessary before submission.
