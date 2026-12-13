"""Offline, leave-one-task-out model selection from published aggregate tables."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from adi.core.mcda import topsis_score
from adi.robust import Plan, analyze, answer

ROOT = Path(__file__).parent
SCALE = {"RouterBench": 1, "LLMRouterBench": 10}
WEIGHTS = (0.50, 0.75, 0.95)
BUDGETS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 1.0)


def load(path):
    tables = defaultdict(lambda: defaultdict(dict))
    with path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            models = tables[row["suite"]][row["task"]]
            model = row["model"]
            score, cost = float(row["performance"]), float(row["reported_cost"])
            if model in models or not 0 <= score <= 1 or not 0 <= cost < float("inf"):
                raise ValueError(f"Bad or duplicate row {row}")
            models[model] = (score, cost)
    return tables


def fit(train, models, scale):
    """Only training tasks enter this function. Ties in simple baselines use name order."""
    worlds = {}
    for task, rows in train.items():
        values = {m: dict(quality=rows[m][0], economy=1 / (1 + rows[m][1] / scale)) for m in models}
        worlds[task] = dict(values=values, probability=1 / len(train))
    features = {
        m: {k: mean(w["values"][m][k] for w in worlds.values()) for k in ("quality", "economy")}
        for m in models
    }
    matrix = np.array([[v["quality"], v["economy"]] for v in features.values()])
    plan = Plan(
        curves={k: [(0, 0), (1, 1)] for k in ("quality", "economy")},
        worlds=worlds,
        regret_budget=1,
        profiles={
            str(w): dict(weights=dict(quality=w, economy=1 - w), probability=1 / len(WEIGHTS))
            for w in WEIGHTS
        },
    )
    result = analyze(plan)
    weights = np.array([0.75, 0.25])
    static = {
        "cheapest": min(models, key=lambda m: mean(r[m][1] for r in train.values())),
        "quality": models[matrix[:, 0].argmax()],
        "weighted": models[(matrix @ weights).argmax()],
        "topsis": models[topsis_score(matrix, weights, fixed_ideals=True).argmax()],
        "bayes": max(models, key=result.expected_utility.get),
        "minimax": result.best_option,
    }
    # Isolate preference uncertainty in a separate experiment on training means.
    data = plan.model_dump()
    data["worlds"] = {"mean": dict(values=features, probability=1)}
    data["regret_budget"] = 0
    base = Plan.model_validate(data)
    choices = {}
    for w in WEIGHTS:
        current, questions = base, 0
        out = analyze(current)
        while out.action == "ASK":
            q = out.query
            yes = current.profiles[str(w)].weights[q.criterion] >= q.threshold
            current = answer(current, q, at_least=yes)
            questions += 1
            out = analyze(current)
        choices[w] = (out.best_option, questions, models[(matrix @ np.array([w, 1 - w])).argmax()])
    return static, choices, result.regret.get(result.best_option)


def summarize(rows):
    if not rows:
        return None
    worst = defaultdict(float)
    for row in rows:
        worst[row["task"]] = max(worst[row["task"]], row["regret"])
    return {
        **{
            k: round(mean(row[k] for row in rows), 6) if rows[0][k] is not None else None
            for k in ("performance", "reported_cost", "regret", "questions")
        },
        "mean_task_worst": round(mean(worst.values()), 6),
        "worst": round(max(worst.values()), 6),
    }


def run(path=ROOT / "routing.csv", *, scale_factor=1.0):
    summary, details = {}, []
    for suite, table in load(path).items():
        scale = SCALE[suite] * scale_factor
        models = sorted(set.intersection(*(set(r) for r in table.values())))
        by_method = defaultdict(list)
        for task, test in sorted(table.items()):
            train = {k: v for k, v in table.items() if k != task}
            static, active, bound = fit(train, models, scale)
            for w in WEIGHTS:
                utilities = {m: w * test[m][0] + (1 - w) / (1 + test[m][1] / scale) for m in models}
                for method, model in {
                    **static,
                    "known_weight": active[w][2],
                    "active": active[w][0],
                }.items():
                    data = dict(
                        suite=suite,
                        task=task,
                        method=method,
                        quality_weight=w,
                        model=model,
                        questions=active[w][1]
                        if method == "active"
                        else (None if method == "known_weight" else 0),
                        train_worst=bound if method == "minimax" else None,
                    )
                    if model is not None:
                        data.update(
                            performance=test[model][0],
                            reported_cost=test[model][1],
                            regret=max(utilities.values()) - utilities[model],
                        )
                        by_method[method].append(data)
                    details.append(data)

        def report(rows):
            return {
                "coverage": round(len(rows) / (len(table) * len(WEIGHTS)), 6),
                "conditional": summarize(rows),
            }

        summary[suite] = dict(
            tasks=len(table),
            models=len(models),
            rows=sum(map(len, table.values())),
            excluded=sorted(set.union(*(set(r) for r in table.values())) - set(models)),
            methods={k: report(v) for k, v in by_method.items()},
            risk_coverage={
                str(b): report([r for r in by_method["minimax"] if r["train_worst"] <= b + 1e-12])
                for b in BUDGETS
            },
        )
    return summary, details


if __name__ == "__main__":
    summary, details = run()
    root = ROOT / "results"
    sensitivity = {}
    for factor in (0.5, 1.0, 2.0):
        scores = run(scale_factor=factor)[0]
        sensitivity[str(factor)] = {
            suite: {
                method: val["conditional"]["regret"] if val["conditional"] else None
                for method, val in item["methods"].items()
            }
            for suite, item in scores.items()
        }
    (root / "routing_scales.json").write_text(json.dumps(sensitivity, indent=2) + "\n")
    (root / "routing.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (root / "routing_folds.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(dict.fromkeys(k for row in details for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(details)
    for suite, result in summary.items():
        print(suite, result["excluded"])
        for method, values in result["methods"].items():
            print(method, values["coverage"], list(values["conditional"].values()))
        print(
            [
                (b, v["coverage"], (v["conditional"] or {}).get("regret"))
                for b, v in result["risk_coverage"].items()
            ]
        )
