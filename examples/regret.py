"""A supplier decision, followed by one active preference question."""

from pathlib import Path
from adi.robust import Plan, analyze, answer

if __name__ == "__main__":
    plan = Plan.model_validate_json(Path(__file__).with_suffix(".json").read_bytes())
    print(analyze(plan).model_dump_json(indent=2))
    plan.regret_budget = 0.1
    question = analyze(plan).query
    print(f"Is the weight on {question.criterion} at least {question.threshold:.0%}?")
    for response in [True, False]:
        updated = answer(plan, question, at_least=response)
        print(response, analyze(updated).best_option)
