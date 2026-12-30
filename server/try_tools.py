"""
Quick manual test of the 4 tools WITHOUT any LLM.
Run from the project root:   python server/try_tools.py
"""
import json

from mcp_server import best_run, get_run_details, list_experiments, list_runs


def show(title, result):
    print(f"\n=== {title} ===")
    print(json.dumps(result, indent=2))


show("1) list_experiments", list_experiments())

show("2) list_runs: f1 > 0.9 and lr < 0.01, top 3 by accuracy",
     list_runs("runs_100", filter="f1 > 0.9 and lr < 0.01", limit=3))

best = best_run("runs_100", metric="accuracy")
show("3) best_run by accuracy", best)
show("4) best_run by loss (lowest is best)", best_run("runs_100", metric="loss"))
show("5) best_run among batch_size == 32", best_run("runs_100", filter="batch_size == 32"))

show("6) get_run_details of the best run",
     get_run_details("runs_100", best["best_run"]["run_name"]))

big = list_runs("runs_100", limit=500)
print(f"\n=== 7) output size limit === asked for 500 rows, got {big['returned']} "
      f"(total_matches = {big['total_matches']})")

show("8) error: bad column", list_runs("runs_100", filter="banana > 3"))
show("9) error: wrong experiment name", list_runs("nope"))