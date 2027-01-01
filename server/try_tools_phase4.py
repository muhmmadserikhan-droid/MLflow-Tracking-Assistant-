"""
Quick manual test of the 4 advanced tools WITHOUT any LLM.
Run from the project root:   python server/try_tools_phase4.py
"""
import json

from mcp_server import (analyze_param_impact, compare_runs, list_runs,
                        plot_metric, suggest_next_experiment)


def show(title, result):
    print(f"\n=== {title} ===")
    print(json.dumps(result, indent=2))


# take the 3 best runs of runs_100 as test material
names = [r["run_name"] for r in list_runs("runs_100", limit=3)["runs"]]
print("Using runs:", names)

show("1) compare_runs: the top 3 runs", compare_runs("runs_100", names))
show("2) plot_metric: accuracy of the top 3 runs", plot_metric("runs_100", names, "accuracy"))
show("3) analyze_param_impact: accuracy", analyze_param_impact("runs_100", "accuracy"))
show("4) suggest_next_experiment: accuracy, clean data only",
     suggest_next_experiment("runs_100", "accuracy", filter="dataset_version == v1"))
show("5) suggest_next_experiment: loss (lowest is best)",
     suggest_next_experiment("runs_100", "loss"))
show("6) error: only one run to compare", compare_runs("runs_100", names[:1]))
show("7) error: unknown run name", plot_metric("runs_100", ["nope-0001"])) 