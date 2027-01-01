"""
Phase 6 (part 3): pytest tests for the MCP tools. NO LLM is used here, so these tests are
free, fast and give the same result every time.

What is tested:
    1. Every tool returns numbers that match plain pandas (tools compute correctly).
    2. Errors come back as {"error": ...} and never crash the server.
    3. Every tool output is small (output-size limit).
    4. suggest_next_experiment (Optuna TPE) finds better configs than random search.

Run from the PROJECT ROOT:
    python -m pytest evaluation/test_tools.py -v
    python -m pytest evaluation/test_tools.py -v -s -k random      # also prints the TPE-vs-random table
"""
import itertools
import json
import random
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pytest
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "server"))

from server import mcp_server as tools  # our 8 tool functions (plain Python functions)
import qa_set                       # independent pandas loader

# One test case per experiment. If an experiment was not generated, its tests are skipped.
EXPERIMENTS = [pytest.param(e, marks=pytest.mark.skipif(
    not qa_set.experiment_exists(e), reason=f"{e} has not been generated")) for e in qa_set.EXPERIMENTS]


@lru_cache(maxsize=None)
def table(experiment):
    return qa_set.load_table(experiment)


# ---------------------------------------------------------------------------
# 1) The tools give the same numbers as pandas
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_list_experiments_counts(experiment):
    counts = {e["name"]: e["run_count"] for e in tools.list_experiments()["experiments"]}
    assert counts[experiment] == len(table(experiment))


@pytest.mark.parametrize("experiment", EXPERIMENTS)
@pytest.mark.parametrize("metric", ["accuracy", "f1", "loss"])
def test_best_run_matches_pandas(experiment, metric):
    df = table(experiment)
    names, value = qa_set.best(df, metric, lowest=(metric == "loss"))
    result = tools.best_run(experiment, metric)
    assert result["best_run"]["run_name"] in names
    assert result["best_run"][metric] == pytest.approx(value, abs=1e-4)
    assert result["runs_tied_for_best"] == len(names)


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_list_runs_filter_count_matches_pandas(experiment):
    df = table(experiment)
    expected = int(((df["lr"] < 0.01) & (df["model_type"] == "mlp_large") & (df["f1"] > 0.9)).sum())
    result = tools.list_runs(experiment, filter="lr < 0.01 and model_type == mlp_large and f1 > 0.9")
    assert result["total_matches"] == expected


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_list_runs_sorted_and_limited(experiment):
    result = tools.list_runs(experiment, sort_by="accuracy", limit=1000)     # asks for far too many
    accuracies = [r["accuracy"] for r in result["runs"]]
    assert result["returned"] == len(accuracies) <= tools.MAX_ROWS           # hard cap
    assert accuracies == sorted(accuracies, reverse=True)
    assert result["total_matches"] == len(table(experiment))


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_get_run_details(experiment):
    df = table(experiment)
    row = df.sort_values("run_name").iloc[0]
    result = tools.get_run_details(experiment, row["run_name"])
    assert result["params"]["model_type"] == row["model_type"]
    assert result["params"]["lr"] == pytest.approx(row["lr"])
    assert result["params"]["seed"] == row["seed"]
    assert result["final_metrics"]["accuracy"] == pytest.approx(row["accuracy"], abs=1e-4)
    assert result["metric_history_summary"]["accuracy"]["epochs_logged"] == 10


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_compare_runs_difference(experiment):
    df = table(experiment).sort_values(["accuracy", "run_name"], ascending=[False, True])
    first, second = df.iloc[0], df.iloc[1]
    result = tools.compare_runs(experiment, [first["run_name"], second["run_name"]])
    difference = result["change_from_first_run"]["accuracy"][second["run_name"]]
    assert difference == pytest.approx(second["accuracy"] - first["accuracy"], abs=1e-4)


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_plot_metric_creates_image(experiment):
    names = list(table(experiment).sort_values("run_name")["run_name"].iloc[:3])
    result = tools.plot_metric(experiment, names, "accuracy")
    assert Path(result["image_path"]).exists()
    assert set(result["final_values"]) == set(names)


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_analyze_param_impact(experiment):
    df = table(experiment)
    result = tools.analyze_param_impact(experiment, "accuracy")
    ranking = result["ranking_most_important_first"]
    assert sum(item["rf_importance"] for item in ranking) == pytest.approx(1.0, abs=0.01)
    assert ranking[0]["param"] == qa_set.rf_top_param(df, "accuracy")
    lr_item = next(item for item in ranking if item["param"] == "lr")
    assert lr_item["spearman_rho"] == pytest.approx(float(spearmanr(df["lr"], df["accuracy"]).statistic), abs=1e-3)
    assert lr_item["mean_metric_by_value"]["0.01"] == pytest.approx(df[df["lr"] == 0.01]["accuracy"].mean(), abs=1e-4)


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_suggestion_is_a_new_valid_config(experiment):
    df = table(experiment)
    result = tools.suggest_next_experiment(experiment, "accuracy")
    config = result["suggested_config"]
    for param in tools.TUNABLE_PARAMS:                                        # values must come from the data
        assert config[param] in set(df[param])
    tried = set(zip(df["model_type"], df["lr"], df["batch_size"], df["dataset_version"]))
    assert (config["model_type"], config["lr"], config["batch_size"], config["dataset_version"]) not in tried
    assert result["already_tried"] is False


# ---------------------------------------------------------------------------
# 2) Errors are returned as data, they never crash the server
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("call", [
    lambda: tools.list_runs("no_such_experiment"),
    lambda: tools.list_runs("runs_100", filter="banana > 3"),
    lambda: tools.list_runs("runs_100", filter="accuracy >>> 3"),
    lambda: tools.list_runs("runs_100", filter="model_type > mlp_large"),
    lambda: tools.list_runs("runs_100", sort_by="precision"),
    lambda: tools.best_run("runs_100", metric="precision"),
    lambda: tools.best_run("runs_100", filter="accuracy > 2"),
    lambda: tools.get_run_details("runs_100", "no-such-run"),
    lambda: tools.compare_runs("runs_100", ["only-one-run"]),
    lambda: tools.plot_metric("runs_100", ["no-such-run"], "accuracy"),
    lambda: tools.analyze_param_impact("runs_100", "precision"),
    lambda: tools.suggest_next_experiment("runs_100", filter="accuracy > 2"),
])
def test_errors_are_returned_not_raised(call):
    if not qa_set.experiment_exists("runs_100"):
        pytest.skip("runs_100 has not been generated")
    result = call()
    assert "error" in result and isinstance(result["error"], str) and result["error"]


# ---------------------------------------------------------------------------
# 3) Output size: no tool floods the LLM, even with 1000 runs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_every_tool_output_is_small(experiment):
    df = table(experiment)
    names = list(df.sort_values("run_name")["run_name"].iloc[:5])
    outputs = {
        "list_experiments": tools.list_experiments(),
        "list_runs": tools.list_runs(experiment, limit=1000),
        "get_run_details": tools.get_run_details(experiment, names[0]),
        "best_run": tools.best_run(experiment),
        "compare_runs": tools.compare_runs(experiment, names),
        "plot_metric": tools.plot_metric(experiment, names, "loss"),
        "analyze_param_impact": tools.analyze_param_impact(experiment),
        "suggest_next_experiment": tools.suggest_next_experiment(experiment),
    }
    for name, output in outputs.items():
        size = len(json.dumps(output))
        assert "error" not in output, f"{name} failed: {output}"
        assert size < 8000, f"{name} returned {size} characters (too big)"     # about 2000 tokens


# ---------------------------------------------------------------------------
# 4) Optuna TPE (our suggest_next_experiment) vs random search
# ---------------------------------------------------------------------------
def _biggest_experiment():
    for name in ["runs_1000", "runs_500"]:
        if qa_set.experiment_exists(name):
            return name
    return None


def test_tpe_suggestions_beat_random_search(monkeypatch):
    """
    A fair race. The 'true' accuracy of a configuration = the average accuracy of the real runs
    with that configuration (from MLflow). Both methods start with the SAME 10 random
    configurations and then get 20 more tries. TPE = the real tool `suggest_next_experiment`
    (we only swap the table it reads, so it learns from what it has tried so far).
    Random = picks any configuration not tried yet. Repeated for 30 different starts.
    """
    experiment = _biggest_experiment()
    if experiment is None:
        pytest.skip("needs runs_500 or runs_1000 (enough runs to build the search space)")
    df = table(experiment)
    keys = tools.TUNABLE_PARAMS

    mean_by_config = df.groupby(keys)["accuracy"].mean().to_dict()
    def true_value(config):                                   # a few configs may have no run: fall back
        if config in mean_by_config:
            return mean_by_config[config]
        same = df[(df["model_type"] == config[0]) & (df["lr"] == config[1]) & (df["dataset_version"] == config[3])]
        return same["accuracy"].mean() if len(same) else df["accuracy"].mean()

    space = list(itertools.product(*[sorted(df[p].unique().tolist()) for p in keys]))
    best_possible = max(true_value(c) for c in space)

    def as_table(history):                                    # what the tool would read from MLflow
        rows = [dict(zip(keys, config), run_name=f"sim-{i:03d}", run_id=f"sim-{i:03d}", epochs=10, seed=0,
                     accuracy=value, f1=value, loss=1 - value) for i, (config, value) in enumerate(history)]
        return pd.DataFrame(rows)

    def race(method, seed):
        rng = random.Random(seed)
        history = [(c, true_value(c)) for c in rng.sample(space, 10)]        # same start for both methods
        for _ in range(20):
            tried = {c for c, _ in history}
            if method == "tpe":
                monkeypatch.setattr(tools, "load_runs", lambda experiment, h=list(history): as_table(h))
                suggestion = tools.suggest_next_experiment("simulated", "accuracy")["suggested_config"]
                config = tuple(suggestion[p] for p in keys)
            else:
                config = rng.choice([c for c in space if c not in tried])
            history.append((config, true_value(config)))
        return max(value for _, value in history)

    seeds = range(30)
    tpe = [race("tpe", s) for s in seeds]
    rnd = [race("random", s) for s in seeds]
    result = pd.DataFrame({"seed": list(seeds), "tpe_best": tpe, "random_best": rnd})
    (HERE / "results").mkdir(exist_ok=True)
    result.to_csv(HERE / "results" / "tpe_vs_random.csv", index=False)

    wins = int((result["tpe_best"] > result["random_best"]).sum())
    ties = int((result["tpe_best"] == result["random_best"]).sum())
    print(f"\nTPE vs random search on {experiment} (10 start + 20 tries, 30 repeats)")
    print(f"  best possible accuracy : {best_possible:.4f}")
    print(f"  TPE    mean best found : {result['tpe_best'].mean():.4f}")
    print(f"  random mean best found : {result['random_best'].mean():.4f}")
    print(f"  TPE better in {wins}/30 repeats, equal in {ties}, worse in {30 - wins - ties}")
    assert result["tpe_best"].mean() >= result["random_best"].mean()