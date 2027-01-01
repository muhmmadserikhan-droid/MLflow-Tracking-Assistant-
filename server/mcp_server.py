"""
Phase 3: MCP server with the 4 core tools.

    list_experiments  -> what experiments exist?
    list_runs         -> filter + sort runs (size-limited)
    get_run_details   -> everything about ONE run
    best_run          -> best run for a metric

Golden rule: the LLM decides, this server computes, MLflow holds the data.
IMPORTANT: a stdio MCP server must NEVER print() to the screen. Stdout is the
channel used to talk to the LLM, so a stray print would break the protocol.
"""
import logging
import operator
import os
import re
from pathlib import Path
from typing import cast

import matplotlib
matplotlib.use("Agg")                  # draw to image files only (a server has no screen)
import matplotlib.pyplot as plt
import mlflow
import optuna
import pandas as pd
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from mlflow.tracking import MlflowClient
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

# ---------------------------------------------------------------------------
# Setup: always work from the project root, so "sqlite:///mlflow.db" is found
# no matter where the server is started from.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
load_dotenv(PROJECT_ROOT / ".env")
logging.getLogger("mlflow").setLevel(logging.WARNING)
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

mcp = FastMCP("mlflow-assistant", log_level="WARNING")   # WARNING = no noisy INFO lines in the chat

# ---------------------------------------------------------------------------
# Constants (these match what Phase 2 logged)
# ---------------------------------------------------------------------------
MAX_ROWS = 20                                   # no tool ever returns more rows than this
PARAM_COLUMNS = ["model_type", "lr", "batch_size", "dataset_version", "epochs", "seed"]
NUMERIC_PARAMS = ["lr", "batch_size", "epochs", "seed"]
METRIC_COLUMNS = ["accuracy", "f1", "loss"]
SHOW_COLUMNS = ["run_name", "model_type", "lr", "batch_size", "dataset_version",
                "accuracy", "f1", "loss"]       # short list = fewer tokens
OPERATORS = {">=": operator.ge, "<=": operator.le, "==": operator.eq,
             "!=": operator.ne, ">": operator.gt, "<": operator.lt}


# ---------------------------------------------------------------------------
# Helper functions (not tools: the LLM cannot call these)
# ---------------------------------------------------------------------------
def load_runs(experiment):
    """Read all runs of an experiment into a clean pandas table."""
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        names = [e.name for e in mlflow.search_experiments() if e.name != "Default"]
        raise ValueError(f"Experiment '{experiment}' not found. Available experiments: {names}")
    raw = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    if raw.empty:
        raise ValueError(f"Experiment '{experiment}' has no runs.")

    df = pd.DataFrame({"run_id": raw["run_id"], "run_name": raw["tags.mlflow.runName"]})
    for col in PARAM_COLUMNS:
        df[col] = raw[f"params.{col}"]
    for col in METRIC_COLUMNS:
        df[col] = raw[f"metrics.{col}"]
    # MLflow stores params as TEXT ("0.01"). Convert to numbers so "lr < 0.01" works.
    for col in NUMERIC_PARAMS:
        df[col] = pd.to_numeric(df[col])
    return df


def apply_filter(df, filter_text):
    """
    Safe mini filter language: 'column operator value' joined by 'and'.
    Example: "f1 > 0.9 and lr < 0.01 and model_type == mlp_large"
    We parse it ourselves (no eval/query) so the LLM can never run code.
    """
    if not filter_text or not filter_text.strip():
        return df
    valid_columns = ["run_name"] + PARAM_COLUMNS + METRIC_COLUMNS
    for part in re.split(r"\s+and\s+", filter_text.strip(), flags=re.IGNORECASE):
        match = re.match(r"^\s*(\w+)\s*(>=|<=|==|!=|>|<)\s*(.+?)\s*$", part)
        if not match:
            raise ValueError(f"Cannot read condition '{part}'. Use 'column operator value' joined "
                             f"by 'and', for example: f1 > 0.9 and lr < 0.01")
        column, op, value = match.groups()
        if column not in valid_columns:
            raise ValueError(f"Unknown column '{column}'. Valid columns: {valid_columns}")
        value = value.strip("'\"")
        if pd.api.types.is_numeric_dtype(df[column]):
            try:
                value = float(value)
            except ValueError:
                raise ValueError(f"Column '{column}' is numeric but got '{value}'.")
        elif op not in ("==", "!="):
            raise ValueError(f"Column '{column}' is text, so only == and != are allowed.")
        df = df[OPERATORS[op](df[column], value)]
    return df


def to_records(df):
    """Turn a table into a short list of plain dicts (rounded = fewer tokens)."""
    return df[SHOW_COLUMNS].round(4).to_dict("records")


def native(value):
    """numpy number -> normal Python number (so it converts to JSON)."""
    return value.item() if hasattr(value, "item") else value


# ---------------------------------------------------------------------------
# The 4 MCP tools. The docstring is what the LLM reads to decide when to use
# a tool, so we write it carefully.
# ---------------------------------------------------------------------------
@mcp.tool()
def list_experiments() -> dict:
    """List all MLflow experiments and how many runs each one has.
    Call this first when you do not know which experiment names exist."""
    experiments = []
    for exp in mlflow.search_experiments():
        count = len(mlflow.search_runs(experiment_ids=[exp.experiment_id]))
        if count > 0:                           # hide the empty "Default" experiment
            experiments.append({"name": exp.name, "run_count": count})
    experiments.sort(key=lambda e: e["run_count"])
    return {"experiments": experiments}


@mcp.tool()
def list_runs(experiment: str, filter: str = "", sort_by: str = "accuracy",
              ascending: bool = False, limit: int = 10) -> dict:
    """List runs of one experiment, with optional filtering and sorting.

    Args:
        experiment: experiment name, e.g. "runs_100".
        filter: optional conditions joined by 'and'. Format: column operator value.
            Columns: run_name, model_type, lr, batch_size, dataset_version, epochs,
            seed, accuracy, f1, loss. Operators: > < >= <= == !=.
            Example: "f1 > 0.9 and lr < 0.01 and model_type == mlp_large".
        sort_by: column to sort by (default accuracy).
        ascending: False = highest first (default), True = lowest first.
        limit: how many runs to return (default 10, maximum 20).

    Returns total_matches (how many runs matched) and at most `limit` runs.
    """
    try:
        df = apply_filter(load_runs(experiment), filter)
        if sort_by not in SHOW_COLUMNS:
            raise ValueError(f"Cannot sort by '{sort_by}'. Valid columns: {SHOW_COLUMNS}")
        limit = max(1, min(limit, MAX_ROWS))
        shown = df.sort_values([sort_by, "run_name"], ascending=[ascending, True]).head(limit)
        result = {"experiment": experiment, "filter": filter or "none",
                  "sorted_by": sort_by, "total_matches": len(df),
                  "returned": len(shown), "runs": to_records(shown)}
        if len(df) > len(shown):
            result["note"] = f"Only the first {len(shown)} of {len(df)} matching runs are shown."
        return result
    except ValueError as error:
        return {"error": str(error)}


@mcp.tool()
def get_run_details(experiment: str, run: str) -> dict:
    """Get everything about ONE run: parameters, final metrics, a short summary of
    how each metric changed over the epochs, and tags.

    Args:
        experiment: experiment name, e.g. "runs_100".
        run: the run_name (e.g. "mlp_large-0042") as shown by list_runs or best_run.
    """
    try:
        df = load_runs(experiment)
        if not run.strip():
            raise ValueError("Please give a run name, e.g. 'mlp_large-0042'.")
        match = df[(df["run_name"] == run) | (df["run_id"].str.startswith(run))]
        if match.empty:
            raise ValueError(f"Run '{run}' not found in '{experiment}'. Use list_runs to see run names.")
        if len(match) > 1:
            raise ValueError(f"'{run}' matches {len(match)} runs. Give the full run name.")
        row = match.iloc[0]

        client = MlflowClient()
        info = client.get_run(row["run_id"])
        history = {}
        for metric in METRIC_COLUMNS:
            points = sorted(client.get_metric_history(row["run_id"], metric), key=lambda m: m.step)
            values = [p.value for p in points]
            best = min(values) if metric == "loss" else max(values)
            history[metric] = {"epochs_logged": len(values),
                               "first_epoch": round(values[0], 4),
                               "last_epoch": round(values[-1], 4),
                               "best_epoch_value": round(best, 4)}
        return {
            "experiment": experiment,
            "run_name": row["run_name"],
            "run_id": row["run_id"],
            "status": info.info.status,
            "params": {col: native(row[col]) for col in PARAM_COLUMNS},
            "final_metrics": {col: round(float(row[col]), 4) for col in METRIC_COLUMNS},
            "metric_history_summary": history,
            "tags": {k: v for k, v in info.data.tags.items() if not k.startswith("mlflow.")},
        }
    except ValueError as error:
        return {"error": str(error)}


@mcp.tool()
def best_run(experiment: str, metric: str = "accuracy", goal: str = "auto",
             filter: str = "") -> dict:
    """Find the single best run of an experiment for one metric, optionally only
    among runs that match a filter.

    Args:
        experiment: experiment name, e.g. "runs_100".
        metric: accuracy, f1 or loss.
        goal: "max" = highest value, "min" = lowest value, "auto" (default) =
            lowest for loss and highest for accuracy/f1.
        filter: optional conditions, same format as list_runs.
            Example: "lr < 0.01 and batch_size == 32".

    Also reports how many runs tie for the best value.
    """
    try:
        if metric not in METRIC_COLUMNS:
            raise ValueError(f"Unknown metric '{metric}'. Valid metrics: {METRIC_COLUMNS}")
        if goal not in ("auto", "max", "min"):
            raise ValueError("goal must be 'auto', 'max' or 'min'.")
        lowest = goal == "min" or (goal == "auto" and metric == "loss")

        df = apply_filter(load_runs(experiment), filter).dropna(subset=[metric])
        if df.empty:
            raise ValueError("No runs match this filter.")
        best_value = df[metric].min() if lowest else df[metric].max()
        tied = df[df[metric] == best_value].sort_values("run_name")
        result = {"experiment": experiment, "metric": metric,
                  "goal": "lowest" if lowest else "highest",
                  "filter": filter or "none", "runs_considered": len(df),
                  "best_run": to_records(tied.head(1))[0],
                  "runs_tied_for_best": len(tied)}
        if len(tied) > 1:
            result["other_tied_runs"] = list(tied["run_name"].iloc[1:6])
        return result
    except ValueError as error:
        return {"error": str(error)}


# ===========================================================================
# PHASE 4: extra constants, helper, and the 4 advanced tools
# ===========================================================================
MAX_COMPARE = 5                                 # compare / plot at most 5 runs at once
PLOTS_DIR = PROJECT_ROOT / "plots"
TUNABLE_PARAMS = ["model_type", "lr", "batch_size", "dataset_version"]
optuna.logging.set_verbosity(optuna.logging.WARNING)   # keep Optuna quiet


def pick_runs(df, run_names, minimum):
    """Return the table rows of the requested runs, in the same order."""
    names = list(dict.fromkeys(run_names))      # remove duplicates, keep order
    if len(names) < minimum or len(names) > MAX_COMPARE:
        raise ValueError(f"Give between {minimum} and {MAX_COMPARE} different run names.")
    missing = [n for n in names if n not in set(df["run_name"])]
    if missing:
        raise ValueError(f"Runs not found: {missing}. Use list_runs to see valid run names.")
    return df.set_index("run_name").loc[names].reset_index()


@mcp.tool()
def compare_runs(experiment: str, runs: list[str]) -> dict:
    """Compare 2 to 5 runs side by side. Shows each metric per run, which run is
    best for each metric, how much every other run differs from the FIRST run
    (already calculated, do not recalculate), and which parameters differ.

    Args:
        experiment: experiment name, e.g. "runs_100".
        runs: list of run names, e.g. ["mlp_large-0019", "mlp_small-0034"].
    """
    try:
        chosen = pick_runs(load_runs(experiment), runs, minimum=2)
        first = chosen.iloc[0]
        metrics, best_per_metric, change_from_first = {}, {}, {}
        for m in METRIC_COLUMNS:
            metrics[m] = {r["run_name"]: round(float(r[m]), 4) for _, r in chosen.iterrows()}
            best_position = chosen[m].argmin() if m == "loss" else chosen[m].argmax()
            best_per_metric[m] = chosen.iloc[best_position]["run_name"]
            change_from_first[m] = {r["run_name"]: round(float(r[m] - first[m]), 4)
                                    for _, r in chosen.iloc[1:].iterrows()}
        params_that_differ, params_that_are_same = {}, {}
        for col in PARAM_COLUMNS:
            if chosen[col].nunique() > 1:
                params_that_differ[col] = {r["run_name"]: native(r[col]) for _, r in chosen.iterrows()}
            else:
                params_that_are_same[col] = native(chosen[col].iloc[0])
        return {"experiment": experiment, "first_run": first["run_name"],
                "metrics": metrics, "best_run_per_metric": best_per_metric,
                "change_from_first_run": change_from_first,
                "params_that_differ": params_that_differ,
                "params_that_are_same": params_that_are_same,
                "note": "For loss, a lower value is better. 'seed' only changes the random "
                        "start; it is not a real tuning choice."}
    except ValueError as error:
        return {"error": str(error)}


@mcp.tool()
def plot_metric(experiment: str, runs: list[str], metric: str = "accuracy") -> dict:
    """Draw a line chart of one metric over the epochs for 1 to 5 runs and save it
    as a PNG file. Returns the file path AND the final values (you cannot see the
    image, so use final_values when you describe the result).

    Args:
        experiment: experiment name, e.g. "runs_100".
        runs: list of run names to draw.
        metric: accuracy, f1 or loss.
    """
    try:
        if metric not in METRIC_COLUMNS:
            raise ValueError(f"Unknown metric '{metric}'. Valid metrics: {METRIC_COLUMNS}")
        chosen = pick_runs(load_runs(experiment), runs, minimum=1)
        client = MlflowClient()

        fig, ax = plt.subplots(figsize=(7, 4))
        final_values, epochs = {}, 0
        for _, row in chosen.iterrows():
            points = sorted(client.get_metric_history(row["run_id"], metric), key=lambda p: p.step)
            ax.plot([p.step for p in points], [p.value for p in points],
                    marker="o", label=row["run_name"])
            final_values[row["run_name"]] = round(points[-1].value, 4)
            epochs = len(points)
        ax.set_xlabel("epoch")
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} per epoch ({experiment})")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()

        PLOTS_DIR.mkdir(exist_ok=True)
        name = re.sub(r"[^\w\-]", "_", f"{experiment}_{metric}_" + "_".join(chosen["run_name"]))
        path = PLOTS_DIR / f"{name[:120]}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)                          # free memory
        return {"image_path": str(path), "metric": metric,
                "runs_plotted": list(chosen["run_name"]), "epochs": epochs,
                "final_values": final_values}
    except ValueError as error:
        return {"error": str(error)}


@mcp.tool()
def analyze_param_impact(experiment: str, metric: str = "accuracy") -> dict:
    """Find which hyperparameter (model_type, lr, batch_size, dataset_version)
    matters most for a metric. Uses two methods: Random Forest feature importance
    (all params, importances add up to 1) and Spearman correlation (numeric params
    only: lr, batch_size). Also gives the average metric for every value.

    Args:
        experiment: experiment name, e.g. "runs_1000".
        metric: accuracy, f1 or loss.
    """
    try:
        if metric not in METRIC_COLUMNS:
            raise ValueError(f"Unknown metric '{metric}'. Valid metrics: {METRIC_COLUMNS}")
        df = load_runs(experiment).dropna(subset=[metric])
        if len(df) < 10:
            raise ValueError("Need at least 10 runs for this analysis.")

        # Method 1: Random Forest. Text params become 0/1 columns first.
        X = pd.get_dummies(df[TUNABLE_PARAMS], columns=["model_type", "dataset_version"]).astype(float)
        forest = RandomForestRegressor(n_estimators=100, random_state=0).fit(X, df[metric])
        importance = dict.fromkeys(TUNABLE_PARAMS, 0.0)
        for column, value in zip(X.columns, forest.feature_importances_):
            for param in TUNABLE_PARAMS:        # add the 0/1 columns back to their param
                if column == param or column.startswith(param + "_"):
                    importance[param] += float(value)

        ranking = []
        for param in TUNABLE_PARAMS:
            item = {"param": param, "rf_importance": round(importance[param], 3)}
            if param in NUMERIC_PARAMS:         # Method 2: Spearman (needs numbers)
                spearman_rho, spearman_p_value = cast(
                    tuple[float, float],
                    spearmanr(df[param].to_numpy(), df[metric].to_numpy()),
                )
                item["spearman_rho"] = round(float(spearman_rho), 3)
                item["spearman_p_value"] = round(float(spearman_p_value), 4)
            means = df.groupby(param)[metric].mean()
            item["mean_metric_by_value"] = {str(k): round(float(v), 4) for k, v in means.items()}
            ranking.append(item)
        ranking.sort(key=lambda item: item["rf_importance"], reverse=True)
        return {"experiment": experiment, "metric": metric, "runs_analyzed": len(df),
                "ranking_most_important_first": ranking,
                "how_to_read": "spearman_rho > 0 means a higher param value goes with a higher "
                               f"{metric}; < 0 means lower. This shows association, not proof of cause."}
    except ValueError as error:
        return {"error": str(error)}


@mcp.tool()
def suggest_next_experiment(experiment: str, metric: str = "accuracy",
                            goal: str = "auto", filter: str = "") -> dict:
    """Suggest the next configuration to try, using Bayesian optimization (Optuna TPE)
    trained on the runs already done. The suggestion is a configuration that has
    NOT been run yet (when possible).

    Args:
        experiment: experiment name, e.g. "runs_100".
        metric: accuracy, f1 or loss.
        goal: "max", "min" or "auto" (lowest for loss, highest otherwise).
        filter: optional, only learn from matching runs, same format as list_runs.
            Example: "dataset_version == v1" (tune only on the clean data).
    """
    try:
        if metric not in METRIC_COLUMNS:
            raise ValueError(f"Unknown metric '{metric}'. Valid metrics: {METRIC_COLUMNS}")
        if goal not in ("auto", "max", "min"):
            raise ValueError("goal must be 'auto', 'max' or 'min'.")
        lowest = goal == "min" or (goal == "auto" and metric == "loss")
        df = apply_filter(load_runs(experiment), filter).dropna(subset=[metric])
        if len(df) < 10:
            raise ValueError("Need at least 10 matching runs to learn from.")

        # The search space = the values we have already seen in the data.
        space: dict[str, optuna.distributions.BaseDistribution] = {
            p: optuna.distributions.CategoricalDistribution(sorted(df[p].unique().tolist()))
            for p in TUNABLE_PARAMS
        }
        study = optuna.create_study(direction="minimize" if lowest else "maximize",
                                    sampler=optuna.samplers.TPESampler(seed=0))
        key = lambda config: tuple(config[p] for p in TUNABLE_PARAMS)
        tried = set()
        for _, row in df.iterrows():            # teach Optuna every past run
            config = {p: native(row[p]) for p in TUNABLE_PARAMS}
            tried.add(key(config))
            study.add_trial(optuna.trial.create_trial(
                params=config, distributions=space, value=float(row[metric])))

        suggestion, already_tried = None, True
        for _ in range(30):                     # ask until we get an UNTRIED configuration
            candidate = dict(study.ask(space).params)
            if suggestion is None:
                suggestion = candidate          # fallback if everything was tried
            if key(candidate) not in tried:
                suggestion, already_tried = candidate, False
                break

        best = df.sort_values([metric, "run_name"], ascending=[lowest, True]).head(1)
        return {"experiment": experiment, "metric": metric,
                "goal": "lowest" if lowest else "highest", "filter": filter or "none",
                "method": "Optuna TPE (Bayesian optimization)", "runs_learned_from": len(df),
                "suggested_config": suggestion, "already_tried": already_tried,
                "best_run_so_far": to_records(best)[0],
                "note": "This is a suggestion, not a guarantee. Run it and log the result."}
    except ValueError as error:
        return {"error": str(error)}


if __name__ == "__main__":
    mcp.run()          # starts the server (talks over stdin/stdout)