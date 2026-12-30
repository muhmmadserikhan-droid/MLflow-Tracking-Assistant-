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

import mlflow
import pandas as pd
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from mlflow.tracking import MlflowClient

# ---------------------------------------------------------------------------
# Setup: always work from the project root, so "sqlite:///mlflow.db" is found
# no matter where the server is started from.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
load_dotenv(PROJECT_ROOT / ".env")
logging.getLogger("mlflow").setLevel(logging.WARNING)
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

mcp = FastMCP("mlflow-assistant")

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


if __name__ == "__main__":
    mcp.run()          # starts the server (talks over stdin/stdout)