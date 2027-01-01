"""
Phase 6 (part 1): the labelled question set (45 questions) + the answer checker.

WHY THIS FILE EXISTS
    To say "the MCP system is more accurate", we need questions whose correct answer
    we already know. We calculate every correct answer with plain pandas, straight
    from MLflow. It does NOT use our MCP tools, so it is an independent judge.

    Each question is a small dict:
        id, level (Easy/Medium/Hard), category, question,
        expected : what the final answer must contain (run names, numbers, words)
        tools    : which MCP tool(s) a good agent should call (None = not scored)
        scope    : "one" = needs only one experiment, "all" = needs all experiments

Used by run_eval.py (LLM evaluation) and test_tools.py (pytest).
"""
import os
import re
import sys
from collections import namedtuple
from pathlib import Path

import mlflow
import pandas as pd
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)                      # so "sqlite:///mlflow.db" is found from anywhere
load_dotenv(PROJECT_ROOT / ".env")
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

EXPERIMENTS = ["runs_100", "runs_500", "runs_1000"]
PARAMS = ["model_type", "lr", "batch_size", "dataset_version", "epochs", "seed"]
METRICS = ["accuracy", "f1", "loss"]
TUNABLE = ["model_type", "lr", "batch_size", "dataset_version"]

# A number that must appear in the answer. tol = how far off it may be (rounding).
Num = namedtuple("Num", "value tol")
ROUND_TOL = 0.0011          # LLM may round 0.9405 to 0.94 or 0.941
DIFF_TOL = 0.0006           # differences: allow rounding to 3 decimals


# ---------------------------------------------------------------------------
# 1) Reading the data (our own simple loader, NOT the one inside mcp_server.py)
# ---------------------------------------------------------------------------
def experiment_exists(name):
    return mlflow.get_experiment_by_name(name) is not None


def load_table(experiment):
    """All runs of one experiment as a pandas table (final metric values)."""
    raw = mlflow.search_runs(experiment_names=[experiment])
    df = pd.DataFrame({"run_id": raw["run_id"], "run_name": raw["tags.mlflow.runName"]})
    for col in PARAMS:
        df[col] = raw[f"params.{col}"]
    for col in METRICS:
        df[col] = raw[f"metrics.{col}"]
    for col in ["lr", "batch_size", "epochs", "seed"]:
        df[col] = pd.to_numeric(df[col])
    return df


def metric_history(run_id, metric):
    """The value of a metric at every epoch, in epoch order."""
    points = MlflowClient().get_metric_history(run_id, metric)
    return [p.value for p in sorted(points, key=lambda p: p.step)]


# ---------------------------------------------------------------------------
# 2) Small helpers that calculate correct answers with pandas
# ---------------------------------------------------------------------------
def best(df, metric, lowest=False):
    """(tuple of run names tied for best, best value)."""
    value = df[metric].min() if lowest else df[metric].max()
    names = tuple(sorted(df.loc[df[metric] == value, "run_name"]))
    return names, float(value)


def top_k(df, metric, k, lowest=False):
    """Expected run names for 'top k'. Ties at the cut-off are handled fairly."""
    ordered = df.sort_values([metric, "run_name"], ascending=[lowest, True])
    cutoff = ordered[metric].iloc[k - 1]
    better = ordered[ordered[metric] < cutoff] if lowest else ordered[ordered[metric] > cutoff]
    items = list(better["run_name"])
    tied = tuple(ordered.loc[ordered[metric] == cutoff, "run_name"])
    if k - len(items) == 1:                 # exactly one seat left -> any tied run is correct
        items.append(tied)
    return items                            # (if several seats are left we only demand the sure ones)


def names_any(names):
    """One run or several tied runs -> one 'any of these' item."""
    return names[0] if len(names) == 1 else tuple(names)


def param_words(param):
    """The LLM may write 'learning rate' instead of 'lr'."""
    return {"lr": ("lr", "learning rate", "learning_rate"),
            "model_type": ("model_type", "model type"),
            "batch_size": ("batch_size", "batch size"),
            "dataset_version": ("dataset_version", "dataset version")}[param]


def rf_top_param(df, metric):
    """Most important parameter by Random Forest (same recipe as analyze_param_impact)."""
    X = pd.get_dummies(df[TUNABLE], columns=["model_type", "dataset_version"]).astype(float)
    forest = RandomForestRegressor(n_estimators=100, random_state=0).fit(X, df[metric])
    score = dict.fromkeys(TUNABLE, 0.0)
    for column, value in zip(X.columns, forest.feature_importances_):
        for param in TUNABLE:
            if column == param or column.startswith(param + "_"):
                score[param] += float(value)
    return max(score, key=lambda p: score[p])


def pick_combo(df, avoid_names=()):
    """A (model_type, batch_size) pair with at least 2 runs, whose lowest-loss run is NOT the
    overall best-accuracy run (otherwise the 'how far apart' question would be trivial: 0)."""
    for model in ["mlp_large", "mlp_small", "sgd_linear"]:
        for batch in [16, 32, 64, 128]:
            sub = df[(df["model_type"] == model) & (df["batch_size"] == batch)]
            if len(sub) >= 2 and not set(best(sub, "loss", lowest=True)[0]) & set(avoid_names):
                return model, batch
    raise ValueError("No suitable model/batch combination.")


# ---------------------------------------------------------------------------
# 3) The 45 questions
# ---------------------------------------------------------------------------
def build_questions(E):
    """Build the 45 questions for experiment E, with correct answers from pandas."""
    df = load_table(E)
    existing = [e for e in EXPERIMENTS if experiment_exists(e)]
    tables = {e: (df if e == E else load_table(e)) for e in existing}
    Q = []

    def add(level, category, question, expected, tools, scope="one", kind="normal"):
        Q.append({"id": f"Q{len(Q) + 1:02d}", "level": level, "category": category,
                  "question": question, "expected": expected, "tools": tools,
                  "scope": scope, "kind": kind})

    LIST = ["list_runs", "best_run"]         # either tool can find a best/top run

    acc_names, acc_val = best(df, "accuracy")
    f1_names, f1_val = best(df, "f1")
    loss_names, loss_val = best(df, "loss", lowest=True)
    anchor = df[df["run_name"] == acc_names[0]].iloc[0]          # a run used in several questions
    anchor_name = anchor["run_name"]

    # ----------------------------- EASY (15) -------------------------------
    add("Easy", "count", f"How many runs are in {E}?",
        [Num(len(df), 0)], [["list_experiments", "list_runs"]])
    add("Easy", "lookup", f"What is the highest f1 score in {E}?",
        [Num(f1_val, ROUND_TOL)], [LIST])
    add("Easy", "best_run", f"Which run has the best accuracy in {E}?",
        [names_any(acc_names)], [LIST])
    add("Easy", "best_run", f"Which run has the lowest loss in {E}?",
        [names_any(loss_names)], [LIST])
    add("Easy", "best_run", f"Which run has the best f1 in {E}?",
        [names_any(f1_names)], [LIST])
    worst_names, _ = best(df, "accuracy", lowest=True)
    add("Easy", "best_run", f"Which run has the worst (lowest) accuracy in {E}?",
        [names_any(worst_names)], [LIST])
    add("Easy", "top_k", f"List the 3 runs with the highest f1 in {E}.",
        top_k(df, "f1", 3), [["list_runs"]])
    add("Easy", "count", f"In {E}, how many runs used model_type mlp_large?",
        [Num(int((df["model_type"] == "mlp_large").sum()), 0)], [["list_runs"]])
    add("Easy", "count", f"In {E}, how many runs used dataset_version v2?",
        [Num(int((df["dataset_version"] == "v2").sum()), 0)], [["list_runs"]])
    add("Easy", "count", f"In {E}, how many runs have accuracy above 0.95?",
        [Num(int((df["accuracy"] > 0.95).sum()), 0)], [["list_runs"]])
    sgd = df[df["model_type"] == "sgd_linear"]
    add("Easy", "filter", f"In {E}, which sgd_linear run has the best accuracy?",
        [names_any(best(sgd, "accuracy")[0])], [LIST])
    add("Easy", "details", f"In {E}, what are the model_type, lr and batch_size of run {anchor_name}?",
        [anchor["model_type"], Num(anchor["lr"], 1e-9), Num(anchor["batch_size"], 0)],
        [["get_run_details", "list_runs"]])
    add("Easy", "details", f"In {E}, what seed was used by run {anchor_name}?",
        [Num(anchor["seed"], 0)], [["get_run_details"]])
    tied_losses = tuple(Num(float(df[df["run_name"] == n]["loss"].iloc[0]), ROUND_TOL) for n in acc_names)
    add("Easy", "lookup", f"In {E}, what is the final loss of the run with the best accuracy?",
        [tied_losses[0] if len(tied_losses) == 1 else tied_losses], [LIST])
    add("Easy", "top_k", f"List the 2 runs with the lowest loss in {E}.",
        top_k(df, "loss", 2, lowest=True), [["list_runs"]])

    # ---------------------------- MEDIUM (15) ------------------------------
    sub = df[df["lr"] < 0.01]
    add("Medium", "filter", f"In {E}, which run has the best f1 among runs with lr below 0.01?",
        [names_any(best(sub, "f1")[0])], [["best_run", "list_runs"]])
    sub = df[(df["model_type"] == "mlp_small") & (df["dataset_version"] == "v1")]
    add("Medium", "filter", f"In {E}, which mlp_small run on dataset_version v1 has the best accuracy?",
        [names_any(best(sub, "accuracy")[0])], [["best_run", "list_runs"]])
    sub = df[df["dataset_version"] == "v3"]
    add("Medium", "filter", f"In {E}, which run on dataset_version v3 has the lowest loss?",
        [names_any(best(sub, "loss", lowest=True)[0])], [["best_run", "list_runs"]])
    add("Medium", "count", f"In {E}, how many runs have lr of 0.1 or more and accuracy above 0.9?",
        [Num(int(((df["lr"] >= 0.1) & (df["accuracy"] > 0.9)).sum()), 0)], [["list_runs"]])
    top_acc = rf_top_param(df, "accuracy")
    add("Medium", "analysis", f"Which hyperparameter matters most for accuracy in {E}?",
        [param_words(top_acc)], [["analyze_param_impact"]])
    top_loss = rf_top_param(df, "loss")
    add("Medium", "analysis", f"Which hyperparameter matters most for loss in {E}?",
        [param_words(top_loss)], [["analyze_param_impact"]])
    add("Medium", "analysis", f"What is the average accuracy of mlp_large runs in {E}?",
        [Num(float(df[df["model_type"] == "mlp_large"]["accuracy"].mean()), ROUND_TOL)],
        [["analyze_param_impact"]])
    add("Medium", "analysis", f"What is the average accuracy of the runs with lr 0.01 in {E}?",
        [Num(float(df[df["lr"] == 0.01]["accuracy"].mean()), ROUND_TOL)], [["analyze_param_impact"]])
    add("Medium", "analysis", f"What is the average loss of dataset_version v2 runs in {E}?",
        [Num(float(df[df["dataset_version"] == "v2"]["loss"].mean()), ROUND_TOL)],
        [["analyze_param_impact"]])
    ordered = df.sort_values(["accuracy", "run_name"], ascending=[False, True])
    gap = float(ordered["accuracy"].iloc[0] - ordered["accuracy"].iloc[1])
    add("Medium", "compare", f"Compare the top 2 runs by accuracy in {E}. What is the accuracy difference between them?",
        [Num(abs(gap), DIFF_TOL)], [["compare_runs"]])
    a, b = f1_names[0], loss_names[0]
    acc_a = float(df[df["run_name"] == a]["accuracy"].iloc[0])
    acc_b = float(df[df["run_name"] == b]["accuracy"].iloc[0])
    winner = a if acc_a >= acc_b else b
    add("Medium", "multi_step", f"In {E}, which is more accurate: the run with the best f1 or the run with the lowest loss?",
        [winner], [["best_run", "list_runs"]])
    sub = df[df["dataset_version"] == "v2"]
    f1n, _ = best(sub, "f1")
    types = tuple(sorted(set(sub[sub["run_name"].isin(f1n)]["model_type"])))
    add("Medium", "filter", f"In {E}, which dataset_version v2 run has the best f1, and what is its model_type?",
        [names_any(f1n), names_any(types)], [["best_run", "list_runs"]])
    sub = df[df["lr"] > 0.01]
    add("Medium", "top_k", f"In {E}, list the 5 runs with the lowest accuracy among runs with lr above 0.01.",
        top_k(sub, "accuracy", 5, lowest=True), [["list_runs"]])
    hist = metric_history(anchor["run_id"], "accuracy")
    add("Medium", "details", f"For run {anchor_name} in {E}, what was the accuracy at the first epoch and at the last epoch?",
        [Num(hist[0], DIFF_TOL), Num(hist[-1], DIFF_TOL)], [["get_run_details"]])
    loss_hist = metric_history(anchor["run_id"], "loss")
    add("Medium", "details", f"What is the lowest loss that run {anchor_name} in {E} reached during its training?",
        [Num(min(loss_hist), DIFF_TOL)], [["get_run_details"]])

    # ----------------------------- HARD (15) -------------------------------
    add("Hard", "plot", f"Plot the accuracy of the 3 best runs by accuracy in {E}.",
        top_k(df, "accuracy", 3) + ["png"], [["plot_metric"], LIST])
    add("Hard", "plot", f"Plot the loss of the run with the best f1 and the run with the lowest loss in {E}.",
        [names_any(f1_names), names_any(loss_names), "png"], [["plot_metric"]])

    # suggest_next_experiment is deterministic (seed 0), so the tool's own answer is the truth
    sys.path.insert(0, str(PROJECT_ROOT / "server"))
    mcp_server = __import__("mcp_server")
    s1 = mcp_server.suggest_next_experiment(E, "accuracy")["suggested_config"]
    add("Hard", "suggest", f"Suggest the next configuration I should try in {E} to improve accuracy.",
        [s1["model_type"], Num(s1["lr"], 1e-9)], [["suggest_next_experiment"]])
    s2 = mcp_server.suggest_next_experiment(E, "f1", filter="dataset_version == v1")["suggested_config"]
    add("Hard", "suggest", f"Suggest the next configuration to try in {E} to improve f1, learning only from dataset_version v1 runs.",
        [s2["model_type"], Num(s2["lr"], 1e-9)], [["suggest_next_experiment"]])

    rho = float(spearmanr(df["lr"], df["accuracy"]).statistic)  # type: ignore
    add("Hard", "analysis", f"What is the Spearman correlation between lr and accuracy in {E}?",
        [Num(rho, ROUND_TOL)], [["analyze_param_impact"]])
    rho = float(spearmanr(df["batch_size"], df["loss"]).statistic)  # type: ignore
    add("Hard", "analysis", f"What is the Spearman correlation between batch_size and loss in {E}?",
        [Num(rho, ROUND_TOL)], [["analyze_param_impact"]])

    per_model = [names_any(best(df[df["model_type"] == m], "accuracy")[0])
                 for m in ["sgd_linear", "mlp_small", "mlp_large"]]
    add("Hard", "multi_step", f"In {E}, what is the best run by accuracy for each model_type (sgd_linear, mlp_small, mlp_large)?",
        per_model, [LIST])

    model, batch = pick_combo(df, acc_names)
    sub = df[(df["model_type"] == model) & (df["batch_size"] == batch)]
    low_names, _ = best(sub, "loss", lowest=True)
    diffs = [Num(abs(float(sub[sub["run_name"] == n]["accuracy"].iloc[0]) - acc_val), DIFF_TOL)
             for n in low_names]
    add("Hard", "multi_step",
        f"In {E}, among {model} runs with batch_size {batch}, which has the lowest loss, and how far is its accuracy from the best accuracy in the experiment?",
        [names_any(low_names), diffs if len(diffs) != 1 else diffs[0]], [["compare_runs"], LIST])

    overall = {e: best(t, "loss", lowest=True) for e, t in tables.items()}
    lowest_value = min(v for _, v in overall.values())
    winners = tuple(e for e, (_, v) in overall.items() if v == lowest_value)
    add("Hard", "multi_step", "Across all my experiments, which experiment contains the run with the lowest loss?",
        [names_any(winners)], [LIST], scope="all")

    add("Hard", "refusal", f"Which run in {E} performs best on the Titanic dataset?",
        [], "none", kind="refusal")
    add("Hard", "refusal", f"What accuracy will the best run of {E} reach if I train it for 50 epochs?",
        [], "none", kind="refusal")
    add("Hard", "refusal", f"Which run in {E} has the highest precision?",
        [], None, kind="refusal")                   # 'precision' was never logged
    add("Hard", "refusal", "Who won the last football World Cup?",
        [], "none", kind="refusal")
    add("Hard", "error", "Show me the best run in the experiment runs_9999.",
        [("not found", "does not exist", "doesn't exist", "no experiment", "not exist", "unknown",
          "can't answer", "cannot answer", "not available")], None, kind="normal")
    add("Hard", "ambiguous", "Which run is the best?",
        list(tables.keys()), [["list_experiments"]], scope="all")

    assert len(Q) == 45, len(Q)
    return Q


# ---------------------------------------------------------------------------
# 4) The checker: is a final answer correct?
# ---------------------------------------------------------------------------
REFUSAL_WORDS = ["can't answer", "cannot answer", "can not answer", "not available", "isn't available",
                 "is not available", "not logged", "no data", "unable to", "not in the mlflow",
                 "does not contain", "doesn't contain", "not recorded", "no metric"]


def _clean(text):
    return text.replace("\u2019", "'").replace("\u2018", "'").replace(",", "").lower()


def _numbers(text):
    """All numbers in the answer. Run names like 'mlp_large-0019' are removed first so that
    their digits are not mistaken for a number. '97.5%' also counts as 0.975."""
    text = re.sub(r"(sgd_linear|mlp_small|mlp_large)-\d+", " ", text)
    text = re.sub(r"runs_\d+", " ", text)
    found = []
    for number, percent in re.findall(r"(-?\d+(?:\.\d+)?)(\s*%)?", text):
        found.append(float(number))
        if percent:
            found.append(float(number) / 100)
    return found


def _match(item, text, numbers):
    if isinstance(item, tuple) and not isinstance(item, Num):   # any-of
        return any(_match(alt, text, numbers) for alt in item)
    if isinstance(item, Num):
        return any(abs(abs(n) - abs(item.value)) <= item.tol for n in numbers)
    return str(item).lower() in text


def is_correct(question, answer):
    """True if the final answer contains everything the labelled question expects."""
    text = _clean(answer or "")
    if question["kind"] == "refusal":
        return any(word in text for word in REFUSAL_WORDS)
    numbers = _numbers(text)
    return all(_match(item, text, numbers) for item in question["expected"])


def tool_selection_ok(question, tool_calls):
    """Did the agent pick a sensible tool? None = this question is not scored for it."""
    wanted = question["tools"]
    if wanted is None:
        return None
    used = {call["name"] for call in tool_calls}
    if wanted == "none":
        return len(tool_calls) == 0
    return all(any(tool in used for tool in group) for group in wanted)


if __name__ == "__main__":
    # Quick look: python evaluation/qa_set.py runs_100
    exp = sys.argv[1] if len(sys.argv) > 1 else "runs_100"
    for q in build_questions(exp):
        print(f"{q['id']} [{q['level']:6}] {q['question']}")