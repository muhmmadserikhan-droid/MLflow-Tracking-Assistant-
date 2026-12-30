"""
Phase 2: Generate synthetic experiments in a local MLflow store.

Run it from the PROJECT ROOT (the folder that contains requirements.txt):
    python data/generate_runs.py                # makes 100, 500 and 1000 runs
    python data/generate_runs.py --sizes 100    # only the 100-run experiment (quick test)
"""
import argparse
import logging
import os
import random
import time
import warnings

import mlflow
import numpy as np
from dotenv import load_dotenv
from sklearn.datasets import load_digits
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")                       # hide sklearn warnings
logging.getLogger("mlflow").setLevel(logging.WARNING)   # hide the "View run" line printed for every run

load_dotenv()                                           # reads .env (we only need MLFLOW_TRACKING_URI)
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

# ---------------------------------------------------------------------------
# 1) The search space: each run picks one random value from each list
# ---------------------------------------------------------------------------
LEARNING_RATES = [0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]
BATCH_SIZES = [16, 32, 64, 128]
MODEL_TYPES = ["sgd_linear", "mlp_small", "mlp_large"]
DATASET_VERSIONS = ["v1", "v2", "v3"]
EPOCHS = 10
CLASSES = np.arange(10)                                 # digits 0..9


# ---------------------------------------------------------------------------
# 2) Data: ONE fixed test set and THREE fixed versions of the training set
# ---------------------------------------------------------------------------
def build_datasets():
    X, y = load_digits(return_X_y=True)
    X = np.asarray(X, dtype=np.float64) / 16.0          # pixels are 0..16, scale to 0..1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y
    )
    rng = np.random.default_rng(0)

    # v2 = same images but with noisy pixels (harder to learn from)
    X_noisy = np.clip(X_train + rng.normal(0, 0.2, X_train.shape), 0, 1)
    # v3 = only 25% of the training images (less data)
    keep = rng.choice(len(X_train), size=len(X_train) // 4, replace=False)

    train_sets = {
        "v1": (X_train, y_train),
        "v2": (X_noisy, y_train),
        "v3": (X_train[keep], y_train[keep]),
    }
    return train_sets, (X_test, y_test)


# ---------------------------------------------------------------------------
# 3) Model + training (small and fast so 1000 runs finish quickly)
# ---------------------------------------------------------------------------
def make_model(model_type, lr, seed):
    if model_type == "sgd_linear":                      # simple linear classifier
        return SGDClassifier(loss="log_loss", learning_rate="constant",
                             eta0=lr, alpha=1e-4, random_state=seed)
    hidden = (16,) if model_type == "mlp_small" else (64,)
    return MLPClassifier(hidden_layer_sizes=hidden, solver="adam",
                         learning_rate_init=lr, random_state=seed)


def train_one_run(model_type, lr, batch_size, train_data, test_data, seed):
    """Train for EPOCHS epochs. Returns a list of (accuracy, f1, loss), one per epoch."""
    X_train, y_train = train_data
    X_test, y_test = test_data
    rng = np.random.default_rng(seed)
    model = make_model(model_type, lr, seed)
    history = []
    for _ in range(EPOCHS):
        order = rng.permutation(len(X_train))           # shuffle the data every epoch
        for start in range(0, len(order), batch_size):  # go through it in mini-batches
            idx = order[start:start + batch_size]
            model.partial_fit(X_train[idx], y_train[idx], classes=CLASSES)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)
        history.append((
            accuracy_score(y_test, pred),
            f1_score(y_test, pred, average="macro"),
            log_loss(y_test, proba, labels=CLASSES),
        ))
    return history


# ---------------------------------------------------------------------------
# 4) Create one MLflow experiment with n_runs runs
# ---------------------------------------------------------------------------
def count_runs(experiment_name):
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        return 0
    return len(mlflow.search_runs(experiment_ids=[exp.experiment_id]))


def generate_experiment(n_runs, train_sets, test_data):
    name = f"runs_{n_runs}"
    existing = count_runs(name)
    if existing >= n_runs:
        print(f"{name}: already has {existing} runs, skipping.")
        return
    if existing > 0:
        print(f"{name}: has only {existing} runs (an earlier run was stopped). "
              f"Delete mlflow.db and run again.")
        return

    mlflow.set_experiment(name)
    rng = random.Random(1000 + n_runs)                  # fixed seed -> same runs every time
    started = time.time()

    for i in range(1, n_runs + 1):
        model_type = rng.choice(MODEL_TYPES)
        lr = rng.choice(LEARNING_RATES)
        batch_size = rng.choice(BATCH_SIZES)
        version = rng.choice(DATASET_VERSIONS)
        seed = rng.randint(0, 10_000)

        # Train first, log after: if training fails we never leave a half-empty run
        history = train_one_run(model_type, lr, batch_size, train_sets[version], test_data, seed)

        with mlflow.start_run(run_name=f"{model_type}-{i:04d}"):
            mlflow.log_params({
                "model_type": model_type, "lr": lr, "batch_size": batch_size,
                "dataset_version": version, "epochs": EPOCHS, "seed": seed,
            })
            mlflow.set_tags({
                "dataset_name": "digits", "task": "classification",
                "run_group": name, "generated_by": "generate_runs.py",
            })
            for epoch, (acc, f1, loss) in enumerate(history, start=1):
                mlflow.log_metrics({"accuracy": acc, "f1": f1, "loss": loss}, step=epoch)

        if i % 50 == 0 or i == n_runs:
            print(f"{name}: {i}/{n_runs} runs done ({time.time() - started:.0f}s)")


def print_summary(n_runs):
    """Read the runs back with pandas to prove the data is really in MLflow."""
    exp = mlflow.get_experiment_by_name(f"runs_{n_runs}")
    if exp is None:
        print(f"runs_{n_runs}: experiment not found")
        return
    df = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    acc = df["metrics.accuracy"]
    print(f"runs_{n_runs}: {len(df)} runs | accuracy min {acc.min():.3f}, "
          f"mean {acc.mean():.3f}, max {acc.max():.3f} | "
          f"runs sharing the best accuracy: {(acc == acc.max()).sum()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 500, 1000])
    args = parser.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    print(f"MLflow store: {TRACKING_URI}")
    train_sets, test_data = build_datasets()

    for n in args.sizes:
        generate_experiment(n, train_sets, test_data)
    print("\nSummary (read back from MLflow):")
    for n in args.sizes:
        print_summary(n)


if __name__ == "__main__":
    main()