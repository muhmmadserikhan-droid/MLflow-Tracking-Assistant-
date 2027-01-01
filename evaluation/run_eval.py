"""
Phase 6 (part 2): compare the two systems on the labelled questions.

    MCP system : Gemini + our MCP tools   (the LLM decides, the server computes)
    Baseline   : plain Gemini with the whole runs table pasted into the prompt

For every question we record: correct?, right tool chosen?, time, tokens.
Results are saved to evaluation/results/eval_<experiment>.csv after EVERY question,
so if Gemini's free quota runs out you can simply run the same command again later:
it skips the questions that are already done (resume).

Examples (run from the PROJECT ROOT):
    python evaluation/run_eval.py --experiment runs_100
    python evaluation/run_eval.py --experiment runs_500 --per-level 5 --sleep 10
    python evaluation/run_eval.py --report            # summary table of everything saved
"""
import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))                 # so "import agent.agent" works
sys.path.insert(0, str(Path(__file__).resolve().parent))

from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import qa_set
from agent import agent as agent_mod                  # our Phase 5 agent (ask, prompts, Gemini retry)

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
COLUMNS = ["experiment", "system", "id", "level", "category", "scope", "question", "correct",
           "tool_ok", "n_tool_calls", "tools_used", "steps", "latency_s", "tokens_in",
           "tokens_total", "answer", "error"]

# The baseline gets the SAME refusal sentence, so the comparison is fair.
BASELINE_PROMPT = """You are an assistant for machine-learning experiment results.
The full table of runs is given to you as CSV (final metric values of every run).
Answer ONLY from this table. Do the counting, filtering, sorting and arithmetic yourself, carefully.
Lower loss is better. Higher accuracy and f1 are better.
If the question cannot be answered from the table (other datasets, metrics that are not in the table,
future results, general knowledge), say: "I can't answer that from the MLflow data", and explain what is missing.
Answer short and direct: the answer first, then the run names and numbers."""


# ---------------------------------------------------------------------------
# The two systems. Each returns: answer, tool_calls, steps, tokens_in, tokens_total
# ---------------------------------------------------------------------------
async def run_mcp(session, client, config, question):
    result = await agent_mod.ask(session, client, config, question, history=[])   # fresh chat each time
    return (result["answer"], result["tool_calls"], result["steps"],
            result["tokens"]["input"], result["tokens"]["total"])


def baseline_table(experiment):
    """The runs table as CSV text (this is what gets pasted into the prompt)."""
    df = qa_set.load_table(experiment)
    cols = ["run_name", "model_type", "lr", "batch_size", "dataset_version", "epochs", "seed",
            "accuracy", "f1", "loss"]
    return df[cols].round(4).to_csv(index=False)


async def run_baseline(client, table_csv, experiment, question):
    prompt = f"Experiment: {experiment}\n\nRuns table (CSV):\n{table_csv}\n\nQuestion: {question}"
    config = types.GenerateContentConfig(system_instruction=BASELINE_PROMPT, temperature=0.0)
    response = await asyncio.to_thread(agent_mod.call_gemini, client, prompt, config)
    usage = response.usage_metadata
    tokens_in = (usage.prompt_token_count or 0) if usage else 0
    tokens_total = (usage.total_token_count or 0) if usage else 0
    return response.text or "", [], 1, tokens_in, tokens_total


# ---------------------------------------------------------------------------
# Running the evaluation
# ---------------------------------------------------------------------------
def load_done(path):
    """Rows saved earlier (so we can resume)."""
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=COLUMNS)


def save_row(path, row):
    pd.DataFrame([row], columns=COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)


def select_questions(questions, per_level):
    if per_level is None:
        return questions
    chosen = []
    for level in ["Easy", "Medium", "Hard"]:
        chosen += [q for q in questions if q["level"] == level][:per_level]
    return chosen


async def evaluate(args):
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key or api_key == "your_key_here":
        raise SystemExit("Put your key in .env as GEMINI_API_KEY=...")
    if not qa_set.experiment_exists(args.experiment):
        raise SystemExit(f"Experiment {args.experiment} not found. Run data/generate_runs.py first.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"eval_{args.experiment}.csv"
    done = load_done(path)
    done_keys = set(zip(done["system"], done["id"]))
    questions = select_questions(qa_set.build_questions(args.experiment), args.per_level)
    systems = ["mcp", "baseline"] if args.system == "both" else [args.system]

    client = genai.Client(api_key=api_key)
    table_csv = baseline_table(args.experiment) if "baseline" in systems else ""
    server = StdioServerParameters(command=sys.executable, args=[str(agent_mod.SERVER_PATH)])

    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            config = types.GenerateContentConfig(system_instruction=agent_mod.SYSTEM_PROMPT,
                                                 tools=agent_mod.to_gemini_tools(tools), temperature=0.0)
            print(f"Experiment {args.experiment} | model {agent_mod.GEMINI_MODEL} | "
                  f"{len(questions)} questions | systems: {', '.join(systems)}")

            errors_in_a_row = 0
            for system in systems:
                for q in questions:
                    if (system, q["id"]) in done_keys:
                        continue                                   # already saved -> resume
                    if system == "baseline" and q["scope"] == "all":
                        continue                                   # baseline only sees ONE table
                    started = time.time()
                    error, answer, calls, steps, t_in, t_total = "", "", [], 0, 0, 0
                    try:
                        if system == "mcp":
                            answer, calls, steps, t_in, t_total = await run_mcp(session, client, config, q["question"])
                        else:
                            answer, calls, steps, t_in, t_total = await run_baseline(
                                client, table_csv, args.experiment, q["question"])
                        errors_in_a_row = 0
                    except Exception as exc:                        # quota, network, ...
                        error = f"{type(exc).__name__}: {exc}"[:300]
                        errors_in_a_row += 1
                    latency = time.time() - started

                    if error:
                        correct, tool_ok = False, None
                    else:
                        correct = qa_set.is_correct(q, answer)
                        tool_ok = qa_set.tool_selection_ok(q, calls) if system == "mcp" else None
                    save_row(path, {
                        "experiment": args.experiment, "system": system, "id": q["id"],
                        "level": q["level"], "category": q["category"], "scope": q["scope"],
                        "question": q["question"], "correct": correct, "tool_ok": tool_ok,
                        "n_tool_calls": len(calls), "tools_used": " > ".join(c["name"] for c in calls),
                        "steps": steps, "latency_s": round(latency, 2), "tokens_in": t_in,
                        "tokens_total": t_total, "answer": " ".join(answer.split())[:600], "error": error})
                    mark = "ERROR" if error else ("OK   " if correct else "WRONG")
                    print(f"  [{system:8}] {q['id']} {q['level']:6} {mark} {latency:5.1f}s {t_total:6} tokens")
                    if errors_in_a_row >= 3:
                        print("\nGemini failed 3 times in a row (free quota finished?). "
                              "Progress is saved. Run the same command again later to continue.")
                        return
                    await asyncio.sleep(args.sleep)                 # stay under the free-tier rate limit
    print(f"\nSaved: {path}")
    print_report(args.experiment)


# ---------------------------------------------------------------------------
# The summary report
# ---------------------------------------------------------------------------
def print_report(only_experiment=None):
    files = sorted(RESULTS_DIR.glob("eval_*.csv"), key=lambda p: int(p.stem.split("_")[-1]))
    if only_experiment:
        files = [f for f in files if f.stem == f"eval_{only_experiment}"]
    if not files:
        print("No results yet. Run: python evaluation/run_eval.py --experiment runs_100")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["correct"] = df["correct"].astype(bool)
    common = df[df["scope"] == "one"]        # questions BOTH systems could answer = fair comparison

    rows = []
    for (exp, system), g in common.groupby(["experiment", "system"], sort=False):
        ok = g[g["error"].isna()]              # average time/tokens only over answered questions
        rows.append({
            "experiment": exp, "system": system, "questions": len(g),
            "accuracy_%": round(100 * g["correct"].mean(), 1),
            "easy_%": round(100 * g[g["level"] == "Easy"]["correct"].mean(), 1),
            "medium_%": round(100 * g[g["level"] == "Medium"]["correct"].mean(), 1),
            "hard_%": round(100 * g[g["level"] == "Hard"]["correct"].mean(), 1),
            "tool_choice_%": round(100 * g["tool_ok"].dropna().astype(bool).mean(), 1) if system == "mcp" and g["tool_ok"].notna().any() else None,
            "avg_latency_s": round(ok["latency_s"].mean(), 1),
            "avg_tokens": int(ok["tokens_total"].mean()) if len(ok) else 0,
            "errors": int(g["error"].notna().sum()),
        })
    table = pd.DataFrame(rows)
    print("\n=== RESULTS (questions both systems can answer) ===")
    print(table.to_string(index=False))

    extra = df[(df["scope"] == "all") & (df["system"] == "mcp")]
    if len(extra):
        print("\nMCP on the questions that need ALL experiments (baseline cannot see them):")
        print(extra.groupby("experiment")["correct"].agg(["sum", "count"]).to_string())

    wrong = common[(~common["correct"]) & (common["system"] == "mcp")]
    if len(wrong):
        print("\nQuestions the MCP system got wrong (read these to understand why):")
        for _, r in wrong.iterrows():
            print(f"  {r['experiment']} {r['id']}: {r['question']}\n      tools: {r['tools_used'] or '-'}\n"
                  f"      answer: {str(r['answer'])[:160]}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate MCP agent vs plain LLM baseline.")
    parser.add_argument("--experiment", default="runs_100", help="runs_100, runs_500 or runs_1000")
    parser.add_argument("--system", choices=["both", "mcp", "baseline"], default="both")
    parser.add_argument("--per-level", type=int, default=None,
                        help="use only the first N questions of each level (saves free quota)")
    parser.add_argument("--sleep", type=float, default=5, help="seconds to wait between questions")
    parser.add_argument("--report", action="store_true", help="only print the summary of saved results")
    args = parser.parse_args()
    if args.report:
        print_report()
    else:
        asyncio.run(evaluate(args))


if __name__ == "__main__":
    main()