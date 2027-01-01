"""
Phase 5: Tool-augmented LLM agent (Gemini + our MCP server).

How it works (the "agent loop"):
    1. You ask a question.
    2. Gemini either answers, or asks us to call a tool (a JSON "function call").
    3. We run that tool on the MCP server and send the result back to Gemini.
    4. Repeat 2-3 until Gemini gives a final answer (multi-step tool chaining).

Run it from the PROJECT ROOT:   python agent/agent.py
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import cast

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

SERVER_PATH = PROJECT_ROOT / "server" / "mcp_server.py"
PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_STEPS = 8                  # safety stop: at most 8 LLM calls per question

# ---------------------------------------------------------------------------
# The system prompt = the rules the LLM must follow. This is where the
# "grounding rule" and the "refusal rule" live.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an experiment-tracking assistant for machine-learning runs stored in MLflow.
You can learn about the experiments ONLY by calling the tools you are given.

GROUNDING RULES (very important)
1. Every number, run name and parameter value in your answer must come from a tool result. Never use memory or guess.
2. Never do arithmetic yourself (no adding, subtracting, averaging, counting or ranking). The tools already calculate differences, best runs, counts and rankings. If you need a number no tool returned, call another tool or say it is not available.
3. Never invent experiment names or run names. If you are not sure which experiments exist, call list_experiments first.
4. Copy run names exactly as the tools returned them.

HOW TO WORK
- Break a question into steps and call tools one after another. Example: find runs with list_runs or best_run, then use compare_runs or get_run_details on the runs you found.
- Use the filter argument to narrow runs instead of reading long lists.
- For loss, lower is better. For accuracy and f1, higher is better.
- If a tool returns an error, read the message, fix the arguments and try again. If it still fails, tell the user what went wrong.
- If the user does not say which experiment to use, call list_experiments and ask which one.
- plot_metric saves an image file. Tell the user the file path and describe the result using final_values, because you cannot see the picture.
- Tools return only a few rows. If total_matches is bigger than the rows returned, say so.
- If several runs tie for the best value, say so.

REFUSAL RULE
- If the answer needs data that is not in MLflow or that no tool can provide (other datasets, other metrics, future results, or general questions unrelated to these experiments), say clearly: "I can't answer that from the MLflow data", and explain what is missing. Do not guess.

ANSWER STYLE
- Short and direct. Start with the answer, then give the evidence: run names and the numbers returned by the tools."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def clean_schema(schema):
    """MCP adds cosmetic 'title' keys to the tool schema. Gemini does not need them."""
    if isinstance(schema, dict):
        return {k: clean_schema(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [clean_schema(v) for v in schema]
    return schema


def to_gemini_tools(mcp_tools) -> types.ToolListUnion:
    """Turn our MCP tool list into the format Gemini understands (name + description + JSON schema)."""
    declarations = [
        types.FunctionDeclaration(
            name=tool.name,
            description=tool.description,
            parameters_json_schema=clean_schema(tool.inputSchema),
        )
        for tool in mcp_tools
    ]
    return [types.Tool(function_declarations=declarations)]


async def run_mcp_tool(session, name, args):
    """Ask the MCP server to run one tool. Always returns a dict."""
    result = await session.call_tool(name, args)
    text = result.content[0].text if result.content else ""
    if result.isError:
        return {"error": text}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"result": text}


def call_gemini(client, contents, config):
    """One Gemini call. The free tier has rate limits, so wait and retry on 429/5xx."""
    for attempt in range(4):
        try:
            return client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
        except errors.APIError as error:
            if error.code in (429, 500, 503) and attempt < 3:
                wait = 15 * (attempt + 1)
                print(f"  (Gemini busy or rate-limited, code {error.code}. Waiting {wait}s...)")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("Gemini did not return an answer.")   # never reached, keeps the type checker happy


# ---------------------------------------------------------------------------
# The agent loop
# ---------------------------------------------------------------------------
async def ask(session, client, config, question, history):
    """
    Answer ONE question. `history` is the running conversation (a list), so
    follow-up questions like "and for loss?" work.
    Returns a dict: answer, tool_calls, steps, tokens (Phase 6 uses these for testing).
    """
    start = len(history)
    history.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))
    tool_calls, tokens_in, tokens_total = [], 0, 0

    def finish(answer, steps):
        return {"answer": answer, "tool_calls": tool_calls, "steps": steps,
                "tokens": {"input": tokens_in, "total": tokens_total}}

    try:
        for step in range(1, MAX_STEPS + 1):
            response = await asyncio.to_thread(call_gemini, client, history, config)
            if response is None:
                return finish("The model returned an empty reply (it may have been blocked). "
                              "Please rephrase the question.", step)
            usage = response.usage_metadata
            if usage:
                tokens_in += usage.prompt_token_count or 0
                tokens_total += usage.total_token_count or 0

            candidate = response.candidates[0] if response.candidates else None
            if candidate is None or candidate.content is None or not candidate.content.parts:
                return finish("The model returned an empty reply (it may have been blocked). "
                              "Please rephrase the question.", step)

            history.append(candidate.content)       # keep the model's turn (needed for chaining)
            calls = [p.function_call for p in candidate.content.parts if p.function_call]
            if not calls:                           # no tool requested -> this is the final answer
                return finish(response.text or "", step)

            result_parts = []
            for call in calls:                      # run every tool Gemini asked for
                args = dict(call.args or {})
                result = await run_mcp_tool(session, call.name, args)
                tool_calls.append({"name": call.name, "args": args})
                result_parts.append(types.Part.from_function_response(name=call.name, response=result))
            history.append(types.Content(role="user", parts=result_parts))

        return finish("I could not finish within the step limit. Please ask a simpler question.", MAX_STEPS)
    except Exception:
        del history[start:]                         # drop the half-finished turn so chat can continue
        raise


# ---------------------------------------------------------------------------
# Simple command-line chat
# ---------------------------------------------------------------------------
async def main():
    if PROVIDER != "gemini":
        raise SystemExit(f"LLM_PROVIDER is '{PROVIDER}'. Only Gemini is built so far: "
                         f"set LLM_PROVIDER=gemini in your .env file.")
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key or api_key == "your_key_here":
        raise SystemExit("Put your key in .env as GEMINI_API_KEY=... (get one at aistudio.google.com)")

    client = genai.Client(api_key=api_key)
    server = StdioServerParameters(command=sys.executable, args=[str(SERVER_PATH)])

    async with stdio_client(server) as (read, write):        # starts our MCP server
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=to_gemini_tools(tools),
                temperature=0.0,                              # same question -> same answer
            )
            print(f"Connected to MCP server. Model: {GEMINI_MODEL}")
            print("Tools:", ", ".join(t.name for t in tools))
            print("Type your question (or 'exit' to quit).")

            history = []
            while True:
                question = (await asyncio.to_thread(input, "\nYou: ")).strip()
                if question.lower() in ("exit", "quit"):
                    break
                if not question:
                    continue
                started = time.time()
                try:
                    result = await ask(session, client, config, question, history)
                except errors.APIError as error:
                    print(f"Gemini error {error.code}: {error.message}")
                    continue
                for call in result["tool_calls"]:
                    arguments = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
                    print(f"  [tool] {call['name']}({arguments})")
                print(f"\nAssistant: {result['answer']}")
                print(f"\n  ({len(result['tool_calls'])} tool calls, {time.time() - started:.1f}s, "
                      f"{result['tokens']['total']} tokens)")


if __name__ == "__main__":
    asyncio.run(main())