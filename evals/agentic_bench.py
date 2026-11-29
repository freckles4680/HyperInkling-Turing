"""Agentic, code and tool-calling checks against a running server (OpenAI API), on
original tasks that need no download (evals/agentic_tasks.py).

    code   write one Python function or class; hidden asserts run it          (pass rate)
    calls  one turn with eight tools: parallel calls, typed arguments, and
           questions that need no tool at all                                 (exact match)
    chain  questions over a small database reached only through six tools,
           3 to 60 calls each, over several turns                             (right answer)
    fix    a small repository with a failing test and four tools (list, read,
           write, run the tests): make the test pass                          (test passes)

    venv/bin/python evals/agentic_bench.py selfcheck               # no server: the tasks' own
                                                                   # references pass their checks
    venv/bin/python evals/agentic_bench.py run [suites] [--port 8080] [--jobs 6] [--label x]
                                               [--only task,task] [--temperature 0.6]
                                               [--reasoning-effort 0.3]

Greedy (temperature 0) unless asked, reasoning at the template default, as
bench/quality_battery.py. A reply that ends at the token limit (8192) is counted apart
("out of tokens"): on this model that is a loop in the reasoning, or deliberation without
end, not wrong code.
There are 32 + 26 + 24 + 13 tasks, a plain and a harder half in each suite (the
harder: an expression evaluator, a sudoku solver, exact determinants; times and currencies
to normalize, requests that lack a required argument; questions that need every record of
the database; two-file bugs and a missing feature). One task is 3 to 8 points, so compare
two servers on the failures' names (saved with every transcript in
.local/agentic-<label>.jsonl), not on a point or two of the score.

The model's code runs here, in a subprocess with a time and memory limit and an empty
directory: run this where that is acceptable (the sandbox container is).
"""

import argparse
import json
import re
import resource
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentic_tasks as T  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAX_TOKENS = 8192
TEMPERATURE = 0.0
EFFORT = {}  # the request fields of --reasoning-effort
MAX_TURNS = {"chain": 30, "fix": 16}


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))


def run_python(code, cwd, timeout=20):
    """(passed, output tail) of `python -I` on `code` in `cwd`."""
    try:
        p = subprocess.run([sys.executable, "-I", "-c", code], cwd=cwd, capture_output=True,
                           text=True, timeout=timeout, preexec_fn=_limits)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    return p.returncode == 0, (p.stdout + p.stderr)[-1500:]


def post(port, body):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps({"model": "inkling-2-mini", "temperature": TEMPERATURE,
                    "max_tokens": MAX_TOKENS, **EFFORT, **body}).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.load(r)
    msg = out["choices"][0]["message"]
    # Out of tokens before an answer: almost always a loop in the reasoning.
    msg["cut"] = out["choices"][0].get("finish_reason") == "length"
    msg["thought"] = msg.get("reasoning_content") or msg.get("reasoning") or ""
    return msg, out.get("usage", {}).get("completion_tokens", 0)


def schema(tools):
    def prop(t):
        if isinstance(t, list) and t and t[0] in ("string", "number", "integer") and len(t) == 1:
            return {"type": "array", "items": {"type": t[0]}}
        if isinstance(t, list):
            return {"type": "string", "enum": t}
        return {"type": t}
    return [{"type": "function", "function": {
        "name": name, "description": doc,
        "parameters": {"type": "object", "required": list(args),
                       "properties": {k: prop(v) for k, v in args.items()}}}}
        for name, doc, args in tools]


def parse_calls(msg):
    """[(id, name, args or None when the arguments are not a JSON object)]."""
    out = []
    for c in msg.get("tool_calls") or []:
        try:
            args = json.loads(c["function"]["arguments"] or "{}")
            args = args if isinstance(args, dict) else None
        except (ValueError, TypeError):
            args = None
        out.append((c.get("id", ""), c["function"]["name"], args))
    return out


# --- code --------------------------------------------------------------------------------

def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    return max(blocks, key=len) if blocks else (text or "")


def code_one(port, task):
    name, statement, _, tests = task
    prompt = ("Write Python 3 for the following. Reply with one ```python code block holding the "
              "complete definition (standard library only, no tests, no example calls).\n\n" + statement)
    msg, tokens = post(port, {"messages": [{"role": "user", "content": prompt}]})
    code = extract_code(msg.get("content"))
    with tempfile.TemporaryDirectory() as d:
        ok, out = run_python(code + "\n\n" + tests, d)
    return {"ok": ok, "tokens": tokens, "turns": 1, "cut": int(msg["cut"]),
            "detail": "" if ok else ("out of tokens; " if msg["cut"] else "") + out[-400:],
            "log": [msg.get("content"), msg["thought"][-2000:]]}


# --- calls -------------------------------------------------------------------------------

def _same(got, want):
    if isinstance(want, list):
        return isinstance(got, list) and sorted(map(str, got)) == sorted(map(str, want))
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        try:
            return abs(float(got) - want) < 1e-6
        except (TypeError, ValueError):
            return False
    norm = lambda v: str(v).strip().strip(".").casefold()  # noqa: E731
    if re.fullmatch(r"\d\d:\d\d", str(want)):  # a time: 16:30:00 and 4:30 PM are 16:30
        m = re.fullmatch(r"(\d{1,2}):(\d\d)(?::\d\d)?\s*([ap]m)?", norm(got))
        if not m:
            return False
        hour = int(m.group(1)) % 12 + 12 * (m.group(3) == "pm") if m.group(3) else int(m.group(1))
        return f"{hour:02d}:{m.group(2)}" == want
    return norm(got) == norm(want)


def calls_match(calls, want):
    """Every expected call matched by a distinct made call (name and the listed arguments),
    and no call left over."""
    left = [(n, a) for _, n, a in calls]
    for name, args in want:
        hit = next((c for c in left if c[0] == name and c[1] is not None
                    and all(_same(c[1].get(k), v) for k, v in args.items())), None)
        if hit is None:
            return False
        left.remove(hit)
    return not left


def calls_one(port, task):
    prompt, want = task
    msg, tokens = post(port, {"messages": [{"role": "user", "content": prompt}],
                              "tools": schema(T.CALL_TOOLS)})
    calls = parse_calls(msg)
    ok = calls_match(calls, want) and (bool(want) or bool((msg.get("content") or "").strip()))
    return {"ok": ok, "tokens": tokens, "turns": 1, "cut": int(msg["cut"]),
            "detail": "" if ok else json.dumps([(n, a) for _, n, a in calls])[:400],
            "log": [msg.get("content"), [(n, a) for _, n, a in calls]]}


# --- the tool loop of chain and fix ------------------------------------------------------

def loop(port, system, user, tools, execute, max_turns):
    """Run the conversation until the model answers without a tool call. `execute(name,
    args)` -> a JSON-able result, raising KeyError for an unknown tool. Returns the last
    message's text (None at the turn limit), and counts."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    stats = {"tokens": 0, "turns": 0, "calls": 0, "bad_calls": 0, "cut": 0, "log": []}
    known = {name: set(args) for name, _, args in tools}
    for _ in range(max_turns):
        msg, tokens = post(port, {"messages": messages, "tools": schema(tools)})
        stats["tokens"] += tokens
        stats["turns"] += 1
        stats["cut"] += msg["cut"]
        calls = parse_calls(msg)
        stats["log"].append({"say": msg.get("content"), "calls": [(n, a) for _, n, a in calls],
                             "thought": msg["thought"][-600:]})
        if not calls:
            return msg.get("content") or "", stats
        messages.append({"role": "assistant", "content": msg.get("content") or "",
                         "tool_calls": msg["tool_calls"]})
        for call_id, name, args in calls:
            stats["calls"] += 1
            if name not in known:
                result = {"error": f"unknown tool {name}"}
            elif args is None or not known[name] <= set(args):
                result = {"error": f"{name} needs a JSON object with {sorted(known[name])}"}
            else:
                try:
                    result = execute(name, args)
                except Exception as e:  # a tool must answer, whatever the arguments
                    result = {"error": f"{type(e).__name__}: {e}"}
            if isinstance(result, dict) and "error" in result and (name not in known or args is None or not known[name] <= set(args or {})):
                stats["bad_calls"] += 1
            messages.append({"role": "tool", "tool_call_id": call_id,
                             "content": json.dumps(result)[:6000]})
    return None, stats


# --- chain -------------------------------------------------------------------------------

def chain_right(answer, want):
    m = re.findall(r"ANSWER:\s*(.+)", answer or "")
    if not m:
        return False
    got = m[-1].strip().strip("*`.").strip()
    if isinstance(want, (int, float)):
        nums = re.findall(r"-?\d+(?:\.\d+)?", got.replace(",", ""))
        return bool(nums) and abs(float(nums[0]) - want) < 0.011
    return got.casefold() == str(want).casefold()


def chain_one(port, task):
    _, question, want = task
    system = ("You answer questions about a shop's customers and orders. The data is only "
              "reachable through the tools; never guess a value. When you know the answer, "
              "reply without a tool call and end with a line 'ANSWER: <value>'.")
    answer, stats = loop(port, system, question, T.CHAIN_TOOLS, T.chain_call, MAX_TURNS["chain"])
    ok = chain_right(answer, want)
    return {**stats, "ok": ok, "detail": "" if ok else f"want {want!r}, got {(answer or 'turn limit')[-160:]!r}"}


# --- fix ---------------------------------------------------------------------------------
FIX_TOOLS = [
    ("list_files", "The files of the repository.", {}),
    ("read_file", "A file's content.", {"path": "string"}),
    ("write_file", "Replace a file's whole content (or create it).", {"path": "string", "content": "string"}),
    ("run_tests", "Run the test suite (test_all.py); returns its output.", {}),
]


def fix_one(port, task):
    _, files, test, _ = task
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for name, content in files.items():
            (root / name).write_text(content)

        def execute(name, args):
            if name == "list_files":
                return sorted(p.name for p in root.iterdir()) + ["test_all.py"]
            if name == "run_tests":
                ok, out = run_python(test, d)
                return {"passed": ok, "output": out}
            path = (root / str(args["path"])).resolve()
            if root.resolve() not in path.parents or path.name == "test_all.py" and name == "write_file":
                return {"error": "path outside the repository, or the test file (read-only)"}
            if name == "read_file":
                if path.name == "test_all.py":
                    return {"content": test}
                return {"content": path.read_text()} if path.is_file() else {"error": "no such file"}
            path.write_text(str(args["content"]))
            return {"written": path.name}

        system = ("You are a coding agent in a small Python repository whose test suite fails. "
                  "Use the tools to inspect the files, fix the code (never the tests) and run "
                  "the tests. When they pass, reply 'DONE' without a tool call.")
        answer, stats = loop(port, system, "The tests fail. Find the bugs and fix them.",
                             FIX_TOOLS, execute, MAX_TURNS["fix"])
        ok, out = run_python(test, d)
    return {**stats, "ok": ok, "detail": "" if ok else ("turn limit; " if answer is None else "") + out[-300:]}


SUITES = {
    "code": (lambda: T.CODE, code_one, lambda t: t[0]),
    "calls": (lambda: T.CALLS, calls_one, lambda t: t[0][:48]),
    "chain": (T.chain_tasks, chain_one, lambda t: t[0]),
    "fix": (lambda: T.FIX, fix_one, lambda t: t[0]),
}


def selfcheck():
    """Every task's reference passes its own check, and every broken repository fails."""
    bad = []
    with tempfile.TemporaryDirectory() as d:
        for name, _, ref, tests in T.CODE:
            if not run_python(ref + "\n" + tests, d)[0]:
                bad.append(f"code {name}")
    for name, files, test, fixed in T.FIX:
        for label, content, want in (("broken", files, False), ("fixed", {**files, **fixed}, True)):
            with tempfile.TemporaryDirectory() as d:
                for f, text in content.items():
                    (Path(d) / f).write_text(text)
                if run_python(test, d)[0] != want:
                    bad.append(f"fix {name} ({label})")
    for prompt, want in T.CALLS:
        made = [("", n, a) for n, a in want]
        if not calls_match(made, want) or (want and calls_match(made[:-1], want)):
            bad.append(f"calls {prompt[:30]}")
    tasks = T.chain_tasks()
    if len({t[0] for t in tasks}) != len(tasks) or len(tasks) < 20:
        bad.append("chain tasks")
    for _, _, want in tasks:
        if not chain_right(f"so\nANSWER: {want}", want) or chain_right("ANSWER: 0", want):
            bad.append(f"chain answer {want}")
    print(f"code {len(T.CODE)}, calls {len(T.CALLS)}, chain {len(tasks)}, fix {len(T.FIX)} tasks: "
          + ("all references pass" if not bad else "BROKEN: " + ", ".join(bad)))
    return 1 if bad else 0


def run(args):
    out = ROOT / ".local" / f"agentic-{args.label}.jsonl"
    out.parent.mkdir(exist_ok=True)
    lock, summary = threading.Lock(), {}
    with open(out, "w") as log:
        for suite in args.suites or list(SUITES):
            items, one, key = SUITES[suite]
            tasks = [t for t in items() if not args.only or key(t) in args.only.split(",")]
            if not tasks:
                continue
            t0 = time.perf_counter()

            def work(task, one=one, key=key, suite=suite):
                try:
                    r = one(args.port, task)
                except Exception as e:  # a server error is a failed task, with its reason
                    r = {"ok": False, "tokens": 0, "turns": 0, "cut": 0, "detail": f"{type(e).__name__}: {e}", "log": []}
                r = {"suite": suite, "task": key(task), **r}
                with lock:
                    log.write(json.dumps(r) + "\n")
                    log.flush()
                return r

            with ThreadPoolExecutor(args.jobs) as pool:
                results = list(pool.map(work, tasks))
            secs = time.perf_counter() - t0
            n, ok = len(results), sum(r["ok"] for r in results)
            calls, bad = sum(r.get("calls", 0) for r in results), sum(r.get("bad_calls", 0) for r in results)
            summary[suite] = {"n": n, "passed": ok, "score": round(ok / n, 3),
                              "turns": round(sum(r["turns"] for r in results) / n, 2),
                              "tokens": sum(r["tokens"] for r in results), "seconds": round(secs, 1),
                              "calls": calls, "bad_calls": bad, "cut": sum(r["cut"] for r in results),
                              "failed": [r["task"] for r in results if not r["ok"]]}
            extra = f", {calls} tool calls ({bad} malformed), {summary[suite]['turns']} turns a task" if calls else ""
            cut = f", {summary[suite]['cut']} replies out of tokens" if summary[suite]["cut"] else ""
            print(f"{suite:6s} {ok}/{n} = {ok / n:.3f}{extra}{cut}; {summary[suite]['tokens']} tokens in {secs:.0f} s")
            for r in results:
                if not r["ok"]:
                    print(f"    failed {r['task']}: {r['detail'][:150]!r}")
    result = ROOT / ".local" / f"agentic-{args.label}.json"
    result.write_text(json.dumps(summary, indent=1))
    print(f"-> {result} (transcripts: {out})")


def main():
    if sys.argv[1:2] == ["selfcheck"]:
        sys.exit(selfcheck())
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run"])
    ap.add_argument("suites", nargs="*", choices=[*SUITES, []])
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--label", default="run")
    ap.add_argument("--only", default="", help="comma-separated task names")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default=None,
                    help="none, minimal, low, medium, high, xhigh, or a number 0.0-0.99 "
                         "(the chat template's default is 0.9)")
    args = ap.parse_args()
    global TEMPERATURE
    TEMPERATURE = args.temperature
    if args.reasoning_effort is not None:
        try:  # a number only goes through the template's arguments
            EFFORT["chat_template_kwargs"] = {"reasoning_effort": float(args.reasoning_effort)}
        except ValueError:
            EFFORT["reasoning_effort"] = args.reasoning_effort
    run(args)


if __name__ == "__main__":
    main()
