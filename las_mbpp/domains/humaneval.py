"""Code domain for HumanEval (164 tasks, one split).

Visible check  = the examples written in the function's docstring (the model sees them anyway).
Hidden grading = the dataset's check() function, which the workflow never sees.
Tasks whose docstring has no usable example have no runnable check; for those the workflow can ask the
three agents to vote on the first agent's code (see wants_vote).
"""
from __future__ import annotations

import ast
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

from las_mbpp.domains.code import CodeDomain

_SEPARATORS = ("should return", "returns", "outputs", "==>", "==", "=>", "\u279e", "\u2192", "->", "=")
MAX_VISIBLE = 6  # at most this many docstring examples are used as the visible check
VOTE_MARK = "Answer with exactly one word: YES or NO."


def _call_spans(text: str, name: str) -> Iterator[Tuple[int, int]]:
    """(start, end) of every balanced `name(...)` call in text."""
    for match in re.finditer(r"(?<![\w.])" + re.escape(name) + r"\(", text):
        depth, quote, i = 0, "", match.end() - 1
        while i < len(text):
            ch = text[i]
            if quote:
                if ch == "\\":
                    i += 1
                elif ch == quote:
                    quote = ""
            elif ch in "\"'":
                quote = ch
            elif ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
                if depth == 0:
                    yield match.start(), i + 1
                    break
            i += 1


def _literal_prefix(text: str) -> Optional[str]:
    """The longest prefix of text that is a Python literal (as source text), or None."""
    text = text.strip()
    low = text.lower()
    for word, value in (("true", "True"), ("false", "False")):
        if low.startswith(word) and not low[len(word):len(word) + 1].isalnum():
            return value
    for end in range(len(text), 0, -1):
        chunk = text[:end].strip()
        if not chunk or chunk[-1] in ",+-*/(":
            continue
        try:
            ast.literal_eval(chunk)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            continue
        return chunk
    return None


def _keyword_count(text: str) -> int:
    """Number of keyword arguments in text like `arr = [1, 2], k = 3`; 0 if it is not of that form."""
    try:
        node = ast.parse(f"f({text.strip().rstrip(',')})", mode="eval").body
    except SyntaxError:
        return 0
    if not isinstance(node, ast.Call) or node.args or not node.keywords:
        return 0
    try:
        for kw in node.keywords:
            ast.literal_eval(kw.value)
    except (ValueError, SyntaxError):
        return 0
    return len(node.keywords)


def _arg_forms(text: str, name: str) -> List[str]:
    """The call that a described input stands for: `x = 1, y = 2` -> f(x = 1, y = 2); `x = 1` or `1` -> f(1)."""
    text = text.strip().rstrip(",")
    if _keyword_count(text) >= 2:
        return [f"{name}({text})"]
    bare = text.split("=", 1)[1] if re.match(r"^[A-Za-z_]\w*\s*=(?!=)", text) else text
    lit = _literal_prefix(bare)
    return [f"{name}({lit})"] if lit is not None else []


def _expected_forms(tail: str) -> List[str]:
    """Possible expected values in the text after a separator, e.g. `19 - 5 - 6 = 8` gives 19 and 8."""
    out: List[str] = []
    for piece in (tail, tail.rsplit("=", 1)[-1] if "=" in tail else ""):
        lit = _literal_prefix(piece) if piece.strip() else None
        if lit is not None and lit not in out:
            out.append(lit)
    return out


def examples_from_prompt(prompt: str, name: str) -> List[str]:
    """Candidate assert statements read from the docstring examples.

    The reading is generous on purpose: every candidate is later checked against the reference solution, and only
    candidates that hold are kept. Forms understood: `>>> f(x)` with the result on the next line, `>>> g(f(x))`,
    `f(x) == y`, `f(x) ==> y`, `f(x) => y`, `f(x) -> y`, `f(x) # returns y`, `other_name(x) => y`,
    `For x = 1 the output should be y`, and `Input: ...` followed by `Output: ...`.
    """
    lines = [raw.strip() for raw in prompt.splitlines()]
    out: List[str] = []

    def add(call: str, expected: str) -> None:
        out.append(f"assert {call} == {expected}")

    for idx, full in enumerate(lines):
        line = full
        doctest = line.startswith(">>>")
        if doctest:
            line = line[3:].strip()
        if line.startswith("assert "):
            line = line[len("assert "):].strip()
        nxt = lines[idx + 1] if idx + 1 < len(lines) else ""

        spans = list(_call_spans(line, name))
        if not spans:  # the docstring may call the function by another name
            alias = re.match(r"^([A-Za-z_]\w*)\(", line)
            if alias and alias.group(1) not in ("print", "For", "for"):
                other = list(_call_spans(line, alias.group(1)))
                if other and other[0][0] == 0:
                    line = name + line[len(alias.group(1)):]
                    spans = list(_call_spans(line, name))
        if spans:
            start, end = spans[0]
            call, rest = line[start:end], line[end:].strip()
            inner = call[len(name) + 1:-1].strip()
            calls = [call]
            if re.fullmatch(r"[A-Za-z_]\w*", inner) and inner not in ("True", "False", "None"):
                calls.append(f'{name}("{inner}")')  # a string written without quotes
            if rest.startswith("#"):
                rest = rest[1:].strip()
            expected: List[str] = []
            for sep in _SEPARATORS:
                if rest.startswith(sep):
                    expected = _expected_forms(rest[len(sep):])
                    break
            else:
                if rest and start == 0:
                    expected = _expected_forms(rest)
            if start == 0:
                for c in calls:
                    for e in expected:
                        add(c, e)
            if doctest and nxt and not nxt.startswith(">>>"):
                lit = _literal_prefix(nxt)
                try:
                    expr = ast.parse(line, mode="eval").body  # also drops a trailing comment
                except SyntaxError:
                    expr = None
                if expr is not None and lit is not None and not isinstance(expr, ast.Compare):
                    add(ast.unparse(expr), lit)
            if doctest and start == 0 and not expected:
                try:
                    expr = ast.parse(line, mode="eval").body
                    if isinstance(expr, ast.Compare):
                        out.append(f"assert {ast.unparse(expr)}")
                except SyntaxError:
                    pass
            continue

        said = re.match(r"^[Ff]or\s+(.+?),?\s+the (?:output|result) should be\s+(.+)$", line)
        if said:
            for c in _arg_forms(said.group(1), name):
                for e in _expected_forms(said.group(2)):
                    add(c, e)
            continue
        given = re.match(r"^Input:\s*(.+)$", line)
        if given:
            for later in lines[idx + 1: idx + 3]:
                result = re.match(r"^Output:\s*(.+)$", later)
                if result:
                    for c in _arg_forms(given.group(1), name):
                        for e in _expected_forms(result.group(1)):
                            add(c, e)
                    break

    seen, unique = set(), []
    for item in out:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique[:40]


def _preamble(prompt: str, name: str) -> str:
    """Imports and helper functions that the prompt places before the target function."""
    match = re.search(r"^def\s+" + re.escape(name) + r"\s*\(", prompt, flags=re.M)
    head = prompt[: match.start()] if match else ""
    try:
        ast.parse(head)
        return head.strip()
    except SyntaxError:
        return "\n".join(line for line in head.splitlines() if line.startswith(("import ", "from ")))


class HumanEvalDomain(CodeDomain):
    name = "humaneval"

    def load_tasks(self, split: str, limit: Optional[int] = None, visible_k: int = 1) -> List[Dict[str, Any]]:
        from datasets import load_dataset
        from las_mbpp.workflows.mbpp_las_distilbert import evaluate_code

        if split != "test":
            raise ValueError("HumanEval has a single split. Use --split test.")
        tasks: List[Dict[str, Any]] = []
        dropped = 0
        for rec in load_dataset("openai/openai_humaneval", split="test"):
            entry = str(rec["entry_point"])
            prompt = str(rec["prompt"])
            setup = _preamble(prompt, entry)
            reference = prompt + str(rec["canonical_solution"])
            candidates = examples_from_prompt(prompt, entry)
            visible: List[str] = []
            if candidates:  # keep only candidates that the reference solution itself satisfies
                probe = {"function_name": entry, "setup_code": setup}
                if evaluate_code({**probe, "tests": candidates}, reference, timeout_sec=20.0).get("passed_all"):
                    visible = list(candidates)
                else:
                    visible = [c for c in candidates
                               if evaluate_code({**probe, "tests": [c]}, reference, timeout_sec=10.0).get("passed_all")]
                dropped += len(candidates) - len(visible)
                visible = visible[:MAX_VISIBLE]
            tasks.append({
                "domain": self.name, "split": split, "task_id": int(str(rec["task_id"]).split("/")[-1]),
                "description": f"Complete the Python function `{entry}` so that it does what its docstring says. "
                               "Return the complete function, with any imports it needs.",
                "question": prompt, "prompt_stub": prompt, "function_name": entry, "setup_code": setup,
                "reference_code": reference, "tests": visible,
                "all_tests": [str(rec["test"]) + f"\n\ncheck({entry})\n"],
            })
        tasks.sort(key=lambda t: t["task_id"])
        with_check = sum(1 for t in tasks if t["tests"])
        print(f"HumanEval: {len(tasks)} tasks | with docstring examples (runnable check): {with_check} | "
              f"without (vote branch): {len(tasks) - with_check} | candidate examples rejected by the reference: {dropped}", flush=True)
        return tasks[:limit] if limit else tasks

    # ---- per-task switches read by the workflow --------------------------
    def task_has_check(self, task: Dict[str, Any]) -> bool:
        return bool(task["tests"])

    def wants_vote(self, task: Dict[str, Any]) -> bool:
        return not task["tests"]

    # ---- evaluation -------------------------------------------------------
    def _run(self, task: Dict[str, Any], answer: str, tests: List[str]) -> Dict[str, Any]:
        from las_mbpp.workflows.mbpp_las_distilbert import evaluate_code

        cache = task.setdefault("_eval_cache", {})
        key = (answer, tuple(tests))  # visible and hidden lists can have the same length here
        if key not in cache:
            cache[key] = evaluate_code({**task, "tests": tests}, answer, timeout_sec=self.eval_timeout_sec)
        return cache[key]

    def evidence(self, task: Dict[str, Any], answer: str) -> Dict[str, float]:
        if task["tests"]:
            return super().evidence(task, answer)
        if not answer:
            return {"parsed": 0.0}
        try:
            ast.parse(answer)
            return {"parsed": 1.0}
        except SyntaxError:
            return {"parsed": 0.0}

    # ---- prompts ----------------------------------------------------------
    def prompt(self, stage: str, task: Dict[str, Any], **ctx: Any) -> str:
        if stage == "vote":
            fence = "`" * 3
            return (
                f"You are Reviewer {ctx['agent']}.\n"
                "Decide whether the candidate code below correctly implements the function described.\n\n"
                f"Function to implement:\n{task['prompt_stub']}\n\n"
                f"Candidate code:\n{fence}python\n{ctx['current']}\n{fence}\n\n"
                f"{VOTE_MARK}"
            )
        return super().prompt(stage, task, **ctx)
