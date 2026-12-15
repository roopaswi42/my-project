"""Run generated code in a child process that is killed on timeout. Standard library only."""
from __future__ import annotations

import multiprocessing as mp
import signal
from typing import Any, Callable, Dict, List, Sequence, Tuple


def _child(conn: Any, fn: Callable[..., Any], args: Tuple[Any, ...]) -> None:
    try:
        conn.send(("ok", fn(*args)))
    except BaseException as exc:  # noqa: BLE001
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def run_isolated(fn: Callable[..., Any], args: Tuple[Any, ...], timeout_sec: float) -> Tuple[str, Any]:
    """Run fn(*args) in a child process. Returns ("ok", result), ("error", message) or ("timeout", None)."""
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context()
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(child_conn, fn, args), daemon=True)
    proc.start()
    child_conn.close()
    try:
        if parent_conn.poll(timeout_sec):
            try:
                return parent_conn.recv()
            except EOFError:
                return "error", "worker exited without a result"
        return "timeout", None
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(timeout=5)
        parent_conn.close()


def _normalize(value: Any, depth: int = 0) -> Any:
    """Make results comparable: round floats, order sets and dicts, cap size."""
    if depth > 6:
        return "<deep>"
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return "nan" if value != value else round(value, 9)
    if isinstance(value, (int, str, bytes)):
        text = repr(value)
        return value if len(text) <= 500 else text[:500]
    if isinstance(value, (list, tuple)):
        return [type(value).__name__] + [_normalize(v, depth + 1) for v in list(value)[:200]]
    if isinstance(value, (set, frozenset)):
        return ["set"] + sorted(repr(_normalize(v, depth + 1)) for v in list(value)[:200])
    if isinstance(value, dict):
        items = [(repr(_normalize(k, depth + 1)), _normalize(v, depth + 1)) for k, v in list(value.items())[:200]]
        return ["dict"] + sorted(items, key=lambda kv: kv[0])
    return repr(value)[:500]


class _CallTimeout(BaseException):
    pass


def _raise_timeout(signum: int, frame: Any) -> None:
    raise _CallTimeout()


def signature_worker(code: str, setup_code: str, calls: Sequence[str], per_call_timeout: float) -> List[Any]:
    """Behaviour signature of `code`: one normalised outcome per call expression."""
    namespace: Dict[str, Any] = {}
    try:
        if setup_code:
            exec(setup_code, namespace)
        exec(code, namespace)
    except BaseException as exc:  # noqa: BLE001
        return [["load_error", type(exc).__name__]] * len(calls)
    use_timer = hasattr(signal, "setitimer")
    if use_timer:
        signal.signal(signal.SIGALRM, _raise_timeout)
    out: List[Any] = []
    for call in calls:
        try:
            if use_timer:
                signal.setitimer(signal.ITIMER_REAL, per_call_timeout)
            out.append(["ok", _normalize(eval(call, namespace))])  # noqa: S307 - same trust level as running tests
        except _CallTimeout:
            out.append(["timeout"])
        except BaseException as exc:  # noqa: BLE001
            out.append(["exc", type(exc).__name__])
        finally:
            if use_timer:
                signal.setitimer(signal.ITIMER_REAL, 0)
    return out