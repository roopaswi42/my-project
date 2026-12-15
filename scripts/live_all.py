#!/usr/bin/env python3
"""Live runs of every policy on every benchmark, one after another, and one table of the results.

  python scripts/live_all.py run   --seeds 1          # start the chain for seed 1 (finished runs are skipped)
  python scripts/live_all.py run   --seeds 1 --dry_run  # only print the commands
  python scripts/live_all.py table --seeds 1 2        # the table, from whatever has finished

Policies: first (first agent only), rule (simple rule), frozen (frozen controller), hybrid (rule + controller),
gate (our gates), full (full workflow). The settings (model, number of tasks, temperature, ...) are copied from the
saved full-workflow run of each benchmark, so live runs and saved runs are comparable.
The full workflow for the reference seed is not run again: the saved run IS that live run.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ["first", "frozen", "hybrid", "rule", "gate", "full"]  # cheapest first
LABELS = {"full": "full workflow", "first": "first agent only", "rule": "simple rule", "frozen": "frozen controller",
          "hybrid": "rule + controller", "gate": "our gates"}
COPIED = ["model", "max_tokens", "temperature", "repair_mode", "visible_tests_k", "equivalence", "eval_timeout_sec", "llm_api"]


def reference(pattern: str, domain: str) -> Path:
    found = sorted(glob.glob(str(ROOT / pattern.format(domain=domain))))
    if not found:
        sys.exit(f"No saved full-workflow run matches {pattern.format(domain=domain)}")
    return Path(found[-1])


def finished(name: str) -> Optional[Path]:
    found = [Path(p) for p in sorted(glob.glob(str(ROOT / "results" / f"*_{name}"))) if (Path(p) / "summary.csv").exists()]
    return found[-1] if found else None


def command(policy: str, domain: str, seed: int, cfg: Dict[str, Any], scorer: str, name: str) -> List[str]:
    module = "las_mbpp.workflows.skip_workflow" if policy == "full" else "las_mbpp.workflows.skip_deploy"
    cmd = [sys.executable, "-m", module, "--domain", domain, "--split", str(cfg.get("split", "test")), "--seed", str(seed), "--run_name", name]
    for key in COPIED:
        if cfg.get(key) is not None:
            cmd += [f"--{key}", str(cfg[key])]
    if cfg.get("limit") is not None:
        cmd += ["--limit", str(cfg["limit"])]
    if policy == "full":
        cmd += ["--branch_dps", str(cfg.get("branch_dps", "first"))]
    else:
        cmd += ["--policy", policy]
        if policy in ("frozen", "hybrid"):
            cmd += ["--scorer", scorer]
    return cmd


def run(args: argparse.Namespace) -> None:
    log_dir = ROOT / "artifacts" / "skip" / "live"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"OLLAMA_BASE_URL = {os.environ.get('OLLAMA_BASE_URL', '(not set: the default port will be used)')}")
    plan = []
    for seed in args.seeds:
        for policy in [p for p in POLICIES if p in args.policies]:
            for domain in args.domains:
                ref = reference(args.ref, domain)
                cfg = json.loads((ref / "run_config.json").read_text())
                name = f"live_{policy}_{domain}_s{seed}"
                if policy == "full" and not args.no_reuse and str(cfg.get("seed")) == str(seed):
                    print(f"reuse   {name:<32} <- {ref.name} (the saved full-workflow run with this seed)")
                    continue
                if finished(name):
                    print(f"done    {name:<32} <- {finished(name).name}")
                    continue
                plan.append((name, command(policy, domain, seed, cfg, args.scorer, name)))
    print(f"\n{len(plan)} runs to do, in this order:")
    for name, cmd in plan:
        print(f"  {name}" + (f"\n      {' '.join(cmd[1:])}" if args.dry_run else ""))
    if args.dry_run:
        return
    for i, (name, cmd) in enumerate(plan, 1):
        t0 = time.time()
        print(f"\n[{i}/{len(plan)}] {name} started {time.strftime('%H:%M:%S')} | log: artifacts/skip/live/{name}.txt", flush=True)
        with (log_dir / f"{name}.txt").open("w") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:  # type: ignore[union-attr]
                log.write(line)
                log.flush()
                if line.startswith(("Tasks:", "Mean total tokens", "How tasks ended", "[TASK ERROR]", "Traceback")):
                    print("   " + line.rstrip(), flush=True)
            code = proc.wait()
        print(f"   finished in {(time.time() - t0) / 60:.1f} min" + ("" if code == 0 else f" | EXIT CODE {code}: see the log"), flush=True)
    print("\nAll runs done. Table: python scripts/live_all.py table --seeds " + " ".join(str(s) for s in args.seeds))


def read(folder: Path) -> Dict[str, float]:
    rows = list(csv.DictReader((folder / "summary.csv").open()))
    n = len(rows)
    return {"n": n, "acc": 100.0 * sum(r["final_is_correct"] == "True" for r in rows) / max(1, n),
            "tok": sum(float(r["total_tokens"]) for r in rows) / max(1, n)}


def table(args: argparse.Namespace) -> None:
    for domain in args.domains:
        ref = reference(args.ref, domain)
        cfg = json.loads((ref / "run_config.json").read_text())
        print(f"\n== {domain}  | live runs | model {cfg.get('model')}")
        print(f"   {'policy':<20}" + "".join(f"{'seed ' + str(s) + ' acc':>13}{'tokens':>8}" for s in args.seeds) + f"{'mean acc':>11}{'tokens':>8}{'tasks':>7}")
        for policy in ["full", "first", "rule", "frozen", "hybrid", "gate"]:
            cells, got = "", []
            for seed in args.seeds:
                folder = finished(f"live_{policy}_{domain}_s{seed}")
                if folder is None and policy == "full" and str(cfg.get("seed")) == str(seed):
                    folder = ref
                if folder is None:
                    cells += f"{'-':>13}{'-':>8}"
                    continue
                m = read(folder)
                got.append(m)
                cells += f"{m['acc']:>12.2f}%{m['tok']:>8.0f}"
            mean = f"{sum(m['acc'] for m in got) / len(got):>10.2f}%{sum(m['tok'] for m in got) / len(got):>8.0f}{int(got[0]['n']):>7}" if got else ""
            print(f"   {LABELS[policy]:<20}{cells}{mean}")
    print("\n'-' = that run has not finished yet. The mean is over the seeds that have finished.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Live runs of every policy on every benchmark, and one table.")
    ap.add_argument("cmd", choices=["run", "table"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--domains", nargs="+", default=["code", "humaneval", "math"], help="code = MBPP, math = GSM8K")
    ap.add_argument("--policies", nargs="+", default=POLICIES, choices=POLICIES)
    ap.add_argument("--scorer", default="artifacts/skip/frozen.json")
    ap.add_argument("--ref", default="results/2026*_c7_{domain}_test_s1", help="The saved full-workflow run of each benchmark.")
    ap.add_argument("--no_reuse", action="store_true", help="Run the full workflow again even for the seed of the saved run.")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else table(args)


if __name__ == "__main__":
    main()
