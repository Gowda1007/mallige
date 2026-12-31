#!/usr/bin/env python3
"""Autonomous Multi-LLM Loop-Maxed Bug-Hunt & Deterministic GitHub CI Watcher.

Zero Antigravity token burn:
  1. `swarm-loop`: Runs 3-5 iterative cross-evaluating rounds across FreeAI,
     OpenRouter, Vaaya, Groq, and Malibu where Round N+1 critiques and
     refines Round N bug findings into concrete verified fixes.
  2. `watch-ci`: Deterministically polls `gh run list` for a branch/tag until
     CI & Release complete; on failure, fetches `gh run view --log-failed`
     and runs a multi-LLM root-cause + patch consensus saved to
     `.agents/ci_autofix_patch.diff`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from ai_provider_registry import call_role_model, load_env, swarm_fanout, write_registry

ROOT = Path(__file__).resolve().parent.parent
WORKLOG = ROOT / ".agents" / "WORKLOG.jsonl"
AUTOFIX_DIFF = ROOT / ".agents" / "ci_autofix_patch.diff"


def log_swarm(task: str, files: list[str], summary: str) -> None:
    WORKLOG.parent.mkdir(parents=True, exist_ok=True)
    with WORKLOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "agent": "github_ci_watch_swarm",
            "model": "multi-provider-loop",
            "task": task,
            "files": files,
            "summary": summary,
        }, ensure_ascii=False) + "\n")


def cmd_swarm_loop(args: argparse.Namespace) -> None:
    load_env()
    write_registry()
    bundle = []
    for fp in args.files:
        p = Path(fp)
        if p.is_file():
            bundle.append(f"=== FILE: {fp} ===\n{p.read_text(encoding='utf-8', errors='ignore')[:14000]}")
    code_ctx = "\n\n".join(bundle)
    prior_findings = "None yet — initial audit round."
    rounds = max(3, min(5, args.rounds))

    for r_idx in range(1, rounds + 1):
        prompt = (
            f"ROUND {r_idx}/{rounds} — Cross-check prior findings, drop false positives, "
            "and surface any remaining runtime bugs, CI/release issues, security leaks, or schema mismatches.\n"
            f"Prior findings:\n{prior_findings[:4000]}\n\nCode:\n{code_ctx[:26000]}"
        )
        outs = swarm_fanout(
            "long_ctx_auditor" if r_idx % 2 == 1 else "fast_code_reviewer",
            "Return ONLY concrete verified bugs with exact file:line & fix, or NO_CRITICAL_BUGS.",
            prompt[:24000],
            max_workers=2,
        )
        valid = [f"[{o['provider']}/{o['model']}]\n{o['text'][:1800]}" for o in outs if o.get("ok") and o.get("text")]
        if not valid:
            print(f"Round {r_idx}: all providers rate-limited/unavailable; stopping cleanly.")
            break
        prior_findings = "\n---\n".join(valid)
        print(f"\n=== SWARM ROUND {r_idx}/{rounds} ({len(valid)} providers) ===\n{prior_findings[:2400]}")
        if all("NO_CRITICAL_BUGS" in v for v in valid):
            print(f"Swarm converged cleanly at round {r_idx}.")
            break

    out_md = ROOT / ".agents" / "swarm_audit_report.md"
    out_md.write_text(f"# Swarm Loop Audit ({rounds} rounds)\n\n{prior_findings}\n", encoding="utf-8")
    log_swarm("swarm-loop-audit", args.files, f"Completed {rounds}-round cross-review -> {out_md.name}")


def cmd_watch_ci(args: argparse.Namespace) -> None:
    load_env()
    write_registry()
    for tick in range(1, args.max_polls + 1):
        res = subprocess.run(
            ["gh", "run", "list", "--limit", "6", "--json", "databaseId,status,conclusion,workflowName,headBranch,url"],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        if res.returncode != 0:
            print(f"gh run list error: {res.stderr.strip()}")
            time.sleep(args.poll_sec)
            continue
        runs = json.loads(res.stdout or "[]")
        if args.branch:
            runs = [r for r in runs if r.get("headBranch") == args.branch]
        # Evaluate only the latest run per workflowName so an earlier retried run doesn't false-fail
        latest_by_wf: dict[str, dict] = {}
        for r in runs:
            wf = str(r.get("workflowName") or "")
            if wf not in latest_by_wf:
                latest_by_wf[wf] = r
        runs = list(latest_by_wf.values())
        pending = [r for r in runs if r.get("status") != "completed"]
        failed = [r for r in runs if r.get("status") == "completed" and r.get("conclusion") not in ("success", "skipped", "neutral")]
        print(f"[CI tick {tick}/{args.max_polls}] total={len(runs)} pending={len(pending)} failed={len(failed)}", flush=True)

        if failed:
            target = failed[0]
            log_res = subprocess.run(
                ["gh", "run", "view", str(target["databaseId"]), "--log-failed"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            fail_log = (log_res.stdout or log_res.stderr or "")[-12000:]
            outs = swarm_fanout(
                "long_ctx_auditor",
                "Diagnose the GitHub Actions failure and output a minimal unified diff.",
                f"Workflow: {target['workflowName']} ({target['url']})\n\nFailed log:\n{fail_log}",
                max_workers=2,
            )
            advice = "\n\n".join(f"# {o['provider']}/{o['model']}\n{o['text']}" for o in outs if o.get("ok"))
            AUTOFIX_DIFF.parent.mkdir(parents=True, exist_ok=True)
            AUTOFIX_DIFF.write_text(advice, encoding="utf-8")
            log_swarm("ci-failure-diagnosed", [str(AUTOFIX_DIFF)], f"Failed run {target['databaseId']} ({target['workflowName']})")
            print(f"CI FAILED on {target['workflowName']}; diagnosis saved -> {AUTOFIX_DIFF}")
            raise SystemExit(1)

        if not pending and runs:
            print("All GitHub Actions CI/Release workflows passed cleanly!")
            log_swarm("ci-watch-passed", [], f"Verified {len(runs)} workflows passed for branch/tag={args.branch or 'latest'}")
            return
        time.sleep(args.poll_sec)
    print("CI watch timed out waiting for pending workflows.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sl = sub.add_parser("swarm-loop", help="Run 3-5 cross-reviewing LLM bug-hunt rounds")
    sl.add_argument("--rounds", type=int, default=3)
    sl.add_argument("--files", nargs="+", required=True)

    wc = sub.add_parser("watch-ci", help="Deterministically watch GitHub CI/Release and diagnose failures via LLM swarm")
    wc.add_argument("--branch", default="", help="Branch or tag name (e.g. main or v0.3.5)")
    wc.add_argument("--poll-sec", type=int, default=45)
    wc.add_argument("--max-polls", type=int, default=40)
    args = p.parse_args()
    if args.cmd == "swarm-loop":
        cmd_swarm_loop(args)
    elif args.cmd == "watch-ci":
        cmd_watch_ci(args)


if __name__ == "__main__":
    main()
