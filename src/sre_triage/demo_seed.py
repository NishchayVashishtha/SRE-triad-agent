"""Idempotent Cloud Sandbox seeding: runs real ADK workflows (+ A2A critic if running) on first boot.

Creates:
1. One completed case (`payment_failure`: diagnosed -> approved -> remediated -> verified -> learned into memory)
2. One active HITL case (`cart_cpu_limit`: critic revise -> round-2 traces -> accepted -> paused at awaiting_approval)
   leaving `cart_cpu_limit` injected so Live Health shows anomalies and approving genuinely fixes it.
3. Real sandbox evaluation results (`data/eval.json`) across all 5 scenarios in multi & single modes
   (executed in an isolated temp directory so the Incidents list stays clean and focused).
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from .config import Settings, get_settings
from .demo_sandbox import DEMO_MODEL, DemoBackends, DemoScriptedLlm
from .faults import SCENARIOS, inject, reset, score
from .workflow import Triage


def _seed_eval(eval_path: Path, settings: Settings) -> list[dict]:
    results: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="sre_eval_") as tmp:
        tmp_dir = Path(tmp)
        eval_settings = settings.model_copy(update={
            "data_dir": tmp_dir,
            "verify_wait_seconds": 0,
            "demo_mode": True,
            "critic_a2a_url": "",
        })
        backends = DemoBackends(tmp_dir)
        triage = Triage(eval_settings, backends=backends, model_factory=lambda _m: DemoScriptedLlm())
        for sid, scenario in SCENARIOS.items():
            for mode in ("multi", "single"):
                reset(backends)
                started = time.time() - 180
                inject(scenario, backends)
                case_id = triage.open_case(scenario.symptom, start=started, mode=mode,
                                           model=DEMO_MODEL, scenario=sid)
                triage.run(case_id)
                if triage.pending(case_id) is not None:
                    triage.decide_case(case_id, approved=True)
                meta = triage.cases.get(case_id)
                results.append({
                    "case": case_id,
                    "scenario": sid,
                    "mode": mode,
                    "status": meta["status"],
                    "score": score(scenario, meta.get("report")),
                    "stats": meta.get("stats", {}),
                    "report": meta.get("report"),
                })
        reset(backends)
    tmp_eval = eval_path.with_suffix(".tmp")
    tmp_eval.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    tmp_eval.replace(eval_path)
    return results


def seed_demo(settings: Settings | None = None, *, include_eval: bool = True) -> dict[str, list[str]]:
    cfg = settings or get_settings()
    if not cfg.demo_mode:
        return {"seeded_cases": [], "eval": []}
    backends = DemoBackends(cfg.data_dir)
    # Seed with deterministic DemoScriptedLlm so startup never burns API quota or stalls without keys
    triage = Triage(cfg.model_copy(update={"verify_wait_seconds": 0}), backends=backends,
                    model_factory=lambda _m: DemoScriptedLlm())
    seeded_cases: list[str] = []

    if not triage.cases.list():
        # 1. Completed case: payment_failure -> approve -> remediate -> verify -> learn into SqliteMemoryService
        reset(backends)
        pay = SCENARIOS["payment_failure"]
        inject(pay, backends)
        pay_case = triage.open_case(pay.symptom, start=time.time() - 180, mode="multi",
                                    model=DEMO_MODEL, scenario=pay.id)
        triage.run(pay_case)
        if triage.pending(pay_case) is not None:
            triage.decide_case(pay_case, approved=True)
        seeded_cases.append(pay_case)

        # Ensure strict timestamp separation so the active HITL case sorts first
        time.sleep(0.05)

        # 2. Active HITL case: cart_cpu_limit -> critic revise -> round 2 traces -> awaiting_approval
        reset(backends)
        cart = SCENARIOS["cart_cpu_limit"]
        inject(cart, backends)
        cart_case = triage.open_case(cart.symptom, start=time.time() - 180, mode="multi",
                                     model=DEMO_MODEL, scenario=cart.id)
        triage.run(cart_case)
        seeded_cases.append(cart_case)

    eval_results: list[dict] = []
    eval_path = cfg.data_dir / "eval.json"
    if include_eval and not eval_path.exists():
        eval_results = _seed_eval(eval_path, cfg)

    return {"seeded_cases": seeded_cases, "eval": [r["scenario"] + ":" + r["mode"] for r in eval_results]}


def main() -> int:
    settings = get_settings()
    if not settings.demo_mode:
        print("SRE_DEMO_MODE is not enabled; skipping demo seed.")
        return 0
    summary = seed_demo(settings)
    print(f"demo_seed: cases={summary['seeded_cases']} eval_runs={len(summary['eval'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
