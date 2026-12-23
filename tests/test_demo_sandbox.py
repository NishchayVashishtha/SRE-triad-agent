"""End-to-end tests for Cloud Sandbox Mode (SRE_DEMO_MODE=1), A2A Critic, demo_seed, and UI pages."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sre_triage import adk_view
from sre_triage.a2a_critic import agent_card, build_app
from sre_triage.cli import main as cli_main
from sre_triage.config import Settings, get_settings
from sre_triage.demo_sandbox import DEMO_MODEL, DemoBackends, DemoScriptedLlm, make_backends
from sre_triage.demo_seed import seed_demo
from sre_triage.faults import SCENARIOS, inject, reset, score
from sre_triage.llm import FallbackLlm, make_model
from sre_triage.tools import Window, health_scan
from sre_triage.workflow import Triage

UI = str(Path(__file__).resolve().parents[1] / "src" / "sre_triage" / "ui.py")


def _clear_keys(monkeypatch) -> None:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY",
                "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_a2a_server(model):
    import uvicorn

    port = _free_port()
    config = uvicorn.Config(build_app(model, host="127.0.0.1", port=port),
                            host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            card = agent_card(url)
            if card.get("name") == "critic":
                return server, thread, url
        except Exception:
            time.sleep(0.1)
    server.should_exit = True
    thread.join(timeout=3)
    raise RuntimeError("A2A critic test server did not start in time")


def test_make_model_switches_between_demo_and_live_keys(monkeypatch):
    _clear_keys(monkeypatch)
    demo_cfg = Settings(demo_mode=True)
    assert isinstance(make_model(demo_cfg), DemoScriptedLlm)

    live_cfg = Settings(demo_mode=False)
    assert isinstance(make_model(live_cfg), FallbackLlm)

    # Supplying a live key in demo mode switches seamlessly to FallbackLlm
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_only")
    chosen = make_model(demo_cfg)
    assert isinstance(chosen, FallbackLlm)
    assert any(m.startswith("groq/") for m in chosen.names)

    # Explicitly choosing demo/scripted still uses DemoScriptedLlm
    assert isinstance(make_model(demo_cfg, model=DEMO_MODEL), DemoScriptedLlm)


@pytest.mark.parametrize("scenario_id", list(SCENARIOS))
@pytest.mark.parametrize("mode", ["multi", "single"])
def test_all_scenarios_run_end_to_end_in_sandbox(tmp_path, monkeypatch, scenario_id, mode):
    _clear_keys(monkeypatch)
    settings = Settings(data_dir=tmp_path, demo_mode=True, verify_wait_seconds=0)
    backends = make_backends(settings)
    assert isinstance(backends, DemoBackends)
    scenario = SCENARIOS[scenario_id]
    reset(backends)
    inject(scenario, backends)

    triage = Triage(settings, backends=backends)
    case_id = triage.open_case(scenario.symptom, start=time.time() - 180, mode=mode,
                               model=DEMO_MODEL, scenario=scenario_id)
    state = triage.run(case_id)
    report = state["report"]
    result = score(scenario, report)
    assert result["correct"], f"{scenario_id}/{mode}: {report}"
    assert result["remediation"], f"{scenario_id}/{mode}: {report}"

    if mode == "multi" and scenario_id in ("cart_cpu_limit", "cart_cpu_limit_decoys"):
        assert [c["verdict"] for c in state["critiques"]] == ["revise", "accept"]
        assert any(f["agent"] == "traces" and f["round"] == 2 for f in state["findings"])
    if mode == "multi" and scenario_id == "cart_cpu_limit_decoys":
        joined_hyps = json.dumps(report.get("hypotheses") or [])
        assert "emitRawPii" in joined_hyps or "0.75" in joined_hyps

    if scenario.remediation is not None:
        assert triage.cases.get(case_id)["status"] == "awaiting_approval"
        after = triage.decide_case(case_id, approved=True)
        assert after["recovery"]["recovered"] is True
        assert triage.cases.get(case_id)["status"] == "resolved"
    else:
        assert triage.cases.get(case_id)["status"] == "inconclusive"


def test_sandbox_operator_rejection_with_feedback_reinvestigates(tmp_path, monkeypatch):
    _clear_keys(monkeypatch)
    settings = Settings(data_dir=tmp_path, demo_mode=True, verify_wait_seconds=0)
    backends = make_backends(settings)
    inject(SCENARIOS["cart_cpu_limit"], backends)
    triage = Triage(settings, backends=backends)
    case_id = triage.open_case("Checkout latency is elevated", start=time.time() - 180, model=DEMO_MODEL)
    triage.run(case_id)
    assert triage.cases.get(case_id)["status"] == "awaiting_approval"

    state = triage.decide_case(case_id, approved=False, feedback="Check recommendation CPU too")
    assert state["operator_feedback"] == ["Check recommendation CPU too"]
    assert triage.pending(case_id) is not None
    assert "operator feedback" in state["report"]["summary"].lower()

    triage.decide_case(case_id, approved=False)
    assert triage.cases.get(case_id)["status"] == "rejected"


def test_live_a2a_critic_and_demo_seed_idempotence(tmp_path, monkeypatch):
    _clear_keys(monkeypatch)
    server, thread, url = _start_a2a_server(DemoScriptedLlm())
    try:
        card = agent_card(url)
        assert card["name"] == "critic"

        settings = Settings(data_dir=tmp_path, demo_mode=True, verify_wait_seconds=0, critic_a2a_url=url)
        first = seed_demo(settings, include_eval=True)
        assert len(first["seeded_cases"]) == 2
        assert len(first["eval"]) == len(SCENARIOS) * 2

        # Second run is strictly idempotent
        second = seed_demo(settings, include_eval=True)
        assert second == {"seeded_cases": [], "eval": []}

        triage = Triage(settings)
        cases = triage.cases.list()
        assert len(cases) == 2
        by_scenario = {c["scenario"]: c for c in cases}
        assert by_scenario["payment_failure"]["status"] == "resolved"
        assert by_scenario["cart_cpu_limit"]["status"] == "awaiting_approval"

        # Both seeded cases used the real remote A2A Critic; cart_cpu_limit ran the revise -> traces -> accept loop
        pay_state = triage.state(by_scenario["payment_failure"]["id"])
        assert [c["verdict"] for c in pay_state["critiques"]] == ["accept"]
        assert all(c.get("via") == "a2a" for c in pay_state["critiques"])
        cart_state = triage.state(by_scenario["cart_cpu_limit"]["id"])
        assert [c["verdict"] for c in cart_state["critiques"]] == ["revise", "accept"]
        assert all(c.get("via") == "a2a" for c in cart_state["critiques"])
        assert any(f["agent"] == "traces" and f["round"] == 2 for f in cart_state["findings"])
        for cid in (by_scenario["payment_failure"]["id"], by_scenario["cart_cpu_limit"]["id"]):
            session = triage.session(cid)
            assert len(adk_view.a2a_events(session.events)) >= 1

        # Cart fault remains injected so Live Health displays anomalies
        now = time.time()
        scan = health_scan(triage.backends, Window(now - 120, now, 300))
        assert scan["cart"]["anomalies"] and scan["checkout"]["anomalies"]

        # Memory contains seeded runbooks + resolved payment_failure incident
        mem_ids = {m["id"] for m in triage.memory.all()}
        assert by_scenario["payment_failure"]["id"] in mem_ids
        assert len(mem_ids) >= 6

        # eval.json written cleanly
        eval_data = json.loads((tmp_path / "eval.json").read_text(encoding="utf-8"))
        assert len(eval_data) == 10
        assert all(r["score"]["correct"] for r in eval_data)

        # Approving the active cart_cpu_limit case resolves it and clears Live Health alerts
        cart_id = by_scenario["cart_cpu_limit"]["id"]
        after = triage.decide_case(cart_id, approved=True)
        assert after["recovery"]["recovered"] is True
        assert triage.cases.get(cart_id)["status"] == "resolved"
        now2 = time.time()
        scan2 = health_scan(triage.backends, Window(now2 - 120, now2, 300))
        assert all(not h["anomalies"] for h in scan2.values())
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_sandbox_doctor_exits_zero(tmp_path, monkeypatch, capsys):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("SRE_DEMO_MODE", "1")
    monkeypatch.setenv("SRE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("SRE_CRITIC_A2A_URL", raising=False)
    get_settings.cache_clear()
    try:
        rc = cli_main(["doctor"])
        out = capsys.readouterr().out
        assert rc == 0
        assert "demo/scripted" in out
        assert "FAIL" not in out
    finally:
        get_settings.cache_clear()


def test_ui_pages_render_in_cloud_sandbox_mode(tmp_path, monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("SRE_DEMO_MODE", "1")
    monkeypatch.setenv("SRE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("SRE_CRITIC_A2A_URL", raising=False)
    get_settings.cache_clear()
    st.cache_resource.clear()
    try:
        seed_demo(get_settings(), include_eval=True)

        # Default Incidents page
        at = AppTest.from_file(UI, default_timeout=60).run()
        assert not at.exception
        assert any("Cloud Sandbox Mode" in i.value for i in at.sidebar.info)
        assert at.title[0].value.startswith("🚨")

        # Inside ADK, Memory, Evaluation pages (restore st.navigation so subsequent tests are unaffected)
        for fn_name, expected_title in (
            ("adk_page", "🧩 Inside ADK"),
            ("memory_page", "🧠 Incident memory"),
            ("evaluation_page", "📊 Evaluation"),
        ):
            script = f"""
import streamlit as st
_orig_nav = st.navigation
try:
    st.navigation = lambda pages, **_: type("Nav", (), {{"run": lambda self: None}})()
    ui = {{"__file__": {UI!r}, "__name__": "__main__"}}
    exec(compile(open({UI!r}, encoding="utf-8").read(), {UI!r}, "exec"), ui)
    ui[{fn_name!r}]()
finally:
    st.navigation = _orig_nav
"""
            page = AppTest.from_string(script, default_timeout=60).run()
            assert not page.exception, f"{fn_name}: {page.exception}"
            assert page.title[0].value == expected_title
            if fn_name == "adk_page":
                metrics = {m.label: m.value for m in page.metric}
                assert int(metrics["Runner events"]) > 15
                assert int(metrics["Agent runs (ReAct)"]) >= 3
            if fn_name == "evaluation_page":
                assert len(page.dataframe) >= 2
    finally:
        get_settings.cache_clear()
        st.cache_resource.clear()
