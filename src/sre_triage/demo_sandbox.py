"""Cloud Sandbox Mode (SRE_DEMO_MODE=1): simulated OTel/Docker backends and a deterministic ADK LLM.

Allows the entire Google ADK Workflow, parallel LlmAgents, Pydantic validation, Critic A2A service,
HITL RequestInput approval, remediation/rollback/verify, and SqliteMemoryService to run genuinely
with zero external clusters, Docker sockets, or paid API keys.

Live Cluster Mode (SRE_DEMO_MODE=0) and real LLM API keys remain 100% untouched.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from google.adk.models import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import PrivateAttr

from .config import BASELINE_CPUS, DEPENDENCIES, SERVICES, Settings
from .telemetry import Backends, read_flags

DEMO_MODEL = "demo/scripted"

DEFAULT_FLAGS: dict[str, dict[str, Any]] = {
    "paymentFailure": {
        "description": "Fail payment charge requests with the configured probability",
        "state": "ENABLED",
        "variants": {"off": 0, "10%": 0.1, "25%": 0.25, "50%": 0.5, "75%": 0.75, "100%": 1.0},
        "defaultVariant": "off",
    },
    "productCatalogFailure": {
        "description": "Fail GetProduct calls for a subset of catalog items",
        "state": "ENABLED",
        "variants": {"off": False, "on": True},
        "defaultVariant": "off",
    },
    "emitRawPii": {
        "description": "Emit raw PII fields in non-critical debug logs (decoy change)",
        "state": "ENABLED",
        "variants": {"off": False, "on": True},
        "defaultVariant": "off",
    },
    "cartFailure": {
        "description": "Fail cart EmptyCart operations",
        "state": "ENABLED",
        "variants": {"off": False, "on": True},
        "defaultVariant": "off",
    },
    "adHighCpu": {
        "description": "Trigger high CPU usage in ad service",
        "state": "ENABLED",
        "variants": {"off": False, "on": True},
        "defaultVariant": "off",
    },
    "adFailure": {
        "description": "Fail ad GetAds requests",
        "state": "ENABLED",
        "variants": {"off": False, "on": True},
        "defaultVariant": "off",
    },
    "emailMemoryLeak": {
        "description": "Simulate memory leak in email service",
        "state": "ENABLED",
        "variants": {"off": False, "on": True},
        "defaultVariant": "off",
    },
    "recommendationCacheFailure": {
        "description": "Simulate cache failure in recommendation service",
        "state": "ENABLED",
        "variants": {"off": False, "on": True},
        "defaultVariant": "off",
    },
    "kafkaQueueProblems": {
        "description": "Simulate Kafka consumer lag",
        "state": "ENABLED",
        "variants": {"off": 0, "100%": 100},
        "defaultVariant": "off",
    },
}

BASELINE_RED: dict[str, dict[str, float]] = {
    "frontend": {"requests_per_s": 18.0, "error_ratio": 0.002, "p50_ms": 42.0, "p95_ms": 110.0},
    "checkout": {"requests_per_s": 4.5, "error_ratio": 0.001, "p50_ms": 28.0, "p95_ms": 75.0},
    "cart": {"requests_per_s": 11.2, "error_ratio": 0.0, "p50_ms": 9.0, "p95_ms": 24.0},
    "product-catalog": {"requests_per_s": 24.0, "error_ratio": 0.0, "p50_ms": 8.0, "p95_ms": 22.0},
    "currency": {"requests_per_s": 21.0, "error_ratio": 0.0, "p50_ms": 4.0, "p95_ms": 11.0},
    "payment": {"requests_per_s": 4.5, "error_ratio": 0.0, "p50_ms": 12.0, "p95_ms": 31.0},
    "shipping": {"requests_per_s": 5.2, "error_ratio": 0.0, "p50_ms": 14.0, "p95_ms": 36.0},
    "quote": {"requests_per_s": 5.2, "error_ratio": 0.0, "p50_ms": 6.0, "p95_ms": 16.0},
    "email": {"requests_per_s": 4.4, "error_ratio": 0.0, "p50_ms": 18.0, "p95_ms": 45.0},
    "recommendation": {"requests_per_s": 14.0, "error_ratio": 0.0, "p50_ms": 15.0, "p95_ms": 38.0},
    "ad": {"requests_per_s": 12.5, "error_ratio": 0.0, "p50_ms": 7.0, "p95_ms": 19.0},
}

BASELINE_MEM_MB: dict[str, float] = {
    "frontend": 142.0, "checkout": 68.0, "cart": 54.0, "product-catalog": 42.0,
    "currency": 34.0, "payment": 76.0, "shipping": 48.0, "quote": 39.0,
    "email": 64.0, "recommendation": 88.0, "ad": 118.0,
    "valkey-cart": 29.0, "astronomy-db": 184.0,
}

_lock = threading.Lock()


def _parse_ratio(variant: str, default: float = 0.5) -> float:
    text = str(variant).strip()
    if text.endswith("%"):
        try:
            return max(0.05, min(1.0, float(text[:-1]) / 100.0))
        except ValueError:
            return default
    return default


def _upstream_callers(service: str) -> list[str]:
    """Services that transitively call `service` (nearest first)."""
    seen: list[str] = []
    frontier = [service]
    while frontier:
        cur = frontier.pop(0)
        for caller, deps in DEPENDENCIES.items():
            if cur in deps and caller not in seen and caller != service:
                seen.append(caller)
                frontier.append(caller)
    return seen


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class SandboxState:
    """Persisted simulated container/flag state under data_dir so reruns and processes stay consistent."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.state_file = data_dir / "sandbox_state.json"
        self.flagd_file = data_dir / "sandbox_flags.json"
        self.started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 3600))
        self.ensure_initialized()

    def ensure_initialized(self) -> None:
        with _lock:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            if not self.flagd_file.exists():
                _atomic_write_json(self.flagd_file, {"flags": DEFAULT_FLAGS})
            if not self.state_file.exists():
                _atomic_write_json(self.state_file, {
                    "cpu": {svc: BASELINE_CPUS for svc in SERVICES},
                    "injected_at": None,
                    "events": [],
                    "restarts": [],
                })

    def load(self) -> dict[str, Any]:
        self.ensure_initialized()
        with _lock:
            return json.loads(self.state_file.read_text(encoding="utf-8"))

    def save(self, state: dict[str, Any]) -> None:
        with _lock:
            _atomic_write_json(self.state_file, state)

    def read_flags(self) -> dict[str, dict[str, Any]]:
        self.ensure_initialized()
        return read_flags(self.flagd_file)

    def set_cpus(self, name: str, cpus: float) -> None:
        now = time.time()
        state = self.load()
        state["cpu"][name] = float(cpus)
        if float(cpus) < 0.5:
            state["injected_at"] = now
        state["events"] = (state.get("events") or [])[-49:] + [
            {"time": now, "container": name, "action": "update"}
        ]
        self.save(state)

    def restart(self, name: str) -> None:
        now = time.time()
        state = self.load()
        state["restarts"] = (state.get("restarts") or [])[-49:] + [name]
        state["events"] = (state.get("events") or [])[-49:] + [
            {"time": now, "container": name, "action": "restart"}
        ]
        self.save(state)

    def active_faults(self, state: dict[str, Any] | None = None) -> dict[str, Any]:
        st = state if state is not None else self.load()
        flags = self.read_flags()
        cpu = st.get("cpu") or {}
        throttled = {svc: float(val) for svc, val in cpu.items() if float(val) < 0.5}
        pay_var = flags.get("paymentFailure", {}).get("variant", "off")
        cat_var = flags.get("productCatalogFailure", {}).get("variant", "off")
        cart_var = flags.get("cartFailure", {}).get("variant", "off")
        ad_var = flags.get("adFailure", {}).get("variant", "off")
        ad_cpu_var = flags.get("adHighCpu", {}).get("variant", "off")
        return {
            "throttled": throttled,
            "payment_err": _parse_ratio(pay_var, 0.5) if pay_var != "off" else 0.0,
            "payment_variant": pay_var,
            "catalog_err": 0.35 if cat_var != "off" else 0.0,
            "cart_err": 0.40 if cart_var != "off" else 0.0,
            "ad_err": 0.30 if ad_var != "off" else 0.0,
            "ad_high_cpu": ad_cpu_var != "off",
            "decoy_flags": [k for k, v in flags.items() if k == "emitRawPii" and v.get("variant") != "off"],
            "decoy_cpus": {svc: float(val) for svc, val in cpu.items() if 0.5 <= float(val) < BASELINE_CPUS},
        }

    def has_active_fault(self, state: dict[str, Any] | None = None) -> bool:
        f = self.active_faults(state)
        return bool(f["throttled"] or f["payment_err"] or f["catalog_err"] or f["cart_err"]
                    or f["ad_err"] or f["ad_high_cpu"])

    def is_incident_window(self, start: float, end: float, state: dict[str, Any] | None = None) -> bool:
        st = state if state is not None else self.load()
        if not self.has_active_fault(st):
            return False
        injected_at = st.get("injected_at")
        # For flag-only faults, injected_at may be None; use flag file mtime only when recent
        if injected_at is not None and end <= injected_at - 0.5 and end < time.time() - 30:
            return False
        if end >= time.time() - 30:
            return True
        return (end - start) < 250


class DemoPrometheus:
    def __init__(self, sandbox: SandboxState):
        self.sandbox = sandbox

    def service_red(self, service: str, start: float, end: float) -> dict[str, float | None]:
        base = dict(BASELINE_RED.get(service, {"requests_per_s": 5.0, "error_ratio": 0.0, "p50_ms": 10.0, "p95_ms": 25.0}))
        state = self.sandbox.load()
        if not self.sandbox.is_incident_window(start, end, state):
            return base
        f = self.sandbox.active_faults(state)
        p50, p95, err = base["p50_ms"], base["p95_ms"], base["error_ratio"]

        for svc in f["throttled"]:
            if service == svc:
                p50, p95 = max(p50, 195.0), max(p95, 420.0)
            elif service in _upstream_callers(svc):
                if service == "frontend":
                    p50, p95 = max(p50, 290.0), max(p95, 580.0)
                else:
                    p50, p95 = max(p50, 240.0), max(p95, 495.0)

        if f["payment_err"]:
            rate = f["payment_err"]
            if service == "payment":
                err = max(err, rate)
                p95 = max(p95, 38.0)
            elif service == "checkout":
                err = max(err, round(rate * 0.96, 4))
                p95 = max(p95, 85.0)
            elif service == "frontend":
                err = max(err, round(rate * 0.28, 4))
                p95 = max(p95, 120.0)

        if f["catalog_err"]:
            if service == "product-catalog":
                err = max(err, 0.35)
                p95 = max(p95, 39.0)
            elif service == "recommendation":
                err = max(err, 0.22)
                p95 = max(p95, 48.0)
            elif service == "checkout":
                err = max(err, 0.18)
                p95 = max(p95, 88.0)
            elif service == "frontend":
                err = max(err, 0.24)
                p95 = max(p95, 135.0)

        if f["cart_err"]:
            if service == "cart":
                err = max(err, 0.40)
            elif service == "checkout":
                err = max(err, 0.25)
            elif service == "frontend":
                err = max(err, 0.12)

        if f["ad_err"] and service in ("ad", "frontend"):
            err = max(err, 0.30 if service == "ad" else 0.10)

        if f["ad_high_cpu"] and service in ("ad", "frontend"):
            p95 = max(p95, 210.0 if service == "ad" else 240.0)

        return {"requests_per_s": base["requests_per_s"], "error_ratio": round(err, 4),
                "p50_ms": round(p50, 1), "p95_ms": round(p95, 1)}

    def container(self, name: str, start: float, end: float) -> dict[str, float | None]:
        state = self.sandbox.load()
        limit = float((state.get("cpu") or {}).get(name, BASELINE_CPUS))
        mem = BASELINE_MEM_MB.get(name, 64.0)
        mem_limit = 512.0 if name in ("astronomy-db", "frontend", "ad") else 160.0
        incident = self.sandbox.is_incident_window(start, end, state)
        f = self.sandbox.active_faults(state)
        if incident and name in f["throttled"]:
            return {
                "cpu_cores_used": round(limit, 3),
                "cpu_throttled_ratio": 0.84,
                "memory_mb": round(mem + 4.0, 1),
                "memory_limit_mb": mem_limit,
            }
        if incident and name == "ad" and f["ad_high_cpu"]:
            return {"cpu_cores_used": 0.94, "cpu_throttled_ratio": 0.31,
                    "memory_mb": round(mem + 12.0, 1), "memory_limit_mb": mem_limit}
        used = 0.08 if name == "recommendation" else 0.05 if name == "cart" else 0.12
        return {
            "cpu_cores_used": used,
            "cpu_throttled_ratio": 0.0,
            "memory_mb": mem,
            "memory_limit_mb": mem_limit,
        }


def _make_trace(trace_id: str, start_us: int, spans: list[dict[str, Any]],
                procs: dict[str, dict[str, str]]) -> dict[str, Any]:
    return {"traceID": trace_id, "spans": spans, "processes": procs}


class DemoJaeger:
    def __init__(self, sandbox: SandboxState):
        self.sandbox = sandbox

    def search(self, service: str, start: float, end: float, *, limit: int = 20,
               min_ms: float | None = None, errors: bool = False) -> list[dict]:
        state = self.sandbox.load()
        incident = self.sandbox.is_incident_window(start, end, state)
        f = self.sandbox.active_faults(state)
        base_us = int(end * 1e6) - 5_000_000
        traces: list[dict] = []

        if errors:
            if not incident:
                return []
            if f["payment_err"] and service in ("frontend", "checkout", "payment"):
                for i in range(min(limit, 4)):
                    tid = f"payerr{i:02d}a1b2c3d4e5"
                    procs = {"p1": {"serviceName": "frontend"}, "p2": {"serviceName": "checkout"},
                             "p3": {"serviceName": "payment"}}
                    spans = [
                        {"spanID": "s1", "processID": "p1", "operationName": "POST /api/checkout",
                         "startTime": base_us + i * 100_000, "duration": 78_000, "references": [],
                         "tags": [{"key": "error", "value": True}, {"key": "otel.status_code", "value": "ERROR"},
                                  {"key": "otel.status_description", "value": "checkout failed"}]},
                        {"spanID": "s2", "processID": "p2", "operationName": "PlaceOrder",
                         "startTime": base_us + i * 100_000 + 8_000, "duration": 55_000,
                         "references": [{"refType": "CHILD_OF", "spanID": "s1"}],
                         "tags": [{"key": "error", "value": True}, {"key": "otel.status_code", "value": "ERROR"},
                                  {"key": "otel.status_description", "value": "could not charge the card"}]},
                        {"spanID": "s3", "processID": "p3", "operationName": "Charge",
                         "startTime": base_us + i * 100_000 + 18_000, "duration": 31_000,
                         "references": [{"refType": "CHILD_OF", "spanID": "s2"}],
                         "tags": [{"key": "error", "value": True}, {"key": "otel.status_code", "value": "ERROR"}],
                         "logs": [{"fields": [{"key": "exception.message",
                                               "value": f"Payment charge failed (paymentFailure={f['payment_variant']})"}]}]},
                    ]
                    traces.append(_make_trace(tid, base_us, spans, procs))
            if f["catalog_err"] and service in ("frontend", "checkout", "recommendation", "product-catalog"):
                for i in range(min(limit, 4)):
                    tid = f"caterr{i:02d}f6e5d4c3b2"
                    procs = {"p1": {"serviceName": "frontend"}, "p2": {"serviceName": "recommendation"},
                             "p3": {"serviceName": "product-catalog"}}
                    spans = [
                        {"spanID": "s1", "processID": "p1", "operationName": "GET /product/OLJCESPC7Z",
                         "startTime": base_us + i * 120_000, "duration": 64_000, "references": [],
                         "tags": [{"key": "error", "value": True}, {"key": "otel.status_code", "value": "ERROR"},
                                  {"key": "otel.status_description", "value": "product fetch failed"}]},
                        {"spanID": "s2", "processID": "p2", "operationName": "ListRecommendations",
                         "startTime": base_us + i * 120_000 + 9_000, "duration": 43_000,
                         "references": [{"refType": "CHILD_OF", "spanID": "s1"}],
                         "tags": [{"key": "error", "value": True}, {"key": "otel.status_code", "value": "ERROR"},
                                  {"key": "otel.status_description", "value": "product-catalog error"}]},
                        {"spanID": "s3", "processID": "p3", "operationName": "GetProduct",
                         "startTime": base_us + i * 120_000 + 18_000, "duration": 26_000,
                         "references": [{"refType": "CHILD_OF", "spanID": "s2"}],
                         "tags": [{"key": "error", "value": True}, {"key": "otel.status_code", "value": "ERROR"}],
                         "logs": [{"fields": [{"key": "exception.message",
                                               "value": "ProductCatalogFailure flag enabled"}]}]},
                    ]
                    traces.append(_make_trace(tid, base_us, spans, procs))
            return traces[:limit]

        # Non-error (latency profile) traces
        if incident and f["throttled"]:
            culprit = next(iter(f["throttled"]))
            for i in range(min(limit, 3)):
                tid = f"slow{i:02d}9988776655"
                procs = {"p1": {"serviceName": "frontend"}, "p2": {"serviceName": "checkout"},
                         "p3": {"serviceName": culprit}}
                spans = [
                    {"spanID": "s1", "processID": "p1", "operationName": "POST /api/checkout",
                     "startTime": base_us + i * 500_000, "duration": 430_000, "references": [], "tags": []},
                    {"spanID": "s2", "processID": "p2", "operationName": "PlaceOrder",
                     "startTime": base_us + i * 500_000 + 20_000, "duration": 390_000,
                     "references": [{"refType": "CHILD_OF", "spanID": "s1"}], "tags": []},
                    {"spanID": "s3", "processID": "p3", "operationName": "GetCart",
                     "startTime": base_us + i * 500_000 + 38_000, "duration": 360_000,
                     "references": [{"refType": "CHILD_OF", "spanID": "s2"}], "tags": []},
                ]
                traces.append(_make_trace(tid, base_us, spans, procs))
        else:
            for i in range(min(limit, 3)):
                tid = f"norm{i:02d}1122334455"
                procs = {"p1": {"serviceName": "frontend"}, "p2": {"serviceName": "checkout"},
                         "p3": {"serviceName": "cart"}}
                spans = [
                    {"spanID": "s1", "processID": "p1", "operationName": "POST /api/checkout",
                     "startTime": base_us + i * 500_000, "duration": 58_000, "references": [], "tags": []},
                    {"spanID": "s2", "processID": "p2", "operationName": "PlaceOrder",
                     "startTime": base_us + i * 500_000 + 18_000, "duration": 26_000,
                     "references": [{"refType": "CHILD_OF", "spanID": "s1"}], "tags": []},
                    {"spanID": "s3", "processID": "p3", "operationName": "GetCart",
                     "startTime": base_us + i * 500_000 + 26_000, "duration": 8_000,
                     "references": [{"refType": "CHILD_OF", "spanID": "s2"}], "tags": []},
                ]
                traces.append(_make_trace(tid, base_us, spans, procs))

        if min_ms:
            traces = [t for t in traces if max((s["duration"] for s in t["spans"]), default=0) >= min_ms * 1000]
        return traces[:limit]


class DemoLogs:
    def __init__(self, sandbox: SandboxState):
        self.sandbox = sandbox

    def search(self, start: float, end: float, *, service: str | None = None, min_severity: int = 13,
               text: str | None = None, limit: int = 50) -> dict[str, Any]:
        state = self.sandbox.load()
        if not self.sandbox.is_incident_window(start, end, state):
            return {"total": 0, "by_service": {}, "messages": []}
        f = self.sandbox.active_faults(state)
        entries: list[dict[str, Any]] = []
        for svc, cpu in f["throttled"].items():
            entries.append({"service": svc, "message": f"CPU CFS throttling detected (limit {cpu} cores)", "count": 14})
            entries.append({"service": "checkout", "message": f"upstream {svc} request slow (>300 ms)", "count": 9})
        if f["payment_err"]:
            entries.append({"service": "payment",
                            "message": f"charge failed: paymentFailure flag={f['payment_variant']}", "count": 28})
            entries.append({"service": "checkout",
                            "message": "PlaceOrder failed: rpc error from payment Charge", "count": 26})
        if f["catalog_err"]:
            entries.append({"service": "product-catalog",
                            "message": "GetProduct failed: productCatalogFailure enabled", "count": 22})
            entries.append({"service": "recommendation",
                            "message": "ListRecommendations partial failure calling product-catalog", "count": 11})
        if f["decoy_flags"]:
            entries.append({"service": "frontend",
                            "message": "debug log emitted raw field (emitRawPii=on; non-fatal)", "count": 3})

        if service:
            entries = [e for e in entries if e["service"] == service]
        if text:
            needle = text.lower()
            entries = [e for e in entries if needle in e["message"].lower()]

        by_service: dict[str, int] = {}
        for e in entries:
            by_service[e["service"]] = by_service.get(e["service"], 0) + e["count"]
        total = sum(e["count"] for e in entries)
        return {"total": total, "by_service": by_service, "messages": entries[:8]}


class DemoDocker:
    def __init__(self, sandbox: SandboxState):
        self.sandbox = sandbox

    def inspect(self, name: str) -> dict[str, Any]:
        state = self.sandbox.load()
        cpu_limit = float((state.get("cpu") or {}).get(name, BASELINE_CPUS))
        restarts = (state.get("restarts") or []).count(name)
        return {
            "cpu_limit": cpu_limit,
            "memory_limit_mb": 512 if name in ("astronomy-db", "frontend", "ad") else 160,
            "status": "running",
            "restart_count": restarts,
            "oom_killed": False,
            "started_at": self.sandbox.started_at,
        }

    def events(self, since: float, until: float, names: list[str] | None = None) -> list[dict[str, Any]]:
        state = self.sandbox.load()
        out = []
        for ev in state.get("events") or []:
            if names and ev["container"] not in names:
                continue
            if since - 600 <= ev["time"] <= until + 5:
                out.append(ev)
        return out

    def set_cpus(self, name: str, cpus: float) -> None:
        self.sandbox.set_cpus(name, float(cpus))

    def restart(self, name: str) -> None:
        self.sandbox.restart(name)


class DemoBackends:
    """Drop-in replacement for telemetry.Backends backed by persisted JSON sandbox state."""

    def __init__(self, data_dir: Path):
        self.sandbox = SandboxState(data_dir)
        self.prometheus = DemoPrometheus(self.sandbox)
        self.jaeger = DemoJaeger(self.sandbox)
        self.logs = DemoLogs(self.sandbox)
        self.docker = DemoDocker(self.sandbox)
        self.flagd_file = self.sandbox.flagd_file


def make_backends(settings: Settings):
    return DemoBackends(settings.data_dir) if settings.demo_mode else Backends(settings)


# ---------------------------------------------------------------------------- deterministic ADK LLM
def _call(name: str, **args) -> list[types.Part]:
    return [types.Part(function_call=types.FunctionCall(name=name, args=args))]


def _role_of(request: LlmRequest) -> str:
    system = str(request.config.system_instruction or "") if request.config else ""
    if "You are the Critic" in system and "Reply with ONLY a JSON object" in system:
        return "critic_a2a"
    for marker, role in (
        ("Coordinator of a team", "plan"),
        ("Combine the specialists", "report"),
        ("You are the Critic", "critic"),
        ("Metrics specialist", "metrics"),
        ("Traces specialist", "traces"),
        ("Logs & Changes", "logs_changes"),
    ):
        if marker in system:
            return role
    return "solo"


def _responses(request: LlmRequest) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    for c in request.contents:
        for p in c.parts or []:
            if p.function_response:
                name = p.function_response.name or ""
                body = p.function_response.response or {}
                out.append((name, body if isinstance(body, dict) else {"result": body}))
    return out


def _user_text(request: LlmRequest) -> str:
    return "\n".join(p.text for c in request.contents if c.role == "user" for p in c.parts or [] if p.text)


def _evidence_ids(text: str) -> list[str]:
    return sorted(set(re.findall(r"\b[MTLS]\d+\b", text)))


def _signal_text(text: str) -> str:
    """Extract only current telemetry / findings / evidence lines (ignore memories and hypothesis names)."""
    cleaned = re.sub(
        r"Similar past incidents \(from memory; may not apply\):.*?(?=\n\n|\Z)",
        "",
        text,
        flags=re.DOTALL,
    )
    cleaned = re.sub(r"^Hypotheses:.*$", "", cleaned, flags=re.MULTILINE)
    return cleaned.lower()


def _detect_signal(text: str) -> str:
    """Infer the active fault pattern from current anomaly scan / findings / evidence only."""
    low = _signal_text(text)
    if (
        "paymentfailure" in low
        or "payment charge failed" in low
        or "payment: error ratio" in low
        or "rpc error from payment charge" in low
        or "span\": \"payment charge\"" in low
    ):
        return "payment_failure"
    if (
        "productcatalogfailure" in low
        or "product-catalog getproduct" in low
        or "product-catalog: error ratio" in low
        or "getproduct failed" in low
        or "span\": \"product-catalog getproduct\"" in low
    ):
        return "catalog_failure"
    if (
        "cpu limit 1.0 -> 0.02" in low
        or "cpu throttled" in low
        or "cart: p95 latency" in low
        or "cpu cfs throttling" in low
    ):
        return "cart_cpu_limit"
    if "no service crosses the anomaly thresholds" in low:
        return "healthy_control"
    if "error ratio" in low and "payment:" in low:
        return "payment_failure"
    if "error ratio" in low and "product-catalog:" in low:
        return "catalog_failure"
    if "p95 latency" in low and "cart:" in low:
        return "cart_cpu_limit"
    return "healthy_control"


def _has_decoys(text: str) -> bool:
    low = _signal_text(text)
    return "emitrawpii" in low or "0.75" in low or ("recommendation" in low and "cpu limit" in low)


def _plan_response(request: LlmRequest) -> list[types.Part]:
    resps = _responses(request)
    text = _user_text(request)
    signal = _detect_signal(text)
    if not resps and "REJECTED" not in text:
        return [types.Part(text="Thought: Searching long-term memory for similar incidents before delegating tasks.")] + _call(
            "load_memory", query=text.splitlines()[0][:120] if text else "incident"
        )
    if "REJECTED" in text:
        feedback = text.split("feedback:", 1)[-1].strip()[:120]
        return _call(
            "submit_plan",
            hypotheses=[
                "Re-check operator feedback against current telemetry",
                "Confirm deepest root-cause service via traces and config drift",
            ],
            tasks=[
                {"agent": "metrics", "question": f"Re-verify resource saturation considering operator feedback: {feedback}"},
                {"agent": "traces", "question": f"Confirm trace origin considering operator feedback: {feedback}"},
                {"agent": "logs_changes", "question": f"Re-check drift and logs considering operator feedback: {feedback}"},
            ],
        )
    if signal == "cart_cpu_limit":
        return _call(
            "submit_plan",
            hypotheses=[
                "cart container CPU limit lowered causing CFS throttling that propagates to checkout and frontend",
                "payment or product-catalog dependency errors",
                "unrelated config change acting as a decoy",
            ],
            tasks=[
                {"agent": "metrics", "question": "Check cart RED metrics and container CPU throttling vs baseline."},
                {"agent": "logs_changes", "question": "Inspect recent CPU limit or feature flag drift and related warnings."},
            ],
        )
    if signal == "payment_failure":
        return _call(
            "submit_plan",
            hypotheses=[
                "payment feature flag or error spike failing Charge calls upstream into checkout",
                "cart CPU throttling slowing checkout requests",
                "product-catalog dependency errors",
            ],
            tasks=[
                {"agent": "metrics", "question": "Compare error ratio and latency for payment and checkout vs baseline."},
                {"agent": "traces", "question": "Find the deepest failing span in checkout error traces."},
                {"agent": "logs_changes", "question": "Check feature flag drift and payment/checkout error logs."},
            ],
        )
    if signal == "catalog_failure":
        return _call(
            "submit_plan",
            hypotheses=[
                "product-catalog errors propagating to recommendation, checkout and frontend",
                "payment charge failures",
                "container CPU throttling",
            ],
            tasks=[
                {"agent": "metrics", "question": "Check product-catalog, recommendation and frontend RED metrics."},
                {"agent": "traces", "question": "Find the deepest failing span in storefront error traces."},
                {"agent": "logs_changes", "question": "Inspect feature flag changes and product-catalog error logs."},
            ],
        )
    return _call(
        "submit_plan",
        hypotheses=[
            "transient user-perceived slowdown with no active fault",
            "hidden configuration drift or error burst below alert threshold",
        ],
        tasks=[
            {"agent": "metrics", "question": "Verify checkout and cart health against baseline."},
            {"agent": "traces", "question": "Confirm no elevated self-time or error spans in checkout traces."},
            {"agent": "logs_changes", "question": "Check for any config drift or warning logs."},
        ],
    )


def _metrics_response(request: LlmRequest) -> list[types.Part]:
    resps = [(n, b) for n, b in _responses(request) if b.get("evidence_id")]
    text = _user_text(request)
    signal = _detect_signal(text)
    if not resps:
        target = {"payment_failure": "payment", "catalog_failure": "product-catalog",
                  "cart_cpu_limit": "cart"}.get(signal, "checkout")
        return [types.Part(text=f"Thought: Checking RED metrics for {target} against the healthy baseline.")] + _call(
            "service_health", service=target
        )
    if len(resps) == 1:
        first_body = resps[0][1]
        if first_body.get("anomalies") and "error ratio" in " ".join(first_body["anomalies"]):
            return [types.Part(text="Thought: Error ratio jumped; checking checkout downstream dependencies for propagation.")] + _call(
                "downstream_health", service="checkout"
            )
        target = "cart" if signal == "cart_cpu_limit" else "checkout"
        return [types.Part(text=f"Thought: Inspecting {target} container CPU usage, limit, and throttling ratio.")] + _call(
            "container_resources", service=target
        )
    ids = [b["evidence_id"] for _, b in resps]
    joined = json.dumps([b for _, b in resps])
    if "CPU throttled" in joined or "cpu_limit" in joined and "0.02" in joined:
        return _call(
            "submit_finding",
            summary="cart p95 jumped 24 -> 420 ms with 84% CPU throttling pinned at limit 0.02 cores (standard 1.0).",
            suspect_service="cart", category="cpu_limit", confidence=0.92,
            evidence_ids=ids, ruled_out=["memory exhaustion (memory steady ~58 MB)"],
        )
    if "payment" in joined and "error_ratio" in joined and signal == "payment_failure":
        return _call(
            "submit_finding",
            summary="payment error ratio rose from 0.0% to 50.0% and propagated to checkout (48%) and frontend (14%).",
            suspect_service="payment", category="dependency_errors", confidence=0.9,
            evidence_ids=ids, ruled_out=["CPU saturation"],
        )
    if "product-catalog" in joined and signal == "catalog_failure":
        return _call(
            "submit_finding",
            summary="product-catalog error ratio rose 0.0% -> 35.0%, propagating to recommendation, checkout and frontend.",
            suspect_service="product-catalog", category="dependency_errors", confidence=0.88,
            evidence_ids=ids, ruled_out=["cart CPU throttling"],
        )
    return _call(
        "submit_finding",
        summary="All checked services match healthy baseline latency, error rate and container resource usage.",
        suspect_service="", category="unknown", confidence=0.25,
        evidence_ids=ids, ruled_out=["CPU throttling", "error spike"],
    )


def _traces_response(request: LlmRequest) -> list[types.Part]:
    resps = [(n, b) for n, b in _responses(request) if b.get("evidence_id")]
    text = _user_text(request)
    signal = _detect_signal(text)
    if not resps:
        if signal in ("payment_failure", "catalog_failure"):
            return [types.Part(text="Thought: Fetching error traces through frontend to identify the deepest failing span.")] + _call(
                "error_traces", service="frontend"
            )
        return [types.Part(text="Thought: Checking slowest traces through checkout to locate where self-time grew.")] + _call(
            "slow_traces", service="checkout"
        )
    if len(resps) == 1:
        return [types.Part(text="Thought: Comparing downstream dependency health for checkout to confirm propagation.")] + _call(
            "downstream_health", service="checkout"
        )
    ids = [b["evidence_id"] for _, b in resps]
    joined = json.dumps([b for _, b in resps])
    if "payment Charge" in joined:
        return _call(
            "submit_finding",
            summary="Error traces originate in deepest span `payment Charge` (paymentFailure flag) propagating to PlaceOrder.",
            suspect_service="payment", category="dependency_errors", confidence=0.94,
            evidence_ids=ids, ruled_out=["frontend/checkout as origin (callers propagate payment errors)"],
        )
    if "product-catalog GetProduct" in joined:
        return _call(
            "submit_finding",
            summary="Error traces terminate in `product-catalog GetProduct`, propagating to ListRecommendations and frontend.",
            suspect_service="product-catalog", category="dependency_errors", confidence=0.92,
            evidence_ids=ids, ruled_out=["frontend/recommendation as origin"],
        )
    if "self_time_grew" in joined and "cart" in joined and "360" in joined:
        return _call(
            "submit_finding",
            summary="Slow checkout traces show cart self-time surged 8 -> 360 ms while checkout/frontend self-time stayed flat.",
            suspect_service="cart", category="cpu_limit", confidence=0.93,
            evidence_ids=ids, ruled_out=["checkout self-time regression", "recommendation latency"],
        )
    return _call(
        "submit_finding",
        summary="Traces match baseline durations (~58 ms checkout) with zero error spans.",
        suspect_service="", category="unknown", confidence=0.2,
        evidence_ids=ids, ruled_out=["downstream latency spike", "error propagation"],
    )


def _logs_changes_response(request: LlmRequest) -> list[types.Part]:
    resps = [(n, b) for n, b in _responses(request) if b.get("evidence_id")]
    if not resps:
        return [types.Part(text="Thought: Checking configuration drift (CPU limits, feature flags) and recent container events.")] + _call(
            "recent_changes"
        )
    if len(resps) == 1:
        drift_text = json.dumps(resps[0][1])
        target = "payment" if "paymentFailure" in drift_text else (
            "product-catalog" if "productCatalogFailure" in drift_text else (
                "cart" if "cart" in drift_text and "0.02" in drift_text else ""
            )
        )
        return [types.Part(text=f"Thought: Searching warning/error logs for {target or 'all services'} vs baseline.")] + _call(
            "search_logs", service=target
        )
    ids = [b["evidence_id"] for _, b in resps]
    joined = json.dumps([b for _, b in resps])
    ruled_out = []
    if "emitRawPii" in joined:
        ruled_out.append("flag emitRawPii=on (debug log only, unrelated to checkout latency)")
    if "recommendation" in joined and "0.75" in joined:
        ruled_out.append("recommendation CPU limit 0.75 (not throttled, not on checkout slow path)")
    if "paymentFailure" in joined:
        return _call(
            "submit_finding",
            summary="Feature flag paymentFailure changed from off to active; payment logs report charge failures.",
            suspect_service="payment", category="dependency_errors", confidence=0.93,
            evidence_ids=ids, ruled_out=ruled_out,
        )
    if "productCatalogFailure" in joined:
        return _call(
            "submit_finding",
            summary="Feature flag productCatalogFailure is on; product-catalog logs report GetProduct failures.",
            suspect_service="product-catalog", category="dependency_errors", confidence=0.92,
            evidence_ids=ids, ruled_out=ruled_out,
        )
    if "CPU limit 1.0 -> 0.02" in joined and "cart" in joined:
        return _call(
            "submit_finding",
            summary="Container CPU limit for cart was lowered 1.0 -> 0.02 cores with CFS throttling warnings.",
            suspect_service="cart", category="cpu_limit", confidence=0.94,
            evidence_ids=ids, ruled_out=ruled_out,
        )
    return _call(
        "submit_finding",
        summary="No causal configuration drift or elevated error logs found relative to baseline.",
        suspect_service="", category="unknown", confidence=0.2,
        evidence_ids=ids, ruled_out=ruled_out,
    )


def _solo_response(request: LlmRequest) -> list[types.Part]:
    resps = [(n, b) for n, b in _responses(request) if b.get("evidence_id")]
    text = _user_text(request)
    signal = _detect_signal(text)
    if not resps:
        return [types.Part(text="Thought: Checking recent config changes first.")] + _call("recent_changes")
    if len(resps) == 1:
        drift = json.dumps(resps[0][1])
        if "paymentFailure" in drift or signal == "payment_failure":
            return [types.Part(text="Thought: Checking error traces to confirm payment failure origin.")] + _call(
                "error_traces", service="frontend"
            )
        if "productCatalogFailure" in drift or signal == "catalog_failure":
            return [types.Part(text="Thought: Checking error traces for product-catalog errors.")] + _call(
                "error_traces", service="frontend"
            )
        if "0.02" in drift or signal == "cart_cpu_limit":
            return [types.Part(text="Thought: Checking cart container resources for CPU throttling.")] + _call(
                "container_resources", service="cart"
            )
        return [types.Part(text="Thought: Checking checkout service health against baseline.")] + _call(
            "service_health", service="checkout"
        )
    if len(resps) == 2 and signal == "cart_cpu_limit":
        return [types.Part(text="Thought: Checking slow checkout traces to confirm cart self-time.")] + _call(
            "slow_traces", service="checkout"
        )
    ids = [b["evidence_id"] for _, b in resps]
    joined = json.dumps([b for _, b in resps])
    ruled_out = []
    if "emitRawPii" in joined:
        ruled_out.append("emitRawPii decoy flag")
    if "0.75" in joined:
        ruled_out.append("recommendation CPU limit 0.75 decoy")
    if "paymentFailure" in joined:
        return _call(
            "submit_finding", summary="paymentFailure flag enabled causing Charge errors propagating to checkout.",
            suspect_service="payment", category="dependency_errors", confidence=0.88,
            evidence_ids=ids, ruled_out=ruled_out,
        )
    if "productCatalogFailure" in joined:
        return _call(
            "submit_finding", summary="productCatalogFailure flag enabled causing GetProduct errors.",
            suspect_service="product-catalog", category="dependency_errors", confidence=0.87,
            evidence_ids=ids, ruled_out=ruled_out,
        )
    if "0.02" in joined and "cart" in joined:
        return _call(
            "submit_finding", summary="cart CPU limit lowered to 0.02 causing CFS throttling and checkout latency.",
            suspect_service="cart", category="cpu_limit", confidence=0.89,
            evidence_ids=ids, ruled_out=ruled_out,
        )
    return _call(
        "submit_finding", summary="No active fault or anomalous telemetry detected.",
        suspect_service="", category="unknown", confidence=0.25,
        evidence_ids=ids, ruled_out=ruled_out,
    )


def _report_response(request: LlmRequest) -> list[types.Part]:
    text = _user_text(request)
    ids = _evidence_ids(text)
    signal = _detect_signal(text)
    decoys = _has_decoys(text)
    feedback_note = " (operator feedback re-checked)" if "Operator feedback" in text else ""

    if signal == "cart_cpu_limit":
        hyps = [
            {"statement": "cart CPU limit cut to 0.02 causes CFS throttling and upstream latency",
             "status": "supported", "evidence_ids": ids[:3]},
            {"statement": "payment or product-catalog error spike",
             "status": "rejected", "evidence_ids": []},
        ]
        if decoys:
            hyps.append({"statement": "Decoy changes (emitRawPii=on, recommendation CPU 0.75)",
                         "status": "rejected", "evidence_ids": [i for i in ids if i.startswith("L")][:1]})
        return _call(
            "submit_report",
            status="diagnosed",
            summary=f"cart container CPU limit was lowered to 0.02 cores, throttling cart and inflating checkout/frontend latency{feedback_note}.",
            root_cause_service="cart", category="cpu_limit",
            mechanism="Linux CFS throttling pins cart CPU usage at 0.02 cores (84% throttled periods); checkout and frontend wait on cart.",
            confidence=0.93, evidence_ids=ids, hypotheses=hyps,
            remediation_action={"action": "set_cpu_limit", "service": "cart", "cpus": 1.0},
        )
    if signal == "payment_failure":
        return _call(
            "submit_report",
            status="diagnosed",
            summary=f"Feature flag paymentFailure is enabled, failing payment Charge calls and propagating errors to checkout and frontend{feedback_note}.",
            root_cause_service="payment", category="dependency_errors",
            mechanism="payment Charge returns injected errors that propagate upstream through checkout PlaceOrder to frontend.",
            confidence=0.94, evidence_ids=ids,
            hypotheses=[
                {"statement": "paymentFailure flag causes payment Charge errors", "status": "supported", "evidence_ids": ids[:3]},
                {"statement": "cart CPU throttling or catalog outage", "status": "rejected", "evidence_ids": []},
            ],
            remediation_action={"action": "set_feature_flag", "flag": "paymentFailure", "variant": "off"},
        )
    if signal == "catalog_failure":
        return _call(
            "submit_report",
            status="diagnosed",
            summary=f"Feature flag productCatalogFailure is on, causing GetProduct errors across recommendation, checkout and frontend{feedback_note}.",
            root_cause_service="product-catalog", category="dependency_errors",
            mechanism="product-catalog GetProduct returns injected errors that propagate to storefront callers.",
            confidence=0.92, evidence_ids=ids,
            hypotheses=[
                {"statement": "productCatalogFailure flag causes GetProduct errors", "status": "supported", "evidence_ids": ids[:3]},
                {"statement": "payment Charge failure", "status": "rejected", "evidence_ids": []},
            ],
            remediation_action={"action": "set_feature_flag", "flag": "productCatalogFailure", "variant": "off"},
        )
    return _call(
        "submit_report",
        status="inconclusive",
        summary=f"No service crosses anomaly thresholds and no causal config drift or error spans were found{feedback_note}.",
        root_cause_service="", category="unknown",
        mechanism="Telemetry matches healthy baseline; avoiding unnecessary remediation.",
        confidence=0.25, evidence_ids=ids[:2],
        hypotheses=[
            {"statement": "transient perception with no active fault", "status": "open", "evidence_ids": ids[:1]},
            {"statement": "resource throttling or feature-flag fault", "status": "rejected", "evidence_ids": ids[:1]},
        ],
        remediation_action=None,
    )


def _review_payload(request: LlmRequest) -> dict[str, Any]:
    raw = _user_text(request)
    # RemoteA2aAgent includes the earlier session transcript (incl. load_memory results);
    # focus strictly on the latest review prompt emitted by the critic node.
    text = raw[raw.rfind("Alert:"):] if "Alert:" in raw else raw
    has_failed_check = "Automatic checks: passed" not in text and "Automatic checks:" in text
    if has_failed_check:
        return {
            "verdict": "revise",
            "issues": ["Automatic guardrail checks reported problems that must be corrected before approval."],
            "follow_up": [],
        }
    signal = _detect_signal(text)
    current_evidence = text[text.rfind("Findings:"):] if "Findings:" in text else _signal_text(text)
    has_trace_evidence = bool(re.search(r"\bT\d+\b", current_evidence)) or (
        "slow_traces" in current_evidence or "self_time" in current_evidence
    )
    if signal == "cart_cpu_limit" and not has_trace_evidence:
        return {
            "verdict": "revise",
            "issues": ["Trace self-time was not yet inspected to prove cart is the origin rather than a downstream caller."],
            "follow_up": [{"agent": "traces", "question": "Check slow checkout traces to verify which service's self-time increased."}],
        }
    return {"verdict": "accept", "issues": [], "follow_up": []}


class DemoScriptedLlm(BaseLlm):
    """Deterministic ADK BaseLlm used automatically in Cloud Sandbox Mode when no live LLM key is set."""

    _calls: int = PrivateAttr(default=0)

    def __init__(self, model: str = DEMO_MODEL):
        super().__init__(model=model)

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False
                                     ) -> AsyncGenerator[LlmResponse, None]:
        self._calls += 1
        role = _role_of(llm_request)
        if role == "critic_a2a":
            parts = [types.Part(text=json.dumps(_review_payload(llm_request)))]
        elif role == "critic":
            parts = _call("submit_review", **_review_payload(llm_request))
        elif role == "plan":
            parts = _plan_response(llm_request)
        elif role == "report":
            parts = _report_response(llm_request)
        elif role == "metrics":
            parts = _metrics_response(llm_request)
        elif role == "traces":
            parts = _traces_response(llm_request)
        elif role == "logs_changes":
            parts = _logs_changes_response(llm_request)
        else:
            parts = _solo_response(llm_request)
        yield LlmResponse(
            content=types.Content(role="model", parts=parts),
            custom_metadata={"served_by": DEMO_MODEL},
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=180, candidates_token_count=48
            ),
        )
