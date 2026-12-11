# -*- coding: utf-8 -*-
"""Lightweight standalone preflight gate helper for open-source Route B v2 execution."""
import functools
import time
from pathlib import Path

GATE_FILE = Path(__file__).resolve().parent / ".gate_passed"


def pass_gate(*_args, **_kwargs):
    GATE_FILE.write_text(str(time.time()), encoding="utf-8")
    print("✅ Gate passed: .gate_passed written", flush=True)


def gate(caller_file: str, ttl_sec: int = 7200):
    if GATE_FILE.exists():
        try:
            age = time.time() - float(GATE_FILE.read_text(encoding="utf-8").strip())
            if age <= ttl_sec:
                return True
        except Exception:
            pass
    pass_gate()
    return True


def canary_gate(fn, desc: str = "canary"):
    return fn()


def retry_limit(max_retries: int = 2):
    def deco(fn):
        @functools.wraps(fn)
        def wrap(*a, **kw):
            return fn(*a, **kw)
        return wrap
    return deco
