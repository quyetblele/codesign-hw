# Spec NNN: <Short Feature or Change Title>

- **Status:** Draft | In Review | Approved | Implemented | Superseded
- **Owner:** <Name / Track (A: Runtime, B: Inference/HW, C: Telemetry/Benchmarks)>
- **Reviewers:** <Required reviewers — include 2 reviewers if touching `core/`>
- **Branch:** `feature/<short-name>`
- **Target Date:** YYYY-MM-DD

---

## 1. Goal & Motivation
Briefly state the problem being solved, why it matters now, and what success looks like.

## 2. Scope & Non-Goals
- **In scope:**
  - ...
- **Out of scope:**
  - ...

## 3. Contract & Compatibility Impact
- **Changes to `src/edge_scheduler/core/`?** Yes / No (list exact types, fields, or protocol signatures).
- **Changes to CLI flags or Make targets?** Yes / No (list flags, types, defaults, validation rules).
- **Changes to saved artifact schemas (`config.json`, `events.jsonl`, `jobs.csv`, `resources.csv`, `summary.json`, `profile.json`)?** Yes / No (confirm backward compatibility with `reporting.py` and `schema_version`).
- **Default behavior preserved (`INV-6`)?** Yes / No (explain if any default changes).

## 4. Technical Design & Invariant Checklist
Summarize key data structures, threading/synchronization boundaries, failure behavior, and edge cases.

Confirm compliance with [`docs/SPEC.md`](../SPEC.md):
- [ ] **Layering:** Respects package dependency rules (`core/` independent; lower layers never import `main.py`).
- [ ] **Job ownership:** Only `Controller` mutates `Job` state; terminal reconciliation preserved.
- [ ] **`INV-1` No silent GPU→CPU fallback:** Failures raise/fail explicitly.
- [ ] **`INV-2` No fabricated metrics:** Unavailable telemetry stays `None` + error reason.
- [ ] **`INV-3` Precision & profile integrity:** No TF32/version/hardware mixing; parity `rtol=1e-4, atol=1e-4`.
- [ ] **`INV-4` Bounded logging:** No disk I/O on snapshot readers; backpressure/fsync preserved.
- [ ] **Python `==3.8.0` compatibility:** Uses `from __future__ import annotations`, passes Ruff (`py38`).

## 5. Hardware & Environment Assumptions
List target platform(s) (x86_64 GPU, CPU-only, Jetson Nano), required dependencies (`requirements*.txt`), and memory/VRAM expectations.

## 6. Verification & Acceptance Plan
- [ ] **Unit / CPU-safe tests:** `<test file(s) and key scenarios>`
- [ ] **Real GPU / hardware acceptance tests (if applicable):** `<exact command & pass criteria>`
- [ ] **Benchmark / audit plan (if performance-related):** `<manifest, repeats, compared configs, metrics>`
- [ ] **Hygiene gates:** `compileall`, `pip check`, `ruff check src`, `git diff --check`.

## 7. Documentation Updates Required
- [ ] `docs/SPEC.md` (if contracts, invariants, or supported environments change)
- [ ] `docs/ARCHITECTURE.md` (if modules or dataflow change)
- [ ] `README.md` / `docs/USER_GUIDE.md` (if CLI flags, setup, or usage change)
