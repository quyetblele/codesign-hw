# Final handover checklist — CPU/GPU Edge AI scheduler

**Snapshot:** 2026-11-14  
**Technical status:** T15–T33 evidence assembled; final course-report draft exists.  
**This is not yet a lecturer-approved submission or a GitHub release.**

## 1. Technical acceptance already evidenced

- Full repository regression: 239/239 tests PASS.
- T30/T31/T32: 270 benchmark trials independently audited; 20,736 Jobs reconciled; 33,627 resource samples; zero dropped resource samples and zero audit errors.
- T33 integrated demo: 48/48 Jobs completed; 0 failed/unfinished; 192 lifecycle events and 124 resource samples retained; no dropped events/samples.
- `compileall`, `pip check` and `git diff --check`: PASS.
- Adaptive batch wait remains opt-in. The 1 ms configured wait is not a hard real-time deadline.
- Results apply to the tested RTX 5060 Laptop GPU / WSL2 / ONNX Runtime configuration; no Jetson or cross-device portability claim is made.

## 2. Required before the actual course submission

- [ ] Obtain the lecturer's official report template/rubric and match section order, page limit, font, citation style and required appendices.
- [ ] Fill in course code/name, department, lecturer, team/member details, class/semester and submission date.
- [ ] Decide whether the submission requires source code, a demo recording, a live demonstration or all three.
- [ ] Check every numeric result in the final report against its linked acceptance report and audit artifacts.
- [ ] Keep Caltech-101 image files local-only unless redistribution rights are explicitly confirmed. Do not put the local sample into a public repository or submission archive.
- [ ] Include dataset citations/attribution and license notes for any image material actually redistributed.
- [ ] Produce the final formatted PDF/DOCX only after the official template and rubric are available.

## 3. Optional research/deployment extensions — not MVP blockers

These are the remaining technical items recorded in `PLAN.md`:

- Exact CUPTI CUDA-kernel timeline and finer CPU scheduler/per-Job queue-stage profiling.
- A recorded target-application arrival trace, followed by adaptive-wait validation on that trace before any production/default enablement.
- Formal confidence intervals for the original T23 batch-size comparisons; T31/T32 repeats improve evidence but do not establish statistical significance for every comparison.
- Batch-size 2/4/8 sweep at slower homogeneous per-model arrival rates.
- Two-GPU-worker tests at Low load and sustained thermal/power characterization.
- GPU-resident preprocessing with H2D/D2H transfer-cost accounting.
- Jetson/other Edge-device validation.
- Third scene-level image dataset with documented redistribution rights.

Do not start these extensions just to increase milestone count. Choose them only if the rubric or a defined research question requires them.

## 4. Repository and Git safety

- Raw benchmark logs occupy approximately 257 MB and contain thousands of per-Job artifacts. They remain on the local machine.
- `.gitignore` now ignores `/logs/**` by default to prevent accidental addition of raw benchmark outputs. Existing tracked log files remain tracked; selected evidence can be force-added deliberately if needed.
- The ONNX models `models/mobilenetv2-12.onnx` and `models/resnet50-v1-12.onnx` are tracked in the repository.
- At this snapshot: 31 tracked files modified, 67 non-log files untracked, zero staged files.
- No commit, push, merge or GitHub release has been performed.
- Do not use `git add .`. Review and stage only the intended source, tests, scripts, README/PLAN and final reports after the submission contents are agreed.

## 5. Main handover files

- `README.md` — setup, execution and milestone overview.
- `PLAN.md` — scope, acceptance evidence and remaining research tasks.
- `reports/FINAL_COURSE_REPORT_DRAFT.md` — full technical course-report draft.
- `reports/20261114_T32_ADAPTIVE_BATCHING_ACCEPTANCE.md` — T32 design, paired results and limitations.
- `reports/20261114_T33_FINAL_DEMO_ACCEPTANCE.md` — final integrated demo.
- `logs/t30_benchmark/20261113T155927Z_3768d654/`, `logs/t31_benchmark/20261113T164226Z_90d9f85a/`, `logs/t32_adaptive/20261113T182223Z_c9521162/`, `logs/t32_low_medium/20261113T190138Z_aa114a2f/` — local benchmark evidence.
- `logs/t33_final_demo/20261113T191208Z_18803c34/` — local final demo evidence.

## 6. Reproduction checks

From the project root:

```bash
.venv/bin/python -m pip check
.venv/bin/python -m compileall -q src scripts tests
T06_TEST_GPU=1 T08_TEST_GPU=1 PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
git diff --check
```

Use the exact benchmark/demo commands documented in `README.md` and the individual acceptance reports. Do not rerun the full benchmark suite unless a code change invalidates the retained evidence.
