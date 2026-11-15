# T14 / CUDA precision — kiểm toán và nghiệm thu 2026-11-12

## Phạm vi và an toàn mã nguồn

- Máy kiểm chứng: DESKTOP-7MURFAA, WSL Ubuntu-22.04, RTX 5060 Laptop GPU (8151 MiB, driver 582.05).
- Base: `82ebc0c`, branch gốc `feature/t09-t12-t13-integrated`.
- Nhánh độc lập đang phát triển: `feature/t14-precision-baseline`, thư mục `/home/quyet/t04_github_upload/t14_precision_worktree`.
- Không sửa worktree gốc; không push, merge, xóa log hay sửa file `docs/ALGORITHM_FLOWCHARTS.md` của nhánh gốc.

## Những thay đổi mã nguồn

1. ONNX CUDA provider đặt `use_tf32=0` rõ ràng theo mặc định; CLI `--cuda-tf32` cho phép chọn chế độ nhanh hơn nhưng khác precision.
2. T11 ghi `cuda_tf32` vào `config.json`, `profile.json`; T13 kiểm tra profile khớp chế độ pipeline và từ chối profile cũ thiếu metadata precision.
3. `runtime_packages()` ghi version của CUDA runtime/cuBLAS/cuDNN vào config thay vì chỉ ghi ONNX Runtime.
4. Test mới: `test_precision_contract.py`, `test_t14_reliability.py`; test backend GPU và profiling hiện kiểm tra cấu hình TF32.
5. README cập nhật trạng thái T09/T13, hướng dẫn venv và precision.

## Lịch sử kiểm thử

- Nhánh gốc, trước sửa: 132 tests; không bật GPU: 129 pass, 3 skip. Bật GPU: 4 failure records do hai mô hình CPU/GPU không đạt `rtol=1e-4, atol=1e-4`.
- Nhánh mới, Python hệ thống: 140 tests, 140 PASS, 0 skip (T06_TEST_GPU=1 T08_TEST_GPU=1).
- Nhánh mới, `.venv` cài từ `requirements.txt`: 140 tests, 138 PASS, 2 FAIL; chỉ ResNet50 CUDA/CPU bị lỗi strict parity ở hai lượt lặp. `pip check` PASS.
- Nghiệm thu T14 giả lập: hỗn hợp 130 jobs có 10 lỗi inference; 70 jobs có 10 lỗi điều phối; thử shutdown khi worker bị giữ chờ, retry thành công. Trong các kịch bản test đều có đúng một terminal event cho mỗi accepted job.
- T11 system-Python smoke: 4 cặp model/device, mỗi cặp 5 samples, 1 repeat: `passed` và đã xuất profile mới. Chưa phải calibration thống kê.
- T09→T13 real pipeline system-Python smoke: 4 policy, mỗi policy 20/20 completed, 0 failed, reconciled=true, cùng manifest SHA-256 `f8360100dc1b226fa5029906d6c9f7c796473489927b594b2ef88d9e29bde808`; T13 lưu 20 quyết định.

## Sai khác theo môi trường: nguyên nhân chưa được giải quyết hoàn toàn

Trên cùng model và input ResNet50:

| Môi trường / thiết lập | Sai khác tuyệt đối tối đa CPU/GPU | Strict allclose |
|---|---:|---|
| Python hệ thống, TF32=0, cuDNN 9.10.2.21 | 0.00001335 | PASS |
| Venv khóa, TF32=0, cuDNN 9.27.0.42, EXHAUSTIVE | 0.000963807 | FAIL, 317/1000 phần tử |
| Venv khóa, TF32=0, cuDNN 9.27.0.42, HEURISTIC | 0.000963807 | FAIL |
| Venv khóa, TF32=0, cuDNN 9.27.0.42, DEFAULT | 0.000017166 | PASS; nhiều cảnh báo convolution fallback |
| Venv khóa, TF32=1, cuDNN 9.27.0.42 | 0.011419296 | FAIL |

Thử đo thời gian ResNet50 trên venv, batch 1, 30 lần thực thi sau warm-up:
- EXHAUSTIVE: trung bình 9.997 ms, P95 13.315 ms.
- DEFAULT: trung bình 12.151 ms, P95 15.516 ms.

Các số này chỉ là phép thử chẩn đoán, không phải benchmark học thuật.
Không đổi sang DEFAULT ngầm vì tăng thời gian khoảng 21.5% trong phép thử và phát cảnh báo fallback. Không nới tolerance 1e-4 để ẩn lỗi. Chưa có bằng chứng kết luận chính xác kernel cuDNN nào gây sai khác.

## Lệnh kiểm tra tái lập

Tại /home/quyet/t04_github_upload/t14_precision_worktree:

```bash
.venv/bin/python -m pip check
make test
T06_TEST_GPU=1 T08_TEST_GPU=1 make test
git diff --check
git status --short --branch
```

Muốn chạy profile cùng cài đặt precision:

```bash
make profile DEVICE=both RUNS=100 REPEATS=3
make run POLICY=resource-aware JOBS=100 ARGS="--service-profile /duong/dan/profile.json"
```

Cờ `--cuda-tf32` phải xuất hiện ở **cả profiling và run** khi chọn TF32; profile cũ trước thay đổi này phải đo lại.

## Gate và việc tiếp theo

- **Đạt:** chức năng T14 giả lập, accounting, shutdown/timeout, full GPU tests với bộ thư viện hệ thống.
- **Chưa đạt hoàn toàn:** strict ResNet50 CPU/GPU parity trên venv đã khóa. T15/T25 chưa thể có kết luận hiệu năng đáng tin khi còn hai môi trường khác nhau.
- **Ưu tiên:** tách A/B hai stack CUDA/cuDNN trong các venv độc lập, xác nhận nguồn sai khác convolution, kiểm tra CUDA operator trace từng model và cố định một stack cho benchmark.
- **Vẫn cần:** kiểm tra T14 với stress tải lớn trên backend thật; đối chiếu chính sách CPU-only đang prepare cả GPU (làm sai lệch VRAM baseline); chạy T15 tối thiểu 3 repeats/strategy/workload cùng máy, dữ liệu đầu vào và precision.
- **Chưa làm:** T18–T25; chỉ triển khai sau khi gate correctness/reproducibility đạt.

## Tài liệu ngoài

- https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
- https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html
- https://docs.python.org/3.10/library/queue.html
- https://docs.python.org/3.10/library/venv.html

## Bổ sung: stress thực nghiệm với GPU trong venv đã khóa

Lượt `/tmp/codesign_t14_real_failure_stress_v2/runs/20261112T121934Z_83ca0ba2`:

- 100 jobs burst, có 10 ảnh không tồn tại, dùng CPU/GPU workers thật.
- Exit code 1 **đúng thiết kế** vì workload có 10 lỗi.
- Accepted=100, Completed=90, Failed=10, Terminal=100, Reconciled=true.
- `events.jsonl` có 400 events: 100 ACCEPTED, 100 DISPATCHED, 100 STARTED, 90 COMPLETED, 10 FAILED.
- Từng job_id có đúng một terminal event, không có duplicate/lost job.
- Run `config.json` ghi `cuda_tf32=false`, ORT 1.23.2, CUDA runtime 12.9.79, cuBLAS 12.9.2.10, cuDNN 9.27.0.42.
- Kiểm tra này là nghiệm thu **robustness chức năng**; không xử lý strict numeric parity ResNet50 còn tồn tại.

Mọi log và manifest stress đều nằm dưới `/tmp`, không ghi đè repo gốc hoặc benchmark lịch sử.

## G0 resolution update — 2026-11-12

### Environment decision

The original isolated venv used ORT 1.23.2 + CUDA Runtime 12.9.79 + cuBLAS 12.9.2.10 + cuDNN 9.27.0.42. On the same `inputs/test.jpg`, ResNet50 had max absolute CPU/GPU difference 0.000963807 and 317/1000 outputs outside `rtol=1e-4, atol=1e-4`; MobileNetV2 passed.

The previously installed system stack used ORT 1.23.2 + CUDA Runtime 12.8.90 + cuBLAS 12.8.4.1 + cuDNN 9.10.2.21. Both models passed strict parity. With this stack, ResNet50 passed EXHAUSTIVE and HEURISTIC; DEFAULT also passed but emitted many convolution fallback warnings. On cuDNN 9.27, EXHAUSTIVE and HEURISTIC both failed; DEFAULT passed but emitted the same fallback warnings. This supports selecting the 9.10 stack as the project baseline; it does not prove cuDNN alone caused every difference because CUDA Runtime/cuBLAS also changed.

### Implemented changes

- Updated `requirements.txt` to the validated CUDA 12.8/cuDNN 9.10 stack.
- Added `inference/precision.py` with explicit defaults: TF32 off and cuDNN convolution search EXHAUSTIVE.
- ONNX CUDA provider options now pass both settings explicitly.
- Run and profiling artifacts record Pillow, NumPy, ORT, CUDA Runtime, NVRTC, cuBLAS, cuDNN, cuFFT, cuRAND, nvJitLink, psutil, NVML and matplotlib versions.
- T11 profile records precision, cuDNN algorithm and runtime package versions. T13 refuses a legacy profile or a profile created with a different precision/runtime package set.
- Updated README and regression tests for the new environment/precision contract.
- The project's `.venv` NVIDIA package directories were replaced with the already installed and tested 12.8/9.10 package files; the former 12.9/9.27 package tree is preserved outside the repository at `/tmp/t14-g0-cu129-venv-backup`. No source branch was replaced.

### Verification after the change

- `pip install -r requirements.txt`: every pinned direct requirement already satisfied.
- `pip check`: No broken requirements found.
- All direct requirements match their exact pins in `requirements.txt`.
- `compileall` and `git diff --check`: PASS.
- Full regression with GPU flags: **142 tests, 142 PASS**.
- CPU/GPU numeric parity: **20/20 cases PASS** across 10 inputs (original, flips, rotation, brightness/contrast/saturation changes, seeded random RGB, gradient and checkerboard) × 2 models. All Top-1 classes match; maximum absolute difference across all cases: `1.9073486328125e-05`.
- CUDA traces on both models: MobileNetV2 had 303 CUDA EP node events including 156 Conv and 3 Gemm; ResNet50 had 366 CUDA EP node events including 159 Conv and 3 Gemm. CUDA compute is verified, not inferred from provider listing.
- T11 smoke: passed for 4 model/device combinations, 6 timed samples each. Mean/P95 ms: MobileNetV2 CPU 21.780/29.468; MobileNetV2 GPU 13.829/19.999; ResNet50 CPU 75.451/90.063; ResNet50 GPU 18.349/25.064. This timing includes image load/preprocessing/ONNX run/validation and is a short smoke calibration, not T15/T25 benchmark evidence. GPU telemetry was intentionally disabled, so no VRAM conclusion is made.
- T13 integration using that exact T11 profile: 8/8 accepted jobs completed, 0 failed, reconciled=true; CPU assigned/completed 3, GPU assigned/completed 5. The 83 jobs/s result is only an 8-job smoke and must not be cited as a benchmark.

### Remaining limitations / next gate

- The 20-image parity matrix uses deterministic transformations/synthetic patterns from one project source image; it is a numeric backend check, not a representative validation dataset or model-accuracy study.
- A completely clean from-scratch download/install into a new isolated venv has not been repeated after pin changes. The current `.venv` matches all requirements and passes `pip check`, but its NVIDIA package files were copied from the validated local package installation to avoid downloading multi-gigabyte CUDA wheels again.
- T15/T16 still require audit of prior raw benchmark artifacts; T25 has not started.
- G0 correctness gate is now passed on this machine. Do not treat the smoke profile as final benchmark calibration; rerun T11 with the intended benchmark sample counts before T15/T22.
