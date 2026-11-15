# Thiết kế và xây dựng hệ thống điều phối tác vụ suy luận AI giữa CPU và GPU cho Edge AI

**CPU–GPU AI Inference Scheduling for Edge AI**

## Problem Statement

Hệ thống dự kiến tiếp nhận nhiều AI inference jobs, mỗi job có thể thực thi trên CPU hoặc GPU. Đưa toàn bộ job lên GPU có thể gây nghẽn GPU queue trong khi CPU còn rảnh. Tuy nhiên, phân phối job không hợp lý cũng có thể tăng latency vì thời gian inference và chi phí truyền dữ liệu khác nhau giữa các thiết bị.

Đề tài nghiên cứu cách điều phối job giữa CPU và GPU để sử dụng tài nguyên hiệu quả hơn. Trọng tâm là scheduling và resource management, vận dụng process/thread, IPC, producer–consumer, synchronization và quản lý trạng thái job trong môn Hệ điều hành.

## Objectives

- Xây dựng pipeline: tạo job → tiếp nhận → điều phối → inference → thu kết quả và metrics.
- Chạy ít nhất hai pretrained ONNX models có chi phí xử lý khác nhau trên cả CPU và GPU.
- So sánh CPU-only, GPU-only, Round Robin và Resource-aware.
- Thử nghiệm low, medium, high và burst workload với cùng lịch job.
- Đánh giá latency, throughput, thời gian chờ, tài nguyên và scheduler overhead.
- Phân tích khi nào sử dụng đồng thời CPU/GPU có lợi hoặc không có lợi.

## System Architecture

Kiến trúc dưới đây là thiết kế toàn hệ thống. Project đã tích hợp contract T04,
CPU/GPU ONNX backend, queue/controller, bốn scheduler, Resource Monitor,
Metrics Collector, workload replay và profiling. Entry point `edge_scheduler.main`
chạy pipeline thật. Các mở rộng T21–T33 bổ sung GPU worker pool, bounded batching,
parallel preprocessing, batch-aware Resource-aware scheduling và adaptive batch
collection wait. Kết quả benchmark chỉ được kết luận từ các lượt replay/audit,
không suy từ smoke test.

```mermaid
flowchart TD
    G["Job Generator"] --> I["Incoming Queue"]
    I --> S["Scheduler / Dispatcher"]
    S --> CQ["CPU Queue"]
    S --> GQ["GPU Queue"]
    CQ --> CW["CPU Worker"]
    GQ --> GW["GPU Worker"]
    CW --> MC["Metrics Collector"]
    GW --> MC
    RM["Resource Monitor"] --> S
    RM --> MC
```

| Thành phần | Trách nhiệm |
|---|---|
| Job Generator | Tạo hoặc replay job theo manifest workload |
| Incoming Queue | Chứa job chờ điều phối |
| Scheduler / Dispatcher | Chọn thiết bị và chuyển job vào queue tương ứng |
| CPU Queue / GPU Queue | Chứa job chờ trên từng thiết bị |
| CPU Worker / GPU Worker | Thực thi inference, trả kết quả hoặc thông tin lỗi |
| Resource Monitor | Theo dõi tài nguyên và trạng thái worker |
| Metrics Collector | Thu sự kiện, ghi log và tổng hợp metrics |

Chi tiết interface, đồng bộ và vòng đời job nằm trong [PLAN.md](PLAN.md).

## Scheduling Strategies

| Chiến lược | Nguyên tắc |
|---|---|
| CPU-only | Mọi job chạy trên CPU |
| GPU-only | Mọi job chạy trên GPU |
| Round Robin | Luân phiên gán job cho CPU và GPU |
| Resource-aware | Chọn thiết bị đủ tài nguyên, có thời gian hoàn thành dự kiến thấp hơn |

Resource-aware là chiến lược nghiên cứu chính; không giả định nó luôn tốt nhất.

## Metrics

- Queue waiting time: thời gian chờ điều phối và chờ tại thiết bị.
- Execution time và end-to-end latency.
- P50/P95/P99 latency và throughput.
- CPU/GPU job distribution.
- RAM/VRAM và resource usage; GPU utilization ghi nhận khi môi trường hỗ trợ.
- Scheduler overhead và failure rate.

Quy ước đo và công thức được xác định trong [Benchmark Plan](PLAN.md#8-benchmark-plan).

## Technology Stack

T06 backend smoke test ban đầu được thực hiện trên Ubuntu/WSL2, Python 3.10.12,
ONNX Runtime GPU 1.23.2 và NVIDIA GTX 1650 4 GB. Các benchmark phần cứng chính
T18–T33 được thực hiện trên NVIDIA GeForce RTX 5060 Laptop GPU. Backend dùng
`CPUExecutionProvider` và `CUDAExecutionProvider`. Các dependencies trực tiếp và
CUDA/cuDNN được khóa trong `requirements.txt`; phiên bản môi trường được lưu
cùng từng lượt chạy. Không dùng service-time profile đã hiệu chuẩn trên GPU này
cho thiết bị khác nếu chưa hiệu chuẩn lại.

## Project Scope

### MVP / Required scope

- Terminal interface; hai pretrained ONNX models và hai inference backends.
- Incoming/CPU/GPU queues; tối thiểu một CPU worker và một GPU worker.
- Bốn scheduling strategies, Resource Monitor và Metrics Collector.
- Workload generator/replay cho bốn mức tải.
- Synchronization, xử lý lỗi, graceful shutdown.
- Benchmark, biểu đồ, report và demo.

### Optional / Future extensions

Priority/deadline-aware scheduling, nhiều CPU workers, CPU affinity, dynamic batching, memory/power-aware scheduling, TensorRT, Jetson deployment và CPU/GPU/NPU extension.

Phiên bản đầu không bao gồm train model mới, viết CUDA kernel, GPU driver hoặc GUI.

## Repository Structure

Mã nguồn sử dụng src layout. Mỗi package có một trách nhiệm rõ ràng; hướng đọc,
luồng runtime, dependency rules và hướng dẫn debug nằm trong
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```text
src/edge_scheduler/
├── __init__.py
├── cli.py               # CLI arguments and validation
├── main.py              # Composition root and pipeline lifecycle
├── artifacts.py         # Run directories and latest-run metadata
├── reporting.py         # Reports from saved run artifacts
├── core/                # Jobs, devices, contracts and interfaces
├── workload/            # Workload generation, manifests and replay
├── inference/           # ONNX backends, preprocessing and model registry
├── monitoring/          # CPU/GPU probes and resource telemetry
└── runtime/
    ├── queues.py
    ├── schedulers.py
    ├── service_profiles.py
    ├── resource_aware.py
    ├── adaptive_batching.py
    ├── worker_loop.py   # Backend execution; emits messages only
    ├── controller.py   # Job lifecycle, dispatch and graceful shutdown
    └── backend_adapter.py
```

Repository-level resources:

- `tests/` — milestone-oriented unit, integration and hardware acceptance tests.
- `scripts/` — repeatable benchmark, calibration and audit commands.
- `docs/` — architecture and development guidance.
- `models/` and `inputs/` — external ONNX model and sample-image assets.
- `logs/` and `reports/` — run outputs, benchmark evidence and course handover.

Import implementation through its package, for example
`from edge_scheduler.runtime.controller import Controller`. Public exports such
as `from edge_scheduler import Job, Device` remain supported.

The Python wheel contains the application package, not the large model weights
or sample images. Keep those assets in a project data directory and point the
application to it with `--root` or `EDGE_SCHEDULER_ROOT`.

## Setup

### GPU environment đã kiểm chứng

Từ project root trên Linux/WSL2 x86-64 có NVIDIA driver hỗ trợ CUDA:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e ".[dev]"
nvidia-smi
```

`requirements.txt` khóa stack ONNX Runtime GPU/CUDA/cuDNN đã dùng cho các
benchmark. Cài project ở editable mode cùng pytest, Ruff và build tools bằng
extra dev. Chạy `.venv/bin/python -m pip check` để kiểm tra dependency consistency.

### CPU-only environment

Nếu không dùng CUDA, tạo một venv riêng và cài CPU extra:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[cpu,dev]"
```

Chỉ cài một distribution ONNX Runtime: chọn extra `cpu` hoặc `gpu`, không cài cả
hai trong cùng một môi trường. Với GPU extra có thể dùng
`pip install -e ".[gpu,dev]"` thay cho cặp lệnh GPU ở trên.

### Model and input assets

Khi chạy từ source checkout, project tự tìm thư mục gốc có cả `models/` và
`inputs/`. Với package cài đặt thông thường, để assets bên ngoài wheel và chỉ rõ
thư mục chứa chúng bằng `--root /path/to/project-assets` hoặc biến môi trường
`EDGE_SCHEDULER_ROOT=/path/to/project-assets`. Báo cáo có thể trỏ đến thư mục log
riêng bằng `--logs-dir`.

GPU backend gọi `onnxruntime.preload_dlls()` để tìm CUDA/cuDNN trong NVIDIA
site packages. Có thể cấu hình `LD_LIBRARY_PATH` theo T02 nếu môi trường riêng yêu cầu.
Không thay NVIDIA driver hoặc các phiên bản CUDA chỉ dựa trên số CUDA hiển thị bởi `nvidia-smi`.

### CUDA precision và hiệu chuẩn T11/T13

- Mặc định CUDA dùng `use_tf32=0` và `cudnn_conv_algo_search=EXHAUSTIVE`.
  T06 giữ phép kiểm định chặt `rtol=1e-4, atol=1e-4`, không tự nới ngưỡng.
- Stack đã kiểm chứng: Python 3.10, ONNX Runtime GPU 1.23.2, CUDA Runtime
  12.8.90, cuBLAS 12.8.4.1, cuDNN 9.10.2.21. Các CUDA wheels còn lại được
  khóa trong `requirements.txt`; không cài thêm ONNX Runtime thứ hai.
- CUDA 12.9/cuDNN 9.27 với ORT 1.23.2 từng làm ResNet50 không đạt strict
  parity khi dùng EXHAUSTIVE/HEURISTIC. DEFAULT đạt sai số nhưng phát nhiều
  cảnh báo convolution fallback và chậm hơn trong phép đo chẩn đoán. Vì vậy
  stack này không được chọn làm baseline hiện tại.
- Trace riêng để chứng minh compute CUDA, không suy từ danh sách provider.
- T11 lưu precision, thuật toán cuDNN và phiên bản runtime packages; T13 từ
  chối profile nếu môi trường hoặc chế độ precision không trùng pipeline.
- Có thể bật TF32 bằng `--cuda-tf32` ở cả pipeline và profiling. Đây là một
  cấu hình hiệu năng riêng; tuyệt đối không trộn số liệu TF32 bật/tắt.
- `config.json` và T11 `profile.json` ghi `cuda_tf32`, thuật toán cuDNN và
  toàn bộ runtime package versions. T13 từ chối profile cũ hoặc profile tạo
  bởi môi trường/precision khác; phải hiệu chuẩn lại trước khi dùng.
- Trước benchmark, khóa Python/CUDA/cuDNN, cùng input, manifest, seed, warmup
  và chế độ precision. Smoke test không đủ để kết luận tốc độ.

## Running

Chạy từ project root. Makefile tự dùng `.venv/bin/python` và đặt `PYTHONPATH`.
Mỗi câu lệnh trên một dòng:

```bash
make run
make run POLICY=gpu-only JOBS=1000 WINDOW=5 UPDATE=0.5
make profile
make profile DEVICE=cpu RUNS=100 REPEATS=3
make report
make report RUN=logs/pipeline/20261022T070800Z_aee73f52
make report RUN=logs/profiling/<run_id>
make help
```

`make run` mặc định Round Robin, 1000 jobs, Recent 5 giây và cập nhật 1 giây.
`WINDOW` là cửa sổ các job thành công **kết thúc** trong khoảng vừa qua;
`UPDATE` chỉ là chu kỳ vẽ lại bảng, không thay chu kỳ lấy mẫu phần cứng 200 ms.
Throughput Recent chia cho độ dài cửa sổ, hoặc thời gian từ arrival đầu nếu
chưa đủ cửa sổ. P50/P95 hiển thị kèm số mẫu, thiếu dữ liệu là `—`.
Summary cuối lượt luôn tính trên toàn workload. Terminal thật cập nhật bảng
tại chỗ; khi redirect sang file, hiển thị các dòng log thường không có ANSI.

`make report` chọn lượt pipeline/profiling được tạo gần nhất qua `latest.json`,
kể cả lượt failed (trạng thái được ghi rõ). `RUN` chỉ định chính xác thư mục;
đường dẫn sai hoặc thiếu artifact báo lỗi, không fallback sang lượt khác.
Loại report đọc từ `config.json.run_type`, không suy từ tên thư mục; vẫn hỗ
trợ config pipeline lịch sử. Kết quả là `<run_id>/report/report.md` và PNG trong
`report/figures/`; không chạy lại inference. Lượt đang chạy có thể chưa đủ
artifact để tạo report hoàn chỉnh. Có thể đổi tên/di chuyển thư mục rồi dùng RUN.

Tham số CLI bổ sung truyền qua `ARGS`, ví dụ:

```bash
make run JOBS=20 ARGS="--profile --require-gpu-metrics"
make profile RUNS=5 REPEATS=1 ARGS="--verify-cuda --require-gpu-metrics"
PYTHONPATH=src .venv/bin/python -m edge_scheduler.main --help
```

`--jobs` là tổng job trong một batch; model được chọn luân phiên từ `--models`.
Các policy hỗ trợ là `cpu-only`, `gpu-only`, `round-robin`, `resource-aware`.
Resource-aware cần `--service-profile` từ T11 với cùng `cuda_tf32`.
Controller chỉ prepare thiết bị mà policy yêu cầu: CPU-only không nạp model GPU,
GPU-only không nạp model CPU; Round Robin và Resource-aware prepare cả hai.
`--no-gpu-telemetry` chỉ tắt NVML, không tắt GPU inference hoặc cho phép fallback.
Nếu có `CUDA_VISIBLE_DEVICES`, cần chỉ rõ `--gpu-uuid` cho NVML hoặc tắt GPU telemetry.

Mỗi lượt tạo `logs/pipeline/<run_id>/` với:

- `config.json`: tham số, model, thiết bị được prepare, phiên bản môi trường và phạm vi đo.
- `events.jsonl`: mỗi dòng một JobEvent, ghi liên tục bằng writer thread riêng.
- `jobs.csv`: ghi khi job terminal; thiết bị, trạng thái, timestamps monotonic theo giây, waiting/execution/latency, scheduler overhead, top-1 và lỗi. Job chưa terminal khi timeout nằm trong summary checkpoint, chưa có dòng CSV kết thúc.
- `resources.csv`: CPU/RAM/process/VRAM, worker/queue state, phase và lỗi từng metric.
- `summary.json`: accepted/completed/failed, job chưa kết thúc, đối soát, phân bố thiết bị, mean/P50/P95/P99 theo ms, throughput và diagnostics sau cleanup.
- `profiles/` nếu bật `--profile`: trace của hai model/device; GPU phải có compute CUDA. Trace gồm warm-up và có overhead, kể cả GPU warm-up ở policy CPU-only.

T10 collector nhận `record/flush/close`; writer có queue giới hạn, controller không
ghi đĩa trực tiếp. Khi queue đầy, record chờ tối đa 250 ms để writer giải phóng slot;
quá hạn sẽ báo lỗi thay vì block vô hạn hoặc âm thầm bỏ log. flush/close đồng bộ
cả hai file bằng fsync; lỗi ghi hoặc đồng bộ được công khai và làm lượt chạy thất
bại, job đã nhận vẫn được drain. Đã stress 9.000 Job / 36.000 event vượt queue
32.768: không mất event, đủ 9.000 dòng CSV. Summary đối chiếu collector với
controller. Scheduler overhead đo snapshot + chọn thiết bị + enqueue, loại chi
phí ghi sự kiện; không đồng nhất với dispatch waiting time.

Run ID có dạng `YYYYMMDDTHHMMSSZ_<8 ký tự UUID>`, thời gian UTC lúc tạo thư mục
trước prepare/warm-up. Ví dụ `20261022T070800Z_aee73f52` là 22/10/2026 07:08 UTC,
tức 14:08 UTC+7. Mỗi lượt dùng thư mục mới, không ghi đè lượt cũ.

Job metrics loại thời gian prepare/warm-up, chỉ tổng hợp phân vị trên job thành
công. Throughput lấy số job thành công chia thời gian từ arrival đầu tới terminal
cuối, kể cả terminal failed. Resource summary gồm mọi phase, dùng trung bình
cộng theo mẫu và `observed_max`, không phải peak tuyệt đối. Batch nhỏ chưa đủ
để diễn giải P99 như một kết quả benchmark ổn định.

Exit code: 0 khi toàn bộ job thành công, đối soát và cleanup/log đều đạt; 1 khi
lỗi hoặc có job failed; 2 khi tham số CLI sai; 130 khi Ctrl+C. Ctrl+C ngừng nhận
job và drain các job đã nhận. `--timeout` giới hạn lần chờ workload;
`--shutdown-timeout` giới hạn **mỗi lần thử drain**, không phải hard timeout của
process. Khi drain timeout, main ghi checkpoint job chưa hoàn thành vào
`summary.json` rồi tiếp tục thử đóng; không đóng session đang infer. Native call
bị treo có thể khiến cleanup tiếp tục chờ, do controller dùng worker thread.

Pipeline đã có replay low/medium/high/burst và Resource-aware CLI. Cả bốn
policy có thể chạy cùng manifest; smoke test không thay cho benchmark thống kê
T15. T10 thu sự kiện, thống kê và scheduler overhead.

### T11: model/device profiling

`make profile` mặc định hai model × CPU/GPU × 3 lượt, 100 inference/cặp/lượt,
5 warm-up, 2 ORT intra-op threads. Mỗi cặp/mỗi lượt chạy trong **process mới**,
chỉ nạp một model. Đổi thứ tự cặp giữa các lượt. Dùng `DEVICE=cpu` khi không
có GPU; yêu cầu GPU lỗi sẽ báo failed, không chuyển inference sang CPU.

```text
logs/profiling/<run_id>/
├── config.json
├── measurements.csv       # Từng inference: model, device, repeat, timestamps, ms
├── resources.csv          # Mẫu tài nguyên, model/device/repeat và phase
├── profile_summary.csv    # Bảng tổng hợp để mở bằng Excel/LibreOffice
├── profile.json           # Profile cho scheduler nạp
├── summary.json           # Trạng thái, lỗi và chi tiết các trial
└── trials/                # Log gốc, config, PID/thiết bị của từng process
```

Đo baseline trước load, ready sau load/warm-up; báo cáo median baseline/ready/
delta qua các lượt thành công, observed maximum trong phase inference. RSS là
toàn process, VRAM là toàn GPU; delta có dấu và có thể chịu ảnh hưởng ứng dụng
khác. Dữ liệu thiếu giữ trống, nguyên nhân nằm trong resource log/trial summary.
Sampling có thể bỏ lỡ đỉnh ngắn, không coi observed maximum là peak tuyệt đối.
Thời gian inference gồm đọc ảnh, preprocess, transfer khi cần, ONNX run đồng bộ
và validation; loại prepare/warm-up, đợi sampler và ghi file.

Mặc định tắt ORT trace để đo thời gian. `--verify-cuda` bật trace để nghiệm thu
compute, có overhead; profile có trace không được dùng làm calibration.
`ServiceTimeProfile.from_file(path)` nạp `profile.json`, từ chối lượt failed,
profile incomplete, NaN/Infinity và timings có trace. Nó chưa tự bật Resource-aware
hoặc cung cấp remaining-time/memory policy T13. Profile bộ nhớ độc lập phải xét
session đã nạp khi dùng trong pipeline, tránh cộng lại bộ nhớ thường trú.

`logs/pipeline/latest.json`, `logs/profiling/latest.json` và `logs/latest.json`
lưu đường dẫn/trạng thái lượt gần nhất. Output tùy chỉnh qua `ARGS="--output-dir ..."`
có pointer trong thư mục riêng; chọn lượt đó bằng `RUN=...`.

### T15/T16: benchmark bốn scheduler trên cùng workload

Dùng profile T11 mới **đã pass**, không bật ORT trace khi đo tốc độ. Bộ chạy
sinh một manifest cố định cho từng mức tải, phát lại manifest cho tất cả
policy/lượt lặp, đảo thứ tự policy có seed và đối chiếu số job sau mỗi run.

```bash
PYTHONPATH=src .venv/bin/python scripts/t15_benchmark.py \
  --profile logs/profiling/<profiling_run_id>/profile.json \
  --jobs 48 --repeats 3 --warmup 5
```

Mặc định **48 lượt**: CPU-only, GPU-only, Round Robin và Resource-aware
nhân với low/medium/high/burst và 3 repeats. Low/medium/high dùng Poisson
arrival rate bằng 20%/65%/150% tổng throughput ước lượng từ T11,
không phải throughput đo được; burst gửi 8 job mỗi 0,12 giây.
Thư mục `logs/benchmark/<run_id>/` chứa `plan.json`, bản copy T11 profile,
`manifests/`, `run_index.jsonl`, log/summary từng lượt dưới `trials/`,
`aggregate.json`, `report.md`, và đồ thị PNG. Không sửa log T11 cũ.

Nếu chỉ muốn kiểm tra nhanh toàn bộ luồng, chạy `--jobs 8 --repeats 1`;
pilot không được xem là benchmark chính thức. Với benchmark lặp, dùng median
theo từng run và khoảng biến động P95, không giả định Resource-aware luôn tốt
hơn. Các run dùng một ảnh lặp lại để đo scheduling, không phải độ chính xác
nhận dạng. Metric VRAM là toàn GPU, có thể chịu ảnh hưởng ứng dụng khác.
Tài liệu tham khảo: ONNX Runtime Performance Tuning/Profiling và NVIDIA
TensorRT-RTX Performance Benchmarking.

Chạy T06 độc lập, không cần queue/controller:

```bash
.venv/bin/python scripts/T06_worker_test.py --device cpu
.venv/bin/python scripts/T06_worker_test.py --device both --require-gpu --profile
```

Mặc định: batch 1, 5 warm-up/model/device, 10 job/model/device, 2 intra-op threads,
inter-op 1, execution mode sequential, tắt intra-op spinning. Hai model được gọi
xen kẽ để kiểm tra tái sử dụng session. Mỗi lượt tạo thư mục riêng trong `logs/t06/`.
`summary.json` có config, package versions, kết quả và lỗi nếu có; `jobs.csv` có thời
gian từng job; `outputs.npz` giữ output đầu tiên mỗi model/device; `profiles/` giữ trace.

GPU yêu cầu mà không chạy được sẽ trả exit code 1, không skip hoặc chuyển sang CPU.
Khi có `--profile`, mỗi model GPU phải có operator Conv/Gemm/MatMul chạy trên CUDA.
`--device both` còn so output CPU/GPU với mặc định `rtol=1e-4`, `atol=1e-4`.
Thời gian gồm đọc ảnh/preprocess, transfer khi cần, ONNX run và kiểm tra output;
load/warm-up được ghi riêng. Bật profiling có overhead, không dùng số liệu này
để kết luận scheduler nào tốt hơn.

Kiểm thử:

```bash
# Không yêu cầu GPU: test CPU thật và unit tests; test GPU được ghi rõ là skipped.
.venv/bin/python -m unittest discover -s tests -v

# Nghiệm thu có GPU: CUDA phải chạy được; không skip nếu khởi tạo GPU lỗi.
T06_TEST_GPU=1 T08_TEST_GPU=1 .venv/bin/python -m unittest discover -s tests -v
```

Sau refactor package ngày 22/10/2026, suite có GPU thật đạt **84/84 tests**, không
skip. Lượt mặc định đạt 82 tests và skip 2 ca GPU thật. Có regression test nạp
cả hai model và ảnh mẫu bằng root mặc định khi current working directory nằm
ngoài project; demo và các CLI T03/T06/T08 cũng đã được chạy từ thư mục ngoài.

Sau khi bổ sung entry point pipeline, suite ngày 22/10/2026 đạt **99/99 tests**
với CUDA/NVML thật, không skip. Lượt mặc định đạt 96 tests và skip 3 ca GPU.
Test tích hợp mới chạy cả ba policy qua controller + backend ONNX thật + monitor,
kiểm tra phân bố job, đối soát, CUDA trace và cleanup. Các ca bổ sung còn kiểm
tra adapter, công thức metrics, lỗi startup/input/log, Ctrl+C và timeout/retry.

Sau khi bổ sung T10/T11 ngày 29/10/2026, suite đạt **113/113 tests với CUDA/NVML
thật, không skip**. Có thêm kiểm thử streaming collector, Recent window,
writer/queue lỗi, profiling CPU thật trong process độc lập, profile loader và
report cho lượt chỉ định/đổi tên thư mục. Nghiệm thu lệnh Make và artifact mẫu
được ghi trong [báo cáo T10/T11](reports/261029_t10_t11_implementation.md).

Dùng trong T07 với `PYTHONPATH=src`:

```python
from edge_scheduler.inference.cpu_backend import CPUBackend

backend = CPUBackend()
try:
    backend.prepare()
    output = backend.infer("resnet50", "inputs/test.jpg")
finally:
    backend.close()
```

`GPUBackend` có cùng API. Một instance thuộc một worker, gọi tuần tự từ thread
sở hữu; không chạy `close()` đồng thời với `infer()`. `prepare()` khi đã sẵn sàng
là no-op; `close()` gọi lặp được và có thể `prepare()` lại. Backend không sửa Job.
`input_ref` phải là đường dẫn tương đối nằm trong project root, kể cả sau khi resolve symlink.
Root mặc định lấy từ vị trí package; có thể truyền `root=...` khi khởi tạo.

Entry point pipeline là `python -m edge_scheduler.main` với `PYTHONPATH=src`
như trên; không dùng lệnh `python run.py --scheduler ...` trong kế hoạch cũ.

## Resource Monitor T08

Đã cài và khóa `psutil==7.2.2`, `nvidia-ml-py==13.615.71` trong requirements.
NVML binding được import bằng `pynvml`; không cần PyTorch hoặc TensorFlow.

```bash
# Đọc tài nguyên độc lập: mặc định 200 ms/mẫu, 10 giây.
.venv/bin/python scripts/T08_monitor_test.py --duration 10 --interval 0.2

# Chạy cả CPU/GPU backend, yêu cầu đọc được VRAM; utilization vẫn là metric tùy khả năng.
.venv/bin/python scripts/T08_monitor_test.py --workload both --runs 100 --require-gpu-metrics

# Ba cặp bật/tắt monitor, giữ nguyên session, luân phiên thứ tự chạy.
.venv/bin/python scripts/T08_monitor_test.py --workload both --runs 100 \
  --require-gpu-metrics --overhead-repeats 3

# Chỉ kiểm tra T08 có GPU, hoặc dùng T06_TEST_GPU=1 để yêu cầu GPU cho cả T06/T08.
T08_TEST_GPU=1 .venv/bin/python -m unittest discover -s tests -p 'test_t08_*.py' -v
```

`--no-gpu` tắt telemetry GPU, không tắt GPU inference nếu đã yêu cầu workload GPU.
`--gpu-index` là NVML index; `--device-id` là CUDA ordinal. Có thể truyền
`--gpu-uuid` để ánh xạ rõ GPU, bắt buộc với workload GPU nếu đã đặt
`CUDA_VISIBLE_DEVICES` và bật telemetry. UUID/name thực tế được ghi vào metadata.

Mỗi run có `config.json`, `resources.csv`, `monitor_summary.json`, `summary.json`;
đo overhead bổ sung thư mục `overhead/<iteration>/`. Các log lưu CPU%, RAM
available/total/usage%, process RSS/CPU%, VRAM total/used/free và GPU utilization.
Missing metrics dùng ô CSV rỗng và `errors_json`, không giả thành 0. Một metric
NVML không hỗ trợ không làm mất metric khác hoặc đánh dấu GPU backend chết.

CPU/RAM là phạm vi OS/WSL nhìn thấy. RSS là toàn process; VRAM là toàn GPU được
chọn, có thể gồm ứng dụng khác. Trường `ram_free_mb` hiện có chứa RAM available;
tất cả trường `_mb` của lượt mới dùng **MB = bytes / 1.000.000**;
**1000 MB = 1 GB = 1.000.000.000 bytes**. Process CPU% có thể lớn hơn 100 khi dùng nhiều core.

Lượt mới ghi `memory_unit="MB"`, schema version 2 trong config/metadata;
profiling và pipeline summary cũng ghi đơn vị. Log lịch sử vẫn giữ MiB
(bytes / 1.048.576). `make report` đọc đơn vị từ config để ghi đúng nhãn,
không đổi số hoặc gán nhầm MB cho dữ liệu cũ; config lịch sử không ghi đơn vị
được hiểu là MiB. Khi so sánh các lượt khác đơn vị phải quy đổi trước.

T08 không đo từng job: mẫu 200 ms không ghi lại mọi biến động của job 10 ms.
`observed_max` chỉ là đỉnh quan sát trong log. `timestamp_s`/snapshot.timestamp
là lúc bắt đầu đọc mẫu để truy vấn chậm không làm dữ liệu cũ trông như mới;
log có thêm sample duration và thời điểm đọc trạng thái chương trình.

Tích hợp với T07/T13, dùng `PYTHONPATH=src`:

```python
from edge_scheduler.monitoring.monitoring_models import WorkerRegistry
from edge_scheduler.monitoring.resource_log import ResourceCSVLogger
from edge_scheduler.monitoring.resource_monitor import ResourceMonitor

registry = WorkerRegistry()  # T07 gọi set_ready/set_running/set_unavailable.
logger = ResourceCSVLogger("logs/my_run/resources.csv")  # Không ghi đè file cũ.
monitor = ResourceMonitor(worker_state_provider=registry.snapshot, sink=logger)
try:
    monitor.start()
    if not monitor.wait_for_sample(5):
        raise RuntimeError(monitor.diagnostics)
    sample = monitor.read_sample()  # Có stale, tuổi dữ liệu và lỗi từng metric.
    snapshot = monitor.snapshot()  # Giữ nguyên ResourceSnapshot T04 cho Scheduler.
    # Controller truyền snapshot + queued_jobs cho Scheduler.choose_device(...).
finally:
    try:
        monitor.close()
    finally:
        logger.close()  # Drain/flush sau khi sampler ngừng phát mẫu.
```

`snapshot()` không đo phần cứng hoặc ghi file; nó đọc cache và callback trạng
thái. Callback worker/queue/phase phải nhanh, an toàn thread và không làm I/O.
`queue_lengths_provider` tùy chọn nhận mapping tên queue → số job; khi thiếu
nguồn, log ghi `not_configured`, không tạo số 0 giả. Độ dài queue phục vụ log;
Scheduler vẫn nhận danh sách queued_jobs trực tiếp từ T05.

Monitor có `start()`/`close()` idempotent, có thể start lại khi thread đã dừng.
Sink do caller sở hữu; khi restart cần sink còn mở hoặc sink mới. Trước mẫu đầu,
sequence=0, metric=None và stale=True. Mặc định stale sau 1 giây; Scheduler cần
kiểm tra timestamp và Controller vẫn kiểm tra worker trước dispatch. Xem
`diagnostics` để phát hiện sampler/writer lỗi; không suy ra worker health từ utilization.

`WorkerState` bổ sung hai trường mặc định: `running_started_s` và
`estimated_remaining_known`. Busy vẫn có thể available; ước lượng khi đang
chạy mặc định chưa biết, T11/T13 phải xét flag trước khi dùng remaining time.
`memory_free_mb` trong snapshot là bộ nhớ khả dụng của thiết bị, không phải bộ
nhớ được quy riêng cho worker. `ResourceSampleSink.record_resource()` là luồng
log riêng; `MetricsCollector.record(JobEvent)` không đổi.

## Architecture and learning path

Start with [docs/LEARNING_PATH.md](docs/LEARNING_PATH.md) for a guided introduction and study order. Then use [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module responsibilities, runtime flow, dependency rules and debugging.

## Current Status

**Status: Technical MVP complete.**

Project đã đi từ backend CPU/CUDA và Job lifecycle đến hệ thống điều phối có bốn
policy, Resource Monitor, Metrics Collector, workload replay, profiling và
benchmark. Hai model ONNX được dùng xuyên suốt là MobileNetV2 và ResNet50.

- **T15–T18:** benchmark scheduler, hardware stability, NVML/dmon monitoring và
  độ tin cậy của event logging; T18 audit 80 runs và 3.840 Jobs.
- **T19–T21:** phân tích preprocessing/inference, multi-image workload với
  Oxford-IIIT Pet và Caltech-101, GPU worker pool và worker-aware Resource-aware
  ETA. Caltech-101 sample vẫn local-only pending rights confirmation.
- **T22–T28:** dynamic batching pilot, bounded same-model batching, parallel
  preprocessing, batch-wait tuning, homogeneous per-model arrivals và queue
  telemetry.
- **T29–T32:** batch-aware Resource-aware scheduling và queue-aware adaptive
  batch wait. T30–T32 có 270 benchmark trials được audit độc lập, 20.736 Jobs
  reconciled và 33.627 resource samples; không có dropped resource samples
  hoặc audit errors. Adaptive wait vẫn opt-in và không có hard real-time claim.
- **T33:** integrated Resource-aware + adaptive B4 demo đạt 48/48 Jobs, 0 failed,
  0 unfinished; CPU/GPU xử lý 12/36 Jobs. Throughput 163,41 Jobs/s và P95
  end-to-end 291,03 ms trên RTX 5060 Laptop GPU / WSL2.

Full regression baseline for the refactoring branch: 244/244 tests PASS
(14 Nov 2026). Re-run `compileall`, `pip check` and `git diff --check` after each change. Kết quả trên một máy không chứng minh khả năng tổng
quát sang Jetson hoặc các GPU khác.

### Acceptance reports and handover

- [T15–T17 acceptance](reports/20261112_T15_T16_T17_ACCEPTANCE.md)
- [T18 hardware audit](reports/20261112_T18_HARDWARE_AUDIT.md)
- [T19 diagnostics](reports/20261112_T19_DIAGNOSTICS_AND_LOGGING.md)
- [T20 multi-image/cache](reports/20261112_T20_MULTI_IMAGE_AND_CACHE.md)
- [T21 Caltech-101](reports/20261112_T21_CALTECH101_MULTI_IMAGE.md)
- [T23 bounded batching](reports/20261113_T23_BOUNDED_GPU_BATCHING.md)
- [T24 preprocessing](reports/20261113_T24_PREPROCESSING_AND_IO_BINDING.md)
- [T32 adaptive batch-wait acceptance](reports/20261114_T32_ADAPTIVE_BATCHING_ACCEPTANCE.md)
- [T33 integrated demo](reports/20261114_T33_FINAL_DEMO_ACCEPTANCE.md)
- [Final course-report draft](reports/FINAL_COURSE_REPORT_DRAFT.md)
- [Final handover checklist](reports/FINAL_HANDOVER_CHECKLIST.md)

The remaining open tasks are research/deployment extensions: target-application
arrival trace, CUPTI kernel profiling, formal confidence intervals for selected
older batch sweeps, GPU-resident preprocessing, sustained power/thermal tests,
Jetson validation and dataset redistribution-rights confirmation. They are
not blockers for the current technical MVP. Lecturer/rubric acceptance and
final report formatting remain separate submission steps.

Kế hoạch kỹ thuật và bằng chứng theo milestone nằm trong [PLAN.md](PLAN.md).

## Limitations

Thử nghiệm ban đầu dự kiến thực hiện trên laptop/PC có CPU và NVIDIA GPU. Kết quả chưa thể đại diện cho toàn bộ nền tảng Edge AI. Hiệu quả phụ thuộc model, workload, chi phí truyền dữ liệu, phần cứng và sai số ước lượng của scheduler. GPU utilization trong WSL được thu thập nếu môi trường hỗ trợ và không phải điều kiện bắt buộc để nghiệm thu.
T24 mở rộng kiểm tra trên medium/burst: một GPU worker + 4 preprocessing threads tăng throughput lần lượt 37,6% và 41,3%, P95 giảm 27,6% và 29,4%. Với hai GPU workers, không nên cấp 4 preprocessing threads cho mỗi worker: burst throughput giảm còn 195,68 Job/s. Cấu hình 2 GPU workers + 2 preprocessing threads/worker đạt 241,97 Job/s ở saturated nhưng dùng khoảng 2,91 GB VRAM và CPU P95 180,3%. Dữ liệu: logs/t24_repeats/gpu_workers_preprocess_matrix_aggregate.json.
T25 đã sweep batch wait 0/1/2/4 ms trên low/medium/burst/saturated (3 repeats mỗi cấu hình, 48/48 runs PASS). Default batch wait giảm từ 2 ms xuống 1 ms; 0 ms vẫn dùng được khi queue đã đủ batch hoặc workload low-rate. Batch size mặc định vẫn là 1. Báo cáo: reports/20261113_T25_BATCH_WAIT_TUNING.md.
T26 kiểm tra staggered multi-model arrivals (0,5/2/5 ms) với batch wait 0/1/2/4 ms, 5 repeats mỗi cấu hình: 60/60 GPU runs và 2.880/2.880 Jobs PASS. Kết quả không có wait tối ưu cho mọi arrival pattern; giữ mặc định 1 ms vì cân bằng tốt nhất, không bật adaptive wait khi chưa có queue-age/arrival telemetry. Báo cáo: reports/20261113_T26_STAGGERED_ARRIVAL_BATCH_WAIT.md.
T27 tách luồng homogeneous theo từng model: MobileNetV2/ResNet50, arrival 0,5/2/5 ms. Tổng 76 GPU runs, 1.824/1.824 Jobs PASS. Khi cùng model đến mỗi 0,5 ms, wait 4 ms gom đủ batch-8 ổn định và tăng throughput khoảng 36–37%, giảm P95 khoảng 19%; với 2/5 ms thì không cải thiện batch-size distribution. Giữ global default 1 ms, chỉ cân nhắc adaptive wait theo từng model sau khi có queue-depth/arrival telemetry và trace thật. Báo cáo: reports/20261113_T27_HOMOGENEOUS_MODEL_ARRIVALS.md.
T28 bổ sung telemetry queue GPU theo model: queue_depth và oldest_age_ms (từ thời điểm dispatch vào GPU queue), ghi vào resources.csv và LiveDisplay. Real GPU saturated smoke 192/192 Jobs PASS; 362 resource samples, quan sát được queue depth từng model và xác nhận queue về 0 khi drain xong. Chưa thay đổi scheduling hay batch wait. Báo cáo: reports/20261113_T28_PER_MODEL_QUEUE_TELEMETRY.md.

T29 tích hợp batch-aware Resource-aware Scheduler, dùng batch-service profile đã hiệu chuẩn và queue/worker telemetry để so sánh CPU singleton với GPU batch. Giữ batch-aware scheduling opt-in, không thay đổi mặc định batch 1. T30 hoàn thành 105/105 lượt benchmark paired trên 7 cấu hình × 5 workload × 3 repeats; audit 8.064 Jobs, 12.296 resource samples, zero dropped samples. T31 bổ sung 90/90 lượt trên 6 cấu hình × 5 workload × 3 repeats; audit 6.912 Jobs, 10.805 resource samples; High/Burst/Saturated được mở rộng 5 repeats và High có thêm 10-repeat analysis.

T32 bổ sung adaptive batch wait theo từng model: EMA inter-arrival, cùng-model queue depth, predicted fill time và tuổi Job đầu tiên; policy chỉ chờ khi batch đầy có khả năng hình thành trong giới hạn 1 ms. Mặc định fixed-wait vẫn được giữ; adaptive là tùy chọn. 75/75 lượt GPU benchmark PASS trên 5 workload × 3 scheduler × 5 repeats; audit 5.760 Jobs, 1.920 Resource-aware decisions, 10.526 resource samples, 1.956 adaptive-wait decisions và zero dropped samples. So sánh paired với fixed B4 cho thấy median P95 cải thiện ở cả 15 tổ hợp workload/scheduler; chưa tuyên bố ý nghĩa thống kê. Full regression đạt 239/239 tests. Xem reports/20261114_T32_ADAPTIVE_BATCHING_ACCEPTANCE.md.

T33 final integrated demo sử dụng Resource-aware + adaptive B4 trên workload burst hỗn hợp 48 Job: 48/48 completed, 0 failed, CPU/GPU lần lượt xử lý 12/36 Job, 124 resource samples và 192 lifecycle events; không dropped logs. Artifact: logs/t33_final_demo/20261113T191208Z_18803c34/. Xem reports/20261114_T33_FINAL_DEMO_ACCEPTANCE.md và bản thảo báo cáo môn học reports/FINAL_COURSE_REPORT_DRAFT.md.

Lệnh chạy lại demo cuối từ project root:

```bash
PYTHONPATH=src .venv/bin/python -m edge_scheduler.main \
  --scheduler resource-aware \
  --service-profile logs/profiling/20261112T131955Z_d108e3aa/profile.json \
  --batch-service-profile logs/profiles/t31_batch4_service_profile.json \
  --gpu-workers 1 --gpu-batch-size 4 --gpu-batch-wait-ms 1 \
  --adaptive-gpu-batch-wait --gpu-preprocess-workers 4 \
  --manifest logs/workloads/t23_mixed_burst_48.json \
  --output-dir logs/t33_final_demo --warmup 5 \
  --monitor-interval 0.05 --max-sample-age 1 \
  --timeout 180 --shutdown-timeout 180 --require-gpu-metrics
```
