# Kế hoạch triển khai và đánh giá project CPU/GPU Edge AI

Tài liệu này ghi lại phạm vi, tiêu chí và bằng chứng triển khai/đánh giá project. Giới thiệu tổng quan và hướng dẫn chạy nằm trong [README.md](README.md). Cập nhật 2026-11-14: các tiêu chí MVP đã được triển khai và kiểm tra qua T15–T33; T30–T32 có 270 lượt benchmark được audit độc lập và T33 có demo tích hợp 48/48 Jobs PASS. Bản thảo báo cáo kỹ thuật đã có tại `reports/FINAL_COURSE_REPORT_DRAFT.md`. Các checklist còn mở hiện chủ yếu là nghiên cứu/deployment mở rộng, trace ứng dụng thực tế, profiling CUPTI, kiểm định thống kê sâu, power/thermal và Jetson; xác nhận rubric/nộp bài của giảng viên vẫn chưa thực hiện.

## 1. Scope

### Required scope

Terminal interface; ít nhất hai pretrained ONNX models; CPU/GPU inference; incoming/CPU/GPU queues; tối thiểu một worker mỗi thiết bị; bốn scheduler; Resource Monitor; Metrics Collector; workload generator/replay; synchronization, xử lý lỗi và graceful shutdown; benchmark, report/demo.

### Optional scope

Priority/deadline-aware scheduling, nhiều CPU workers, CPU affinity, dynamic batching, TensorRT, memory/power-aware scheduling, Jetson và mở rộng CPU/GPU/NPU. Chỉ thực hiện sau khi MVP ổn định.

### Out of scope

Train model mới, tự viết CUDA kernel/GPU driver/deep learning framework, thiết kế phần cứng và GUI trong phiên bản đầu. Không triển khai automatic retry ở MVP để đơn giản hóa kiểm soát xử lý trùng.

## 2. Functional Requirements

- Mỗi job có ID duy nhất, model, input, timestamps, thiết bị được gán, trạng thái và kết quả/lỗi.
- Job Generator tạo/replay mixed workload với low, medium, high và burst load.
- Có Incoming Queue, CPU Queue, GPU Queue và các worker độc lập.
- Scheduler hỗ trợ CPU-only, GPU-only, Round Robin và Resource-aware.
- Resource-aware xét thời gian xử lý theo model–device, công việc đang chạy/chờ, tài nguyên và trạng thái worker.
- Monitor cung cấp snapshot tài nguyên; collector ghi sự kiện và tổng hợp metrics.
- Sử dụng queue phù hợp với thread/process và bảo vệ dữ liệu chia sẻ khi cần; kiểm tra race condition/deadlock trong các kịch bản tích hợp.
- Xử lý lỗi có nguyên nhân; kiểm soát không mất/trùng job trong các kịch bản kiểm tra.
- Graceful shutdown ngừng tạo job, xử lý hết job đã tiếp nhận, đóng worker và flush log. Khi lỗi nghiêm trọng, ghi rõ job chưa hoàn thành.

## 3. System Requirements

| Hạng mục | Yêu cầu / công việc xác nhận |
|---|---|
| Hardware | CPU x86-64, NVIDIA GPU hỗ trợ CUDA, SSD; cấu hình mục tiêu khoảng 4 CPU cores, RAM 16 GB, VRAM 4 GB; điều chỉnh theo model thực tế |
| Environment | Windows 11 + WSL2 + Ubuntu dự kiến; có thể dùng Linux trực tiếp nếu nhóm thống nhất |
| Runtime | Python và ONNX Runtime; chưa khóa version |
| CUDA | Chọn CUDA/cuDNN dependencies tương thích với ONNX Runtime theo tài liệu chính thức khi setup |
| CPU inference | Smoke-test thành công bằng `CPUExecutionProvider`; ghi CPU thread settings |
| GPU inference | Smoke-test thành công bằng `CUDAExecutionProvider`; xác nhận thực thi CUDA thực tế, không chỉ provider khả dụng |
| Benchmark models | T03 chọn ít nhất hai pretrained ONNX models có chi phí khác nhau; mỗi model chạy được trên cả CPU/GPU |
| Monitoring | Thu CPU load, RAM, queue state, worker state và GPU memory khi khả dụng; ghi rõ giới hạn/missing metrics |

**GPU utilization % trong WSL không phải điều kiện bắt buộc để hoàn thành project.** Nếu metric không được hỗ trợ, ghi là unavailable thay vì thay bằng 0 hoặc số liệu suy đoán. Xác nhận backend GPU vẫn phải dựa trên inference thực tế và bằng chứng thực thi phù hợp.

Camera không bắt buộc; có thể dùng ảnh/video sẵn có. Nạp model và warm-up trước khi worker nhận workload đo lường. Không coi việc cài đồng thời hai gói ONNX Runtime CPU/GPU trong cùng môi trường là yêu cầu.

## 4. Architecture Responsibilities

Các interface dưới đây là hợp đồng thiết kế dự kiến, không phải API đã tồn tại.

| Thành phần | Input / output | Trách nhiệm |
|---|---|---|
| Job | `job_id`, `model_id`, `input_ref`, `priority`; timestamps, device, status, result/error | Lưu dữ liệu và vòng đời; `deadline` chỉ khi mở rộng |
| Scheduler | Nhận job + queue/resource/worker snapshot; trả device và sự kiện dispatch | Quyết định điều phối; chuyển job đúng một queue; đo overhead |
| Worker | Nhận job từ device queue; trả sự kiện start/finish và result/error | Sở hữu inference session, load/warm-up model một lần; xử lý độc lập |
| Queue | Nhận/lấy job và tín hiệu shutdown | Giao tiếp producer–consumer an toàn theo thread/process được chọn |
| Monitor | Đọc tài nguyên và tình trạng worker; xuất snapshot/log | Cung cấp thông tin cho scheduler, ghi thời điểm lấy mẫu và metric unavailable |
| Metrics Collector | Nhận sự kiện theo job ID và resource samples; xuất log/summary | Đối soát job, ghi dữ liệu và tính metrics nhất quán |

Job Generator sinh manifest và replay arrival schedule vào Incoming Queue. Trạng thái bình thường: `CREATED → WAITING → SCHEDULED → RUNNING → COMPLETED`; lỗi chuyển sang `FAILED` kèm nguyên nhân. T04 chốt thành phần chịu trách nhiệm cập nhật từng trạng thái và quyền truy cập dữ liệu chia sẻ.

### Resource-aware decision

Với một worker mỗi thiết bị, ước lượng thời gian hoàn thành tương đối:

```text
estimated_finish_delay(device, job)
    = estimated_remaining_time_of_running_job
    + sum(estimated_service_time_of_each_queued_job)
    + estimated_service_time(device, job)
```

Profiling xây dựng `estimated_service_time` riêng cho từng model–device. Xác định rõ chi phí này đã bao gồm transfer/preprocessing hay chưa để tránh cộng hai lần. Có thể cập nhật bằng trung bình trượt. Kiểm tra worker hoạt động và đủ bộ nhớ; dùng quy tắc cố định khi hai lựa chọn tương đương. CPU load và GPU memory là thông tin bổ sung.

## 5. Milestones

Các mốc dưới đây là mục tiêu, chưa xác nhận đạt.

| Mốc | Mục tiêu | Bằng chứng cần có | Thời điểm đề xuất |
|---|---|---|---|
| M1 | CPU/GPU backend hoạt động | Smoke-test CPU/CUDA, xác nhận GPU execution và cấu hình môi trường | Cuối tuần 1 |
| M2 | End-to-end job pipeline hoạt động | Workload nhỏ đi từ generator đến log kết quả; job được đối soát | Cuối tuần 2 |
| M3 | Các scheduler cơ bản hoạt động | CPU-only, GPU-only, Round Robin chạy cùng manifest, có metrics | Cuối tuần 3 |
| M4 | Resource-aware hoạt động | Quyết định dựa trên profiling/snapshot; có kiểm tra lỗi và shutdown | Cuối tuần 4 |
| M5 | Benchmark hoàn tất | Đủ chiến lược/mức tải, tối thiểu ba lần mỗi cấu hình, đủ config/log | Cuối tuần 5 |
| M6 | Report/demo hoàn tất | Báo cáo, biểu đồ, hướng dẫn chạy lại và demo | Cuối tuần 6 |

## 6. 6-Week Plan

A và B là placeholder cho đến khi xác định tên thành viên. Đây là phân công đề xuất, không phải tiến độ đã thực hiện.

| Week | Member A responsibilities | Member B responsibilities | Deliverable |
|---|---|---|---|
| 1 | Chốt phạm vi; thiết kế Job và interface | Setup, smoke-test; chọn model/input | M1; interface thống nhất và model/input ban đầu |
| 2 | Queue, vòng đời job; tích hợp CPU-only/GPU-only | Worker và log cơ bản | M2: workload nhỏ chạy trọn pipeline |
| 3 | Generator/replay, Round Robin | Monitor, metrics, profiling | M3: ba scheduler cơ bản có số liệu |
| 4 | Resource-aware, xử lý lỗi và shutdown | Hỗ trợ tích hợp; kiểm tra backend/số liệu | M4: bốn scheduler hoạt động ổn định |
| 5 | Kiểm tra điều phối; viết phần thiết kế | Benchmark và tổng hợp kết quả | M5: dữ liệu so sánh đủ mức tải |
| 6 | Hoàn thiện báo cáo, hướng dẫn và demo | Biểu đồ, phân tích và kiểm tra chạy lại | M6: report/demo hoàn chỉnh |

Cuối mỗi tuần chạy demo theo deliverable. Nếu chưa đạt mốc, cập nhật kế hoạch theo nguyên nhân trước khi bổ sung tính năng mở rộng.

## 7. Work Breakdown

> Detailed task status, owner, priority, branch, commit/PR and work logs are maintained in the shared Google Sheets project tracker.

PLAN giữ nội dung công việc, dependency và tiêu chí bàn giao; không dùng làm task tracker hằng ngày. Link tracker chưa được cung cấp trong tài liệu nguồn.

| Task | Công việc | Phụ thuộc | Deliverable / tiêu chí hoàn thành |
|---|---|---|---|
| T01 | Chốt phạm vi, phần cứng và tiêu chí đánh giá | — | Thống nhất MVP và máy benchmark |
| T02 | Setup WSL/CUDA/ONNX Runtime; smoke-test CPU/CUDA Execution Provider | T01 | Smoke-test model chạy trên hai backend; xác nhận CUDA execution; lưu môi trường |
| T03 | Chọn hai benchmark models và chuẩn hóa input | T02 | Có model, input mẫu và preprocessing dùng chung |
| T04 | Thiết kế interface giữa các module | T01 | Thống nhất Job, sự kiện kết quả, worker/scheduler interface |
| T05 | Queue và vòng đời job | T04 | Tiếp nhận/chuyển queue, theo dõi bằng job ID |
| T06 | CPU/GPU workers | T03, T04 | Load model một lần, chạy job, trả kết quả/lỗi |
| T07 | Tích hợp CPU-only và GPU-only | T05, T06 | Chạy trọn pipeline trên từng thiết bị |
| T08 | Resource Monitor | T02, T04 | Snapshot và log tài nguyên; ghi giới hạn monitoring |
| T09 | Workload generator và replay | T04 | Low/medium/high/burst; replay cùng manifest |
| T10 | Metrics Collector | T04, T07 | CSV mỗi job và metrics tổng hợp |
| T11 | Profiling | T06 | Thời gian xử lý và bộ nhớ theo model–device |
| T12 | Round Robin | T07 | Luân phiên gán thiết bị đúng quy tắc |
| T13 | Resource-aware | T08, T11, T12 | Chọn thiết bị bằng chi phí dự kiến; log quyết định |
| T14 | Xử lý lỗi, synchronization và shutdown | T07, T10 | Kiểm tra không mất/trùng job, đóng worker và flush log |
| T15 | Benchmark bốn scheduler | T09, T10, T13, T14 | Cùng manifest/cấu hình; đủ lần lặp |
| T16 | Phân tích và biểu đồ | T15 | Bảng so sánh, độ biến động và giải thích kết quả |
| T17 | Báo cáo và demo | T16 | Report, hướng dẫn chạy lại và demo |
| T18 | Kiểm định độ ổn định phần cứng | T15–T17 | 5 repeats, NVML 100 ms, dmon, active-phase correlation và sustained GPU audit |

T02 dùng smoke-test model để xác nhận môi trường, không thay cho bước chọn hai benchmark models ở T03.

## 8. Benchmark Plan

### Workload và kiểm soát điều kiện

- Mixed workload có ít nhất hai model; ghi tỉ lệ trộn trong config.
- Sinh trước manifest gồm job ID, model, input và arrival time tương đối; replay cùng manifest cho mọi scheduler.
- Arrival schedule độc lập với tốc độ hoàn thành để quan sát tích tụ queue.
- Chọn tốc độ low/medium/high dựa trên profiling; burst có số job mỗi đợt và khoảng cách rõ ràng.
- Giữ cùng hardware, software, model, input, preprocessing, CPU thread settings và batch size. Nếu chọn batch size 1, áp dụng cho tất cả scheduler.

### Quy trình

1. Lưu hardware/software configuration, model, input shape, workload và seed.
2. Load model, warm-up; chỉ bắt đầu đo khi worker sẵn sàng.
3. Chạy bốn scheduler với cùng manifest.
4. Chạy tối thiểu ba lần mỗi cấu hình; thay đổi thứ tự scheduler giữa các lần.
5. Lưu riêng config, job/resource logs và summary của từng lần, không ghi đè.
6. Đối soát job và báo cáo độ biến động giữa các lần chạy.

Không tính model loading/CUDA initialization/warm-up vào latency thông thường. GPU finish time phải phản ánh kết quả sẵn sàng, không chỉ thời gian gửi lệnh bất đồng bộ. Dùng đồng hồ monotonic cho khoảng thời gian.

### Định nghĩa metrics

| Metric | Quy ước |
|---|---|
| Dispatch waiting time | `dispatch_time − arrival_time` |
| Device queue waiting time | `start_time − dispatch_time` |
| Total queue waiting time | `start_time − arrival_time` |
| Execution time | `finish_time − start_time`; ghi rõ phạm vi preprocessing/transfer/postprocessing |
| End-to-end latency | `finish_time − arrival_time` |
| P50/P95/P99 latency | Phân vị latency của job thành công; báo cáo failure rate riêng |
| Throughput | Số job thành công / thời gian từ arrival đầu tiên đến khi toàn bộ job đạt trạng thái kết thúc |
| CPU/GPU job distribution | Số job gán và số job thành công theo thiết bị |
| Resource usage | CPU load, RAM/VRAM và metrics khả dụng; thống kê trung bình/đỉnh, ghi missing metrics |
| Scheduler overhead | Thời gian lấy thông tin, tính quyết định và chuyển job sang device queue |
| Failure rate | Số job thất bại / số job được tiếp nhận |

Resource-aware không bắt buộc tốt nhất. Phân tích ảnh hưởng của chi phí transfer, tốc độ CPU/GPU, mức tải và sai số ước lượng. Báo cáo cần trả lời khi nào GPU queue nghẽn, CPU được tận dụng ra sao, chiến lược nào cải thiện latency/throughput và kết quả có nhất quán giữa các lần chạy không.

Nếu mở rộng deadline, định nghĩa hạn hoàn thành cho từng job; báo cáo job muộn và job thất bại/chưa hoàn thành riêng.

## 9. Acceptance Criteria

- [x] Ít nhất hai model chạy thực tế trên cả CPU và GPU — bằng chứng T06_report.md, 2026-10-18.
- [x] Có CPU-only, GPU-only, Round Robin và Resource-aware.
- [x] Có low, medium, high và burst workload.
- [x] Replay cùng manifest cho các scheduler.
- [x] Job có ID duy nhất và được theo dõi đến trạng thái kết thúc.
- [x] Khi chạy bình thường, `accepted_jobs = completed_jobs + failed_jobs`.
- [x] Mỗi accepted job có đúng một kết quả cuối; không xử lý trùng trong các kịch bản kiểm tra.
- [x] Có kiểm tra input lỗi, worker lỗi và dừng khi queue còn job.
- [x] Dừng bình thường xử lý hết job, đóng worker và ghi đầy đủ log.
- [x] Có latency, throughput, waiting time, resource metrics khả dụng và scheduler overhead; ghi giới hạn monitoring, không bắt buộc GPU utilization % trong WSL.
- [x] Tối thiểu ba lần chạy mỗi cấu hình benchmark, có config/seed/log để chạy lại.
- [x] Report nêu điều kiện hiệu quả, trường hợp kém hiệu quả và giới hạn thử nghiệm.

Bằng chứng nghiệm thu kỹ thuật 12/11/2026: 48/48 benchmark pass, 2.304 Job,
9.216 lifecycle events hợp lệ, 3 repeats/cấu hình và T17 demo 12/12 Job.
Xem reports/20261112_T15_T16_T17_ACCEPTANCE.md. Nghiệm thu của giảng viên
và kiểm định đa thiết bị/độ tin cậy thống kê cao vẫn nằm ngoài phạm vi này.

Chỉ đánh dấu hoàn thành khi có bằng chứng tương ứng. Kết quả ban đầu trên laptop/PC CPU + NVIDIA GPU chưa đại diện cho toàn bộ nền tảng Edge AI.

## 10. Risks and Mitigation

| Rủi ro | Biện pháp xử lý |
|---|---|
| CUDA/ONNX compatibility | Kiểm tra compatibility chính thức khi setup; smoke-test trước tích hợp; ghi phiên bản thực tế |
| WSL GPU monitoring limitation | Đánh dấu metric unavailable, ghi giới hạn; không lấy GPU utilization % làm điều kiện nghiệm thu |
| GPU fallback sang CPU | Xác nhận provider và bằng chứng CUDA execution; không coi chỉ có provider trong danh sách là đủ |
| Model quá nhẹ | Profiling và chọn hai model có chi phí khác nhau, đo transfer/scheduler overhead |
| Workload quá thấp, không tạo queue | Chọn tốc độ đến theo năng lực đo được; thêm high/burst workload |
| Oversubscription CPU threads | Giới hạn CPU inference threads; ghi và cố định cấu hình trong benchmark |
| Benchmark không reproducible | Replay manifest, giữ môi trường/input, lưu seed/config và lặp tối thiểu ba lần |

## 11. Future Work

### T18 — Hardware stability audit (completed 2026-11-12)

- [x] 80 runs: 4 schedulers × 4 workloads × 5 repeats.
- [x] 3,840 jobs and 15,360 lifecycle events audited.
- [x] NVML 100 ms / dmon 1 s; active-phase telemetry aligned to workload/drain.
- [x] Sustained GPU-only ResNet50 audit: 2,000-job initial run and corrected 5,000-job retest.
- [x] Use NVML current clock-event API; cross-check Windows host current-event flags.
- [x] Confirm intermittent SW Power Cap 0x4; no SW/HW thermal slowdown in corrected host samples.
- [x] Fix Metrics Collector batch flushing and queue capacity; pass 20,000-event stress run with zero drops.
- Report: reports/20261112_T18_HARDWARE_AUDIT.md.

### T19 — GPU pipeline diagnostics and event reliability (partial acceptance 2026-11-12)

- [x] Measure image decode/resize/normalize, CPU-I/O ONNX session.run, GPU-resident I/O Binding and end-to-end backend.infer separately (3 × 100 per model).
- [x] Corrected GPU-only 5,000-Job stress: 20,000/20,000 events, 0 drops; independent raw-log audit PASS.
- [x] Cross-check intermittent SW Power Cap with Windows host and modern WSL NVML API; note cumulative counter ambiguity.
- [x] Run full GPU-enabled regression: 152/152 PASS.
- [ ] Measure exact GPU kernel gaps, CPU scheduler decision and per-job queue stage timing under multiple distinct input images.
- [x] Compare one vs two GPU workers in a separate controlled experiment with distinct session ownership; see T21 GPU worker pool paired audit.
- Report: reports/20261112_T19_DIAGNOSTICS_AND_LOGGING.md.

### T20 — Multi-image benchmark and preprocessing-cache investigation (completed pilot 2026-11-12)

- [x] Prepare 24 attributed Oxford-IIIT Pet test images across 24 distinct breed labels; verify SHA-256 and image dimensions.
- [x] Run 4 policies × 4 arrival patterns × 3 repeats = 48 trials, 1,152 Jobs, each trial using all 24 images.
- [x] Independently audit 48 raw runs, 1,152 job records and 4,608 lifecycle events; zero failures.
- [x] Paired comparison: Resource-aware lower P95 than Round-robin in 10/12 repeats; not a universal win at every workload.
- [x] A/B bounded preprocessed-tensor cache for reuse (75% hits) and unique-image stream (0 hits); no production cache change.
- [x] Add deterministic manifest/cache tests and preserve dataset/license metadata; dataset sample ignored by local Git exclude.
- [x] Full regression: 159/159 tests; pip check, compileall and diff check PASS.
- Report: reports/20261112_T20_MULTI_IMAGE_AND_CACHE.md.
- Raw benchmark: logs/benchmark_t20/20261112T164641Z_5235d8aa/.

### T21 — Remaining performance and deployment validation

- [x] Inventory profiling prerequisites: current ONNX Runtime 1.23.2 Release wheel exposes TensorRT/CUDA/CPU providers, but no CUPTI library, Nsight Systems, Nsight Compute or nvcc was found in WSL.
- [x] Prepare a local-only Caltech-101 sample (24 images/24 categories) and run 48/48 trials; independently audit 1,152 Jobs and 4,608 lifecycle events. The source license caveat remains unresolved; do not redistribute.
- [x] Full regression after the dataset-agnostic runner change: 159/159 tests; pip check, compileall and diff check PASS.
- [ ] Confirm original image rights before any redistribution or publication of the Caltech-101 sample.
- [ ] Add a third scene-level image dataset with clearly documented image licenses.
- [ ] Profile CPU scheduler decision, per-job queue stages and CUDA kernel timeline with CUPTI and a compatible ONNX Runtime build enabled for CUDA profiling.
- Report: reports/20261112_T21_CALTECH101_MULTI_IMAGE.md.
- Raw benchmark: logs/benchmark_t21/20261112T171825Z_f3dea032/.
- [x] Isolated ResNet50 probe with one vs two independent GPU sessions: 5 repeats; 1.49× median throughput, but +36.9% per-Job P95 and +272 MiB VRAM.
- [x] Implement optional Controller GPU backend pool with distinct session ownership, shared GPU queue, per-worker health aggregation and graceful shutdown; default remains one worker.
- [x] Add failure-injection test proving one GPU worker can fail while its sibling continues processing.
- [x] Validate integrated 2-session CUDA execution and both models' CUDA traces on RTX 5060 Laptop GPU.
- [x] Paired end-to-end comparison: 3 repeats each on a 48-Job arrival-paced workload and a 96-Job/24-image saturated batch.
- [x] Independently audit six batch runs, 576 Jobs and 2,304 lifecycle events; all reconciled with zero failures.
- [x] Full regression with real GPU integration enabled: 180/180 tests; pip check, compileall and diff check PASS.
- [x] Add per-worker WorkerState/ResourceSnapshot telemetry with independent state freshness and immutable pool snapshots.
- [x] Implement capacity-aware Resource-aware ETA using healthy worker slots and least-loaded queue assignment.
- [x] Fail safe when per-worker telemetry is absent or ambiguous; do not invent idle GPU capacity.
- [x] Paired Resource-aware test: 3 repeats per worker count on the same 96-Job/24-image manifest; 25.1% higher throughput and 20.9% lower total P95 with two GPU workers, with execution-P95 and VRAM trade-offs.
- [x] Independently audit six Resource-aware runs, 576 Jobs, 576 scheduler decisions and 2,304 lifecycle events; zero failures and all decisions matched actual device assignments.
- [x] Add bounded producer backpressure (250 ms default) without holding the collector state lock; preserve ordered records and fail explicitly on sustained overflow.
- [x] Make flush barriers and close fsync both event JSONL and job CSV; surface disk-sync errors and stop the writer cleanly.
- [x] Stress 9,000 Jobs / 36,000 lifecycle events (beyond the 32,768 queue capacity): 36,000 events and 9,000 CSV rows persisted, zero drops.
- [x] Add tests for fsync success/failure, bounded overflow, and burst logging beyond queue capacity.
- Report: reports/20261113_T21_GPU_WORKER_POOL.md.
- Batch manifest: logs/workloads/t21_caltech101_batch96.json.
- GPU-only audit: logs/pipeline_t21_gpu_pool_batch96/paired_audit.json.
- Resource-aware audit: logs/pipeline_t21_resource_aware_pool_ab/paired_audit.json.
- Raw: logs/pipeline_t21_gpu_pool_batch96/ and logs/pipeline_t21_resource_aware_pool_ab/.
- [x] Reassess preprocessing cache against measured duplicate-image rates in T20; keep it disabled by default for unique live frames.
- [x] Complete the dynamic-batching branch through T32; TensorRT and Jetson remain separately scoped future work.

### T22 — Dynamic batching pilot

- [x] Confirm both existing ONNX models expose a dynamic batch dimension.
- [x] Add an isolated same-model OnnxBackend.infer_batch() path; preserve the single-Job Controller path and default batch size 1.
- [x] Validate output splitting, shape and invalid batch rejection with unit tests.
- [x] GPU pilot on RTX 5060 Laptop GPU, ONNX Runtime 1.23.2, 24 local Caltech-101 images; batch sizes 1/2/4/8/16/24, 3 repeats × 20 timed calls.
- [x] GPU throughput pilot: batch 24 reached 2.11× MobileNetV2 and 2.05× ResNet50 images/s versus batch 1; output max absolute difference <= 3.44e-5.
- [x] CPU MobileNetV2 pilot through batch 24; CPU ResNet50 pilot only batch 1 and 2 (larger batch trial stopped; incomplete).
- [x] Full regression at T22 pilot checkpoint: 182/182 tests; pip check, compileall and git diff --check PASS.
- [x] Handoff integration, bounded collection and per-Job lifecycle accounting to T23.
- Report: reports/20261113_T22_DYNAMIC_BATCHING_PILOT.md.
- Raw partial benchmark: logs/benchmark_t22_batch_pilot_partial.json.

### T23 — Bounded GPU batching

- [x] Add ModelBatchQueue to collect same-model GPU Jobs while keeping other models available to sibling workers.
- [x] Add maximum batch size and collection deadline; partial collections execute on the single-item path.
- [x] Preserve per-Job STARTED/terminal events, output/error isolation and unfinished-task reconciliation.
- [x] Record effective batch size and batch collection wait in jobs.csv and summary metrics.
- [x] Add dedicated singleton and configured-batch ONNX Runtime sessions per model to avoid dynamic-shape switching costs.
- [x] Add CLI flags; default batch size remains 1.
- [x] Verify CUDA compute traces for both singleton and dedicated batch sessions.
- [x] End-to-end GPU pilot: low 12 Jobs, medium 48, burst 48 and saturated 192; all Jobs reconciled with zero failures.
- [x] Full regression with real GPU integration: 197/197 tests; pip check, compileall and git diff --check PASS.
- [x] Repeat each load profile three times for baseline and batch-8; aggregate throughput/P95 medians and record run ranges.
- [ ] Extend to five repeats and calculate formal confidence intervals.
- [x] Compare batch sizes 4/8/16 on saturated 192-Job workload for three repeats.
- [x] Extend batch-1/batch-8 comparisons across Low/Medium/High/Burst/Saturated and tune collection wait through T25-T32; broader batch-size sweeps remain future work.
- [x] Evaluate 2 GPU workers plus batch-8 on burst and saturated loads for three repeats; measure throughput, P95, execution P95 and VRAM.
- [x] Test two GPU workers on Medium/Burst/Saturated with 1/2/4 preprocessing threads per worker in T24.
- [ ] Extend two-worker batching to Low and run sustained thermal/power tests.
- [ ] Run sustained thermal/power tests and validate on Jetson/Edge hardware.
- Report: reports/20261113_T23_BOUNDED_GPU_BATCHING.md.
- Workloads: logs/workloads/t23_low_12.json, t23_medium_48.json, t23_mixed_burst_48.json, t23_saturated_192.json.
- Raw runs: logs/t23_low_*, logs/t23_medium_*, logs/t23_burst_*, logs/t23_saturated_*.
- Three-repeat aggregate: logs/t23_repeats/aggregate_metrics.json and per_run_metrics.csv.
- Two-worker batch-8 high-load aggregate: logs/t23_repeats/workers2_batch8_highload_aggregate.json and workers2_batch8_highload_per_run.csv.
- Batch-size saturated sweep: logs/t23_repeats/batch_size_saturated_aggregate.json and batch_size_saturated_per_run.csv.

### T24 — Parallel preprocessing and I/O Binding

- [x] Measure I/O Binding CPU-input/CPU-output against session.run for MobileNetV2 and ResNet50; keep as microbenchmark only.
- [x] Benchmark sequential preprocessing and persistent thread pools with 2/4/8 workers.
- [x] Add optional persistent GPU-backend preprocessing executor; default remains one worker.
- [x] Add CLI validation; resource-aware batching remains disabled until service profiles include batch configuration.
- [x] End-to-end saturated GPU workload with batch-8 and preprocess-workers=4: 3/3 repeats, 192/192 completed each. Medium and burst also completed 3/3 repeats each.
- [x] Throughput improved 23.1% on saturated, 37.6% on medium and 41.3% on burst versus batch-8/preprocess-1 with one GPU worker; peak VRAM effectively unchanged.
- [x] Full regression with real GPU integration: 199/199 tests; pip check, compileall and git diff --check PASS.
- [x] Repeat preprocessing-worker comparison on medium and burst workloads for three repeats each.
- [x] Test two GPU workers with 1/2/4 preprocessing threads per worker on medium/burst/saturated workloads; identify oversubscription.
- [ ] Evaluate I/O Binding with GPU-resident preprocessing and include H2D transfer costs.
- [ ] Measure sustained CPU/GPU power, temperature and Jetson/Edge behavior.
- Report: reports/20261113_T24_PREPROCESSING_AND_IO_BINDING.md.
- Aggregate: logs/t24_repeats/saturated_preprocess_workers_aggregate.json and saturated_preprocess_workers_per_run.csv.
- Worker/preprocessing matrix: logs/t24_repeats/gpu_workers_preprocess_matrix_aggregate.json and gpu_workers_preprocess_matrix_per_run.csv.

### T25 — Batch collection wait tuning

- [x] Allow zero-millisecond batch wait as an explicit no-collection-wait mode.
- [x] Sweep 0/1/2/4 ms on low, medium, burst and saturated workloads; identical manifests, three repeats each (48 total runs).
- [x] Compare throughput, P50/P95 latency, actual batch-size distribution and collection wait.
- [x] Set the default collection wait to 1 ms as the best overall compromise; retain 0 and 4 ms as explicit workload-specific options.
- [x] Integrate batching into Resource-aware scheduling after calibration; T29-T32 complete this design and paired benchmark validation.
- Report: reports/20261113_T25_BATCH_WAIT_TUNING.md.
- Aggregate: logs/t25_repeats/batch_wait_sweep_aggregate.json and batch_wait_sweep_per_run.csv.

### T26 — Staggered multi-model arrival and batch wait

- [x] Create alternating MobileNetV2/ResNet50 arrival manifests at 0.5/2/5 ms intervals.
- [x] Sweep 0/1/2/4 ms batch wait, five repeats per combination (60 valid GPU runs).
- [x] Capture throughput, per-Job P50/P95 latency, collection wait and actual batch-size distribution.
- [x] Validate 2,880/2,880 Jobs completed with zero failures or unfinished work.
- [x] Retain 1 ms as the fixed-wait default; do not claim a universal optimum. T32 later adds adaptive wait as an opt-in policy, not a new default.
- [x] Extend alternating multi-model arrival tests to homogeneous single-model arrivals in T27.
- [ ] Replay a recorded arrival trace from the target application.
- Report: reports/20261113_T26_STAGGERED_ARRIVAL_BATCH_WAIT.md.
- Aggregate: logs/t26_repeats/staggered_arrival_aggregate.json and staggered_arrival_per_run.csv.

### T27 — Homogeneous per-model arrivals

- [x] Isolate MobileNetV2 and ResNet50 queues with 0.5/2/5 ms same-model arrival intervals.
- [x] Sweep 0/1/4 ms for all intervals and 2 ms additionally at 0.5 ms; extend 0.5 ms cases to five repeats.
- [x] Validate 76/76 GPU runs and 1,824/1,824 completed Jobs.
- [x] Confirm 4 ms can fill batch-8 for 0.5 ms homogeneous traffic, but not for 2/5 ms traffic.
- [x] Add per-model queue-depth and oldest-job-age telemetry in T28.
- [x] Implement and evaluate an opt-in adaptive wait using per-model arrival, queue age/depth and latency budget on controlled replay in T32.
- [ ] Validate adaptive wait against a recorded target-application trace before enabling it by default or in production.
- [ ] Evaluate batch sizes 2/4/8 for slower per-model arrival rates.
- Report: reports/20261113_T27_HOMOGENEOUS_MODEL_ARRIVALS.md.
- Aggregate: logs/t27_repeats/homogeneous_aggregate.json and homogeneous_per_run.csv.

### T28 — Per-model GPU queue telemetry

- [x] Add per-model GPU queue depth and oldest queued-job age (from GPU dispatch time).
- [x] Expose immutable stats through ResourceMonitor and log model_queue_stats_json.
- [x] Add live display output and validation for invalid/missing telemetry.
- [x] Unit tests for grouping, age, running-job exclusion and serialization.
- [x] Real GPU saturated smoke: 192/192 Jobs PASS; 362 resource samples, nonzero per-model queue depth observed.
- [x] Full repository test suite: 203/203 PASS.
- [x] Collect repeated queue telemetry across controlled Low/Medium/High/Burst/Saturated profiles in T30-T32.
- [ ] Replay a real target-application trace.
- [x] Design the per-model adaptive wait after correlating arrival-rate EMA, queue depth, first-Job age and remaining wait budget in T32; keep it opt-in pending real-trace validation.
- Report: reports/20261113_T28_PER_MODEL_QUEUE_TELEMETRY.md.
- Smoke run: logs/t28_model_queue_smoke/20261113T064754Z_43a07f6f/.

### T29 — Batch-aware Resource-aware Scheduler integration (completed; performance audited in T30–T32)

- [x] Build a calibrated GPU batch service-time profile from the five repeated T27 homogeneous runs per model.
- [x] Integrate measured batch execution time, partial collection wait, in-progress collection state and running-batch remaining time into ResourceAwareScheduler.
- [x] Connect T28 per-model queue depth/oldest-age telemetry and pending incoming Jobs to scheduler decision logs.
- [x] Add CLI validation for the batch profile, runtime packages, precision, GPU identity, GPU worker count, preprocessing worker count and batch size.
- [x] Add focused T29 tests for profile validation, full/partial batch ETA, pending arrivals, worker collection/running state, queue telemetry and CLI configuration.
- [x] Real-GPU smoke tests: 48/48 and 192/192 Jobs reconciled, zero failures.
- [x] Full repository regression: 219 tests run, 216 passed and 3 optional tests skipped; compileall, pip check and git diff --check PASS.
- [x] Preliminary one-run saturated comparisons across GPU-only, Round Robin and Resource-aware batch-1/batch-8.
- [x] Complete repeated paired benchmark across low, medium, high, burst and saturated workloads; see T30/T31 audited results.
- [x] Analyze the gap against GPU-only batch-8 and evaluate an adaptive wait policy; see T30/T31 comparisons and T32 acceptance report.
- Report: reports/20261113_BATCH_AWARE_INTEGRATION.md.
- Batch calibration: logs/profiles/t27_batch_service_profile.json.
- Focused tests: tests/test_t29_batch_aware.py.

### T30 — Paired batch-aware scheduler benchmark (completed)

- [x] Create a reproducible runner with seven configurations: CPU-only, GPU-only batch-1/8, Round Robin batch-1/8 and Resource-aware batch-1/8.
- [x] Generate fixed manifests for low, medium, high, burst and saturated workloads; all scheduler variants share identical manifests within each workload/repeat.
- [x] Lock singleton and batch calibration profile hashes, ONNX Runtime packages, precision, one GPU worker, four preprocessing workers for batch-8 and 1 ms batch wait.
- [x] Smoke test all seven configurations on the saturated 192-Job workload: 7/7 valid runs.
- [x] Validate per-Job batch-size distribution, resource telemetry, full Job lifecycle and one-to-one Resource-aware decision/device assignment.
- [x] Complete 105 paired runs (7 configurations × 5 workload classes × 3 repeats): 105/105 PASS.
- [x] Audit all run indexes, manifest hashes, failures, logger drops, queue telemetry and resource samples: 8,064 Jobs reconciled; 12,296 resource samples; zero dropped samples; zero audit errors.
- [x] Produce run-level medians/ranges and paired comparisons for P50/P95/P99, throughput, queue wait, scheduler overhead, VRAM and batch formation.
- [x] Extend selected critical workload/configuration pairs to five repeats in T31; extend High further for variance analysis.
- [x] Decide batch-size policy from repeated results: do not force B8 at low/medium arrival rates; retain calibrated batching for sufficiently dense workloads and evaluate adaptive collection wait in T32.
- Runner: scripts/t30_batch_aware_benchmark.py.
- Smoke: logs/t30_smoke_all/20261113T155721Z_7523a921/.
- Active benchmark: logs/t30_benchmark/20261113T155927Z_3768d654/.

### T31 — Critical-workload repeat extension and variance audit (completed)

- [x] Complete 90/90 paired runs across Low, Medium, High, Burst and Saturated workloads with six fixed-batch configurations and three repeats.
- [x] Independently audit 6,912 Jobs, 2,304 Resource-aware decisions and 10,805 resource samples; zero dropped samples and zero audit errors.
- [x] Extend High, Burst and Saturated comparisons to five repeats before deciding whether a queue-aware adaptive wait policy is justified.
- [x] Preserve exact paired manifests and report replay jitter separately from scheduler effects.
- Main run: `logs/t31_benchmark/20261113T164226Z_90d9f85a/`.
- Critical five-repeat evidence: `logs/t31_benchmark/20261113T164226Z_90d9f85a/critical_five_repeat/`.
- Report: `logs/t31_benchmark/20261113T164226Z_90d9f85a/report.md`.

### T32 — Queue-aware adaptive batching (completed)

- [x] Implement thread-safe per-model inter-arrival EMA using replay manifest offsets or live monotonic arrivals.
- [x] Add opt-in adaptive wait policy using same-model queue depth, predicted fill time and first-Job age; retain fixed-wait behavior as the default.
- [x] Preserve calibrated batch shapes 1 and 4 only; log policy decisions and actual collection wait.
- [x] Pass the full repository regression suite: 239/239 tests; compileall, pip check and git diff --check PASS.
- [x] Complete 75/75 real-GPU benchmark trials across five workload classes, three schedulers and five repeats per configuration.
- [x] Audit 5,760 Jobs, 1,920 Resource-aware decisions, 10,526 resource samples and 1,956 adaptive-wait decisions; zero dropped samples and zero audit errors.
- [x] Compare adaptive B4 against fixed-wait B4 using matching manifest hashes. Median paired P95 improved in all 15 scheduler/workload comparisons; throughput medians did not materially regress. Low/Medium have three paired baseline repeats; High/Burst/Saturated have five. No formal statistical significance is claimed.
- [x] Keep adaptive wait opt-in and bounded by the calibrated 1 ms maximum; do not claim hard real-time behavior or cross-device portability.
- Report: `reports/20261114_T32_ADAPTIVE_BATCHING_ACCEPTANCE.md`.
- Benchmark evidence: `logs/t32_adaptive/20261113T182223Z_c9521162/` and `logs/t32_low_medium/20261113T190138Z_aa114a2f/`.

### T33 — Final integrated acceptance, course report and demo (technical draft complete)

- [x] Run one clean end-to-end demonstration using the final two-model CPU/GPU pipeline and a reproducible mixed workload: 48/48 Jobs completed, 0 failed, all logs retained.
- [x] Consolidate architecture, design rationale, implementation, benchmark methodology, T15–T32 evidence, comparisons, limitations and reproducibility commands into a complete first Markdown course-report draft. Final cover/rubric formatting remains a submission step.
- [x] Refresh README with T29–T33 results, the final demo artifact and exact reproduction command; T32 tables are based on audited runs only.
- [x] Re-run the complete regression and artifact audits after code/demo changes: 239/239 tests PASS, T30/T31/T32 audits PASS, final demo reconciled; compileall, pip check and git diff --check PASS. No files staged, committed, pushed or merged.
- [x] Freeze feature scope after technical acceptance; DRL, TensorRT, Jetson and additional scheduling policies remain future work unless explicitly required by the course.

### Other future work

- Deadline-aware scheduling.
- Priority scheduling.
- Adaptive multi-threshold batching after T23 repeated-trial acceptance.
- TensorRT backend.
- Memory-aware scheduling.
- Power-aware scheduling.
- Jetson deployment.
- CPU/GPU/NPU extension.
- Nhiều CPU workers và CPU affinity nếu còn thời gian.

Các mục này không mở rộng tiêu chí nghiệm thu MVP và chỉ triển khai sau khi phạm vi bắt buộc hoàn tất.
