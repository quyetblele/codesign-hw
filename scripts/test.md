# Bộ lệnh Benchmark & Kiểm tra Hệ thống trên Jetson Nano

Tài liệu tập hợp bộ lệnh 1 dòng (không xuống dòng bằng `\`) chạy trực tiếp trên **Jetson Nano** (4x Cortex-A57, 128-core Maxwell, 4 GB RAM dùng chung, JetPack 4, Python 3.8, `onnxruntime-gpu==1.10.0`) cho repo `edge-ai-scheduler`.

> **Lưu ý quan trọng trên Jetson Nano:**
> - Lưu log trên đĩa tại `logs/jetson_nano/$RUN_TAG` (không dùng `/tmp` nếu là `tmpfs` ăn vào 4 GB RAM).
> - Không dùng `--require-gpu-metrics` (Tegra unified memory trả `None` kèm lý do `tegra_unified_memory`).
> - Không bật `--cuda-tf32` (`onnxruntime-gpu==1.10.0` không hỗ trợ; backend yêu cầu ORT ≥ 1.18).

---

## Chuẩn bị chung (chạy 1 lần đầu phiên)

Khởi tạo biến môi trường và thư mục tách biệt cho từng nhóm kết quả:

```bash
export REPO_ROOT="$PWD" && export PY="$REPO_ROOT/.venv/bin/python" && export PYTHONPATH="$REPO_ROOT/src" && export RUN_TAG="nano_$(date -u +%Y%m%dT%H%M%SZ)" && export OUT_BASE="$REPO_ROOT/logs/jetson_nano/$RUN_TAG" && mkdir -p "$OUT_BASE"/{01_stages,02_memory,03_policies,04_control_plane,05_env}
```

Kiểm tra phiên bản ONNX Runtime và provider khả dụng:

```bash
"$PY" -c "import onnxruntime as o, numpy, PIL; print('ORT:', o.__version__, o.get_available_providers(), 'NumPy:', numpy.__version__)" | tee "$OUT_BASE/05_env/runtime_check.txt"
```

---

## 1. Phân rã thời gian từng giai đoạn (`t19_stage_breakdown.py` + T11 + `jobs.csv`)

### Mục đích
Tách bạch chi phí tiền xử lý ảnh CPU (`decode_resize_normalize`), copy/khởi tạo tensor GPU (`create_gpu_ortvalue_from_cpu`), suy luận ONNX Runtime 1.10.0 (`session_run_cpu_io` vs `session_run_gpu_resident`), suy luận CPU thuần (T11), và tranh chấp CPU + chi phí điều phối/hàng đợi khi chạy đồng thời.

### Lệnh chạy

- **1a. Phân rã giai đoạn GPU:**
```bash
PYTHONPATH="$REPO_ROOT/src" "$PY" scripts/t19_stage_breakdown.py --models mobilenetv2 resnet50 --input inputs/test.jpg --warmup 5 --runs 50 --repeats 3 --output-dir "$OUT_BASE/01_stages/t19_gpu" | tee "$OUT_BASE/01_stages/t19_gpu.log"
```

- **1b. Profiling cô lập CPU vs GPU (T11, đồng thời tạo `profile.json` cho mục 3):**
```bash
PYTHONPATH="$REPO_ROOT/src" "$PY" -m edge_scheduler.inference.profiling --device both --models mobilenetv2 resnet50 --warmup 5 --runs 30 --repeats 3 --threads 2 --interval 0.2 --trial-timeout 600 --output-dir "$OUT_BASE/01_stages/t11_profile" | tee "$OUT_BASE/01_stages/t11_profile.log"
```

- **Lưu đường dẫn `T11_PROFILE`:**
```bash
export T11_PROFILE=$(ls -1dt "$OUT_BASE"/01_stages/t11_profile/*/profile.json | head -n 1) && echo "T11_PROFILE=$T11_PROFILE"
```

- **1c. (Tùy chọn) Xác minh CUDA chạy kernel thật (không dùng profile này để calibrate):**
```bash
PYTHONPATH="$REPO_ROOT/src" "$PY" -m edge_scheduler.inference.profiling --device gpu --models mobilenetv2 resnet50 --warmup 2 --runs 5 --repeats 1 --verify-cuda --trial-timeout 300 --output-dir "$OUT_BASE/01_stages/t11_verify_cuda"
```

- **1d. Chạy đồng thời CPU + GPU (`round-robin`) để đo tranh chấp CPU & chi phí hàng đợi:**
```bash
PYTHONPATH="$REPO_ROOT/src" "$PY" -m edge_scheduler.main --scheduler round-robin --models mobilenetv2 resnet50 --jobs 32 --workload-pattern batch --warmup 5 --threads 2 --monitor-interval 0.2 --timeout 300 --shutdown-timeout 300 --output-dir "$OUT_BASE/01_stages/concurrent_rr"
```

### Cách kiểm tra / đọc kết quả
- Xem `$OUT_BASE/01_stages/t19_gpu/t19_*/t19_stage_breakdown.md` (và `t19_stage_breakdown.json`): so sánh `decode_resize_normalize` với `session_run_cpu_io` và `session_run_gpu_resident`.
- So sánh `execution_s` trong `$OUT_BASE/01_stages/concurrent_rr/*/jobs.csv` với `mean_ms`/`p95_ms` cô lập ở `$OUT_BASE/01_stages/t11_profile/*/profile_summary.csv` để đánh giá mức độ tranh chấp 4 core A57 và băng thông RAM.
- Đọc chi phí điều phối/hàng đợi từ các cột `scheduler_overhead_s`, `dispatch_wait_s`, `device_wait_s`, `total_wait_s` trong `jobs.csv`.

---

## 2. Mức tiêu thụ bộ nhớ thực tế dưới giới hạn 4 GB chung

### Mục đích
Đo RAM thực tế, RSS tiến trình và mức sử dụng swap qua 4 cấu hình tăng dần: 1 GPU worker / 1 model, 1 GPU worker / 2 model, 1 GPU worker / 2 model + batch session (`--gpu-batch-size 4`), và 2 GPU worker / 2 model.

### Lệnh chạy

- **Định nghĩa hàm `run_mem_case` (chạy `tegrastats` song song từng case và ghi `free -h` / `/proc/meminfo` / `dmesg` OOM):**
```bash
run_mem_case() { local NAME="$1"; shift; local CASE_DIR="$OUT_BASE/02_memory/$NAME"; mkdir -p "$CASE_DIR"; free -h > "$CASE_DIR/mem_before.txt"; grep -E 'MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree' /proc/meminfo >> "$CASE_DIR/mem_before.txt"; tegrastats --interval 500 --logfile "$CASE_DIR/tegrastats.log" & local TEGRA_PID=$!; PYTHONPATH="$REPO_ROOT/src" "$PY" -m edge_scheduler.main --scheduler gpu-only --jobs 24 --workload-pattern batch --warmup 3 --threads 2 --monitor-interval 0.2 --timeout 300 --shutdown-timeout 300 --output-dir "$CASE_DIR/pipeline" "$@" > "$CASE_DIR/stdout.log" 2> "$CASE_DIR/stderr.log"; local RC=$?; kill "$TEGRA_PID" 2>/dev/null || true; wait "$TEGRA_PID" 2>/dev/null || true; free -h > "$CASE_DIR/mem_after.txt"; echo "exit_code=$RC" > "$CASE_DIR/status.txt"; dmesg -T | grep -iE 'oom|killed process' | tail -n 5 > "$CASE_DIR/oom_check.txt" 2>/dev/null || true; echo "[$NAME] exit_code=$RC -> $CASE_DIR"; sleep 5; }
```

- **Chạy 4 cấu hình bộ nhớ (từng dòng một):**
```bash
run_mem_case "w1_mobilenetv2" --models mobilenetv2 --gpu-workers 1 --gpu-batch-size 1
```
```bash
run_mem_case "w1_both_b1" --models mobilenetv2 resnet50 --gpu-workers 1 --gpu-batch-size 1
```
```bash
run_mem_case "w1_both_b4" --models mobilenetv2 resnet50 --gpu-workers 1 --gpu-batch-size 4 --gpu-batch-wait-ms 2
```
```bash
run_mem_case "w2_both_b1" --models mobilenetv2 resnet50 --gpu-workers 2 --gpu-batch-size 1
```

- **Tổng hợp RAM/SWAP đỉnh và RSS từ log:**
```bash
"$PY" -c "import json,re,sys; from pathlib import Path; base=Path(sys.argv[1]); [print(f'{c.name:16s} {(c/\"status.txt\").read_text().strip() if (c/\"status.txt\").exists() else \"?\":12s} tegra_RAM_peak={max([int(m) for m in re.findall(r\"RAM (\d+)/\d+MB\", (c/\"tegrastats.log\").read_text())], default=None)}MB SWAP_peak={max([int(m) for m in re.findall(r\"SWAP (\d+)/\d+MB\", (c/\"tegrastats.log\").read_text())], default=None)}MB RSS_max={(json.loads(s[0].read_text()).get(\"resources\",{}).get(\"metrics\",{}).get(\"process_rss_mb\",{}).get(\"observed_max\") if (s:=list(c.glob(\"pipeline/*/summary.json\"))) else None)}MB') for c in sorted(p for p in base.iterdir() if p.is_dir())]" "$OUT_BASE/02_memory"
```

### Cách kiểm tra / đọc kết quả
- Kiểm tra `exit_code=137` và file `oom_check.txt` để phát hiện OOM killer.
- Theo dõi `SWAP_peak` và `tegra_RAM_peak`: nếu swap tăng đột biến (> 200–500 MB) chứng tỏ cấu hình bị thrashing dưới giới hạn 4 GB.

---

## 3. Độ trễ, throughput và hành vi 4 chính sách lập lịch

### Mục đích
Replay cùng một manifest workload (`low`, `medium`, `high`, `burst`) qua cả 4 chính sách `cpu-only`, `gpu-only`, `round-robin`, `resource-aware`, sau đó xuất báo cáo offline và biểu đồ PNG.

### Lệnh chạy

- **3a. Chạy ma trận 4 chính sách × 4 workload × 3 repeats (`t15_benchmark.py`):**
```bash
PYTHONPATH="$REPO_ROOT/src" "$PY" scripts/t15_benchmark.py --profile "$T11_PROFILE" --jobs 32 --repeats 3 --seed 20261130 --burst-size 8 --burst-gap 0.25 --warmup 5 --monitor-interval 0.2 --trial-timeout 300 --output-dir "$OUT_BASE/03_policies" | tee "$OUT_BASE/03_policies/t15_benchmark.log"
```

- **3b. Xuất báo cáo offline + PNG cho workload `burst` (repeat-01) của cả 4 chính sách:**
```bash
export T15_RUN=$(ls -1dt "$OUT_BASE"/03_policies/202* | head -n 1) && for POLICY in cpu-only gpu-only round-robin resource-aware; do TRIAL_RUN=$(ls -1dt "$T15_RUN"/trials/burst/repeat-01/"$POLICY"/202* | head -n 1); PYTHONPATH="$REPO_ROOT/src" "$PY" -m edge_scheduler.reporting --run "$TRIAL_RUN"; done
```

### Cách kiểm tra / đọc kết quả
- Bảng tổng hợp: `$T15_RUN/report.md`, biểu đồ `$T15_RUN/latency_p95.png` và `$T15_RUN/throughput.png`.
- Dữ liệu chi tiết từng lượt chạy: `$T15_RUN/run_index.jsonl`, và bên trong từng `$TRIAL_RUN/` gồm `jobs.csv`, `resources.csv`, `scheduler_decisions.jsonl` (riêng `resource-aware`), `report/report.md` và `report/figures/`.

---

## 4. Chi phí control plane & hàng đợi khi burst lớn trên Cortex-A57

### Mục đích
Đo thuần chi phí Python của `Controller` + `JobQueues` + `WorkerLoop` (dùng backend no-op) và chi phí `ResourceAwareScheduler.choose_device()` khi độ dài hàng đợi GPU tăng từ 10 → 1000 job.

### Lệnh chạy

```bash
PYTHONPATH="$REPO_ROOT/src" "$PY" -c "import json,statistics as st,sys,time,numpy as np; from pathlib import Path; from edge_scheduler.core.models import Device,Job; from edge_scheduler.inference.preprocess import preprocess_image; from edge_scheduler.runtime.controller import Controller; from edge_scheduler.runtime.schedulers import BatchServiceTimeProfile,ResourceAwareScheduler,RoundRobinScheduler,ServiceTimeProfile; timeit=lambda fn,n:(lambda s:{'median_us':round(st.median(s),2),'p95_us':round(sorted(s)[int(0.95*(len(s)-1))],2)})([(lambda t0:(fn(),(time.perf_counter()-t0)*1e6)[1])(time.perf_counter()) for _ in range(n)]); NB=type('NB',(),{'__init__':lambda self,d:(setattr(self,'device',d),setattr(self,'_o',np.zeros((1,1000),np.float32))) and None,'prepare':lambda self:None,'close':lambda self:None,'infer':lambda self,m,r:self._o}); cp=lambda n:(lambda c:(c.start(),(lambda t0:([c.submit(Job(f'j{i}','mobilenetv2','inputs/test.jpg')) or (i%16==0 and (c.dispatch_pending(),c.drain_events())) for i in range(n)],assert_ok:=c.wait_all(60.0),dt:=time.perf_counter()-t0,c.close(),{'jobs':n,'ok':assert_ok,'jobs_per_s':round(n/dt,1),'us_per_job':round(dt/n*1e6,2)})[-1])(time.perf_counter()))[-1])(Controller(RoundRobinScheduler(),{d:NB(d) for d in Device})); prof=ServiceTimeProfile({('mobilenetv2',Device.CPU):0.08,('mobilenetv2',Device.GPU):0.015,('resnet50',Device.CPU):0.25,('resnet50',Device.GPU):0.035}); bprof=BatchServiceTimeProfile({('mobilenetv2',4):0.04,('resnet50',4):0.10},batch_size=4,gpu_workers=1,preprocess_workers=1,cuda_tf32=False,cuda_cudnn_conv_algo_search='EXHAUSTIVE',packages={}); s1=ResourceAwareScheduler(prof); sb=ResourceAwareScheduler(prof,batch_profile=bprof,gpu_batch_size=4); ms=('mobilenetv2','resnet50'); res={'preprocess_image':timeit(lambda:preprocess_image('inputs/test.jpg'),50),'control_plane_noop':[cp(500),cp(2000)],'choose_device_scaling':[{'gpu_queue_len':q,'singleton':timeit(lambda qd={Device.CPU:tuple(Job(f'c{i}',ms[i%2],'inputs/test.jpg') for i in range(q//4)),Device.GPU:tuple(Job(f'g{i}',ms[i%2],'inputs/test.jpg') for i in range(q)),'incoming':()},cand=Job('cand','resnet50','inputs/test.jpg'):s1.choose_device(cand,qd,None),30),'batch_aware':timeit(lambda qd={Device.CPU:tuple(Job(f'c{i}',ms[i%2],'inputs/test.jpg') for i in range(q//4)),Device.GPU:tuple(Job(f'g{i}',ms[i%2],'inputs/test.jpg') for i in range(q)),'incoming':()},cand=Job('cand','resnet50','inputs/test.jpg'):sb.choose_device(cand,qd,None),15)} for q in (10,100,500,1000)]}; Path(sys.argv[1]).write_text(json.dumps(res,indent=2),encoding='utf-8'); print(json.dumps(res,indent=2))" "$OUT_BASE/04_control_plane/overhead_results.json"
```

### Cách kiểm tra / đọc kết quả
- Xem `$OUT_BASE/04_control_plane/overhead_results.json`: so sánh `control_plane_noop.us_per_job`, tốc độ tăng của `choose_device_scaling` theo `gpu_queue_len`, và đối chiếu trực tiếp với `preprocess_image.median_us` trên Cortex-A57.

---

## 5. Trạng thái nguồn, xung nhịp và nhiệt độ lúc đo (Calibration)

### Mục đích
Cố định và ghi nhận chế độ `nvpmodel` (10W/5W), `jetson_clocks`, xung nhịp CPU/GPU, nhiệt độ và công suất rail (`POM_5V_IN`) trước – trong – sau các lượt đo để đảm bảo tính nhất quán của `service-time profile`.

### Lệnh chạy

- **5a. Đặt chế độ 10W (`MAXN`), lưu backup và khóa xung nhịp trước khi đo:**
```bash
sudo nvpmodel -m 0 && sudo jetson_clocks --store "$OUT_BASE/05_env/clocks_backup.conf" && sudo jetson_clocks
```

- **5b. Định nghĩa hàm chụp trạng thái `snapshot_nano_env`:**
```bash
snapshot_nano_env() { local LABEL="$1"; local OUT="$OUT_BASE/05_env/env_${LABEL}_$(date -u +%H%M%S).txt"; { echo "=== UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ) | LABEL: $LABEL ==="; sudo nvpmodel -q 2>&1 || true; sudo jetson_clocks --show 2>&1 || true; for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq; do echo "$f: $(cat "$f" 2>/dev/null || echo n/a)"; done; echo "gpu_cur_freq: $(cat /sys/devices/57000000.gpu/devfreq/57000000.gpu/cur_freq 2>/dev/null || echo n/a)"; echo "gpu_load: $(cat /sys/devices/gpu.0/load 2>/dev/null || echo n/a)"; for z in /sys/devices/virtual/thermal/thermal_zone*; do echo "$(cat "$z/type" 2>/dev/null): $(cat "$z/temp" 2>/dev/null)"; done; free -h; } | tee "$OUT"; }
```

- **Chụp trước khi đo và bật `tegrastats` chạy nền trong lúc benchmark:**
```bash
snapshot_nano_env "before_bench" && tegrastats --interval 1000 --logfile "$OUT_BASE/05_env/tegrastats_session.log" & export SESSION_TEGRA_PID=$!
```

- **Sau khi đo xong: dừng `tegrastats`, chụp trạng thái sau đo và khôi phục xung nhịp:**
```bash
kill "$SESSION_TEGRA_PID" 2>/dev/null || true; wait "$SESSION_TEGRA_PID" 2>/dev/null || true; snapshot_nano_env "after_bench" && sudo jetson_clocks --restore "$OUT_BASE/05_env/clocks_backup.conf"
```

- **Đọc nhanh nhiệt độ min–max và công suất rail từ `tegrastats_session.log`:**
```bash
"$PY" -c "import re,sys; from pathlib import Path; t=Path(sys.argv[1]).read_text(); ct=[float(x) for x in re.findall(r'CPU@([\d.]+)C',t)]; gt=[float(x) for x in re.findall(r'GPU@([\d.]+)C',t)]; pi=[int(x) for x in re.findall(r'POM_5V_IN (\d+)/\d+',t)]; print(f'Samples={len(ct)} | CPU={min(ct):.1f}-{max(ct):.1f}C | GPU={min(gt):.1f}-{max(gt):.1f}C | POM_5V_IN={min(pi) if pi else None}-{max(pi) if pi else None} mW')" "$OUT_BASE/05_env/tegrastats_session.log"
```

### Cách kiểm tra / đọc kết quả
- Đối chiếu `env_before_bench_*.txt` và `env_after_bench_*.txt`: xác nhận `nvpmodel -q` cùng 1 chế độ và xung CPU/GPU không bị tụt.
- Kiểm tra `tegrastats_session.log`: nhiệt độ CPU/GPU không chạm ngưỡng throttle (~80–85 °C trở lên) trong suốt quá trình tạo `profile.json` và chạy benchmark.
