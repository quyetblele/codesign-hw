# XÂY DỰNG VÀ ĐÁNH GIÁ HỆ THỐNG ĐIỀU PHỐI SUY LUẬN AI TRÊN CPU/GPU CHO EDGE COMPUTING

**Bản thảo báo cáo môn học — cập nhật 14/11/2026**

> Bản thảo kỹ thuật được tổng hợp từ mã nguồn, benchmark và báo cáo nghiệm thu trong repository. Các thông tin hành chính của môn học, tên giảng viên, thành viên, lớp, mã môn và biểu mẫu bìa cần được bổ sung theo yêu cầu chính thức trước khi nộp.

## Tóm tắt

Đề tài xây dựng một hệ thống thực thi và điều phối các tác vụ suy luận deep learning trên CPU và GPU trong môi trường Edge AI. Hệ thống sử dụng hai mô hình ONNX pretrained là MobileNetV2 và ResNet50, thực thi thông qua ONNX Runtime, đồng thời cung cấp bốn chính sách điều phối: CPU-only, GPU-only, Round Robin và Resource-aware.

Kiến trúc gồm bộ sinh/phát lại workload, Controller quản lý vòng đời Job, các hàng đợi đầu vào và hàng đợi thiết bị, CPU/GPU workers, Scheduler, Resource Monitor và Metrics Collector. Hệ thống hỗ trợ profiling theo model–device, theo dõi trạng thái worker và queue, ghi lại sự kiện lifecycle, xử lý lỗi và graceful shutdown. Các mở rộng sau MVP bao gồm GPU worker pool, bounded same-model batching, preprocessing song song, batch-aware Resource-aware scheduling và adaptive batch collection wait.

Thực nghiệm được tiến hành trên máy Windows/WSL2 Ubuntu với NVIDIA GeForce RTX 5060 Laptop GPU. Các workload được tạo thành manifest cố định và phát lại giống nhau giữa các chính sách. Bộ kiểm thử bao gồm Low, Medium, High, Burst và Saturated; ngoài ra còn có kiểm tra nhiều ảnh từ Oxford-IIIT Pet và Caltech-101. Các benchmark T30, T31 và T32 có tổng cộng 270 lượt chạy đã được audit độc lập, đối soát 20.736 Job và ghi nhận 33.627 mẫu tài nguyên, không có mẫu resource log bị mất trong các bộ audit này.

Trong T32, chính sách adaptive wait được so sánh với fixed-wait batch-4 trên 5 workload và 3 scheduler. Median paired P95 giảm trong cả 15 tổ hợp được so sánh; throughput median không suy giảm đáng kể. Kết quả cho thấy việc chỉ chờ khi batch có khả năng hình thành trong giới hạn thời gian có thể cải thiện tail latency mà không ép batching ở tải thấp. Tuy nhiên, các phép đo vẫn là benchmark trên một máy, không phải chứng minh hard real-time hoặc khả năng tổng quát trên mọi thiết bị Edge AI.

**Từ khóa:** Edge AI, ONNX Runtime, CPU/GPU scheduling, Resource-aware scheduling, dynamic batching, adaptive batching, workload replay, latency, throughput.

---

## 1. Giới thiệu

### 1.1. Bối cảnh

Các ứng dụng Edge AI thường phải xử lý nhiều yêu cầu suy luận trong điều kiện tài nguyên hạn chế. CPU và GPU có đặc tính xử lý khác nhau: CPU phù hợp với một số tác vụ nhẹ hoặc tải không đều; GPU có khả năng xử lý song song cao nhưng hiệu quả phụ thuộc vào kích thước batch, chi phí truyền dữ liệu, preprocessing và mức độ tích tụ request.

Một chính sách điều phối cố định không nhất thiết tối ưu cho mọi workload. Chuyển toàn bộ Job sang GPU có thể tạo backlog khi GPU quá tải; chia đều Job cho CPU/GPU có thể bỏ qua khác biệt về tốc độ xử lý; còn Resource-aware scheduling cần ước lượng thời gian phục vụ và trạng thái queue đủ chính xác.

### 1.2. Mục tiêu

Đề tài hướng tới các mục tiêu:

1. Xây dựng pipeline suy luận ONNX có thể chạy trên CPU và GPU.
2. Thiết kế vòng đời Job và hệ thống queue/worker an toàn.
3. Triển khai và so sánh bốn chính sách điều phối.
4. Thu thập profiling và telemetry để hỗ trợ quyết định Resource-aware.
5. Đánh giá latency, throughput, queue waiting time, scheduler overhead và tài nguyên.
6. Mở rộng batching có giới hạn và đánh giá khả năng thích nghi với tốc độ request đến.
7. Cung cấp kết quả có thể kiểm toán và tái lập từ manifest, cấu hình và log.

### 1.3. Phạm vi và giới hạn

Phạm vi bắt buộc của dự án là pipeline CPU/GPU, queue, worker, scheduler, monitoring, metrics, workload replay, xử lý lỗi, graceful shutdown, benchmark và demo. Các phần dynamic batching, adaptive wait, nhiều GPU worker, TensorRT, Jetson và power-aware scheduling là phần mở rộng; không được dùng để làm phình tiêu chí nghiệm thu MVP.

Đề tài không huấn luyện mô hình mới, không tự viết CUDA kernel hoặc GPU driver, không thiết kế phần cứng và không đánh giá độ chính xác phân loại trên một benchmark nhãn chuyên biệt. Các thử nghiệm đa ảnh đánh giá tính ổn định của pipeline và scheduling, không phải đánh giá chất lượng dự đoán của MobileNetV2/ResNet50 trên các bộ dữ liệu đó.

---

## 2. Môi trường và công nghệ

| Thành phần | Cấu hình |
|---|---|
| Máy kiểm thử | DESKTOP-7MURFAA |
| Hệ điều hành | Windows 11 + WSL2 Ubuntu 22.04 |
| CPU | 4 logical CPUs trong môi trường WSL |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| Python | 3.10.12 |
| Inference runtime | ONNX Runtime GPU 1.23.2 |
| CUDA Runtime | 12.8.90 |
| cuDNN | 9.10.2.21 |
| Models | MobileNetV2, ResNet50 |
| Execution providers | CPUExecutionProvider, CUDAExecutionProvider |
| Precision benchmark | TF32 disabled |
| GPU worker mặc định | 1 |
| GPU preprocessing workers trong batch benchmark | 4 |

Các kết quả benchmark phụ thuộc phần cứng, phiên bản runtime, cấu hình preprocessing và calibration profile. Không sử dụng profile đo trên RTX 5060 cho thiết bị khác nếu chưa hiệu chuẩn lại.

---

## 3. Kiến trúc hệ thống

### 3.1. Luồng xử lý tổng quát

```text
Workload Generator / Manifest Replay
                |
                v
             Controller
                |
                v
           Incoming Queue
                |
                v
             Scheduler
          /      |       \
   CPU-only   Round Robin  Resource-aware
          \      |       /
                |
        +-------+-------+
        |               |
        v               v
     CPU Queue       GPU Queue
        |               |
        v               v
    CPU Worker       GPU Worker(s)
        |               |
        v               v
 CPU ONNX Session   CUDA ONNX Session
        |               |
        +-------+-------+
                |
                v
       Job Result / Lifecycle Events
                |
        +-------+--------+
        |                |
        v                v
 Metrics Collector   Resource Monitor
        |                |
        v                v
 CSV / JSONL / Summary / Reports
```

### 3.2. Job lifecycle

Mỗi Job có ID duy nhất, model ID, input reference, arrival time, dispatch time, start/finish time, thiết bị được gán, trạng thái và kết quả/lỗi.

Luồng trạng thái bình thường:

```text
CREATED -> WAITING -> SCHEDULED -> RUNNING -> COMPLETED
                                      |
                                      +------> FAILED
```

Controller chịu trách nhiệm tiếp nhận và điều phối Job. Queue quản lý quyền sở hữu Job và ngăn việc dispatch hoặc terminal accounting trùng lặp. Metrics Collector ghi lại sự kiện theo Job ID và đối soát kết quả cuối cùng.

### 3.3. Bốn chính sách điều phối

- **CPU-only:** mọi Job được xử lý trên CPU.
- **GPU-only:** mọi Job được xử lý trên GPU.
- **Round Robin:** phân phối luân phiên giữa CPU và GPU.
- **Resource-aware:** ước lượng thời gian hoàn thành dự kiến dựa trên service-time profile, trạng thái worker, công việc đang chạy/chờ và thông tin tài nguyên.

Ở phiên bản batch-aware, Resource-aware scheduler so sánh CPU singleton với GPU batch execution dựa trên thời gian batch đã đo. Không chia thời gian của một batch cho số Job để suy diễn latency của từng Job. Scheduler cũng phân biệt batch đang thu thập, batch đang chạy và các Job cùng model đang chờ. Đây là cách tiếp cận dựa trên profiling và trạng thái queue; các nghiên cứu về batch-service queue cũng chỉ ra rằng service time phụ thuộc batch size và queueing delay phải được xét cùng hiệu năng xử lý [3]. NVIDIA Triton cung cấp một ví dụ triển khai dynamic batching theo từng model với giới hạn queue delay có thể cấu hình [1]; project này không sử dụng Triton.

### 3.4. Monitoring và metrics

Các chỉ số được thu thập gồm:

- CPU load, RAM, process RSS/CPU.
- GPU memory, GPU utilization khi môi trường hỗ trợ.
- Queue depth, oldest Job age và trạng thái worker.
- Dispatch waiting time, device queue waiting time, total queue waiting time.
- Execution time và end-to-end latency.
- P50/P95/P99 latency, throughput và scheduler overhead.
- Job assignment theo CPU/GPU, batch-size distribution và batch collection wait.
- Failure rate, unfinished Jobs, dropped events/resource samples.

GPU utilization trong WSL có thể phụ thuộc driver và môi trường. Khi metric không khả dụng, hệ thống phải ghi rõ trạng thái unavailable; không thay bằng số 0 giả định.

---

## 4. Thiết kế thực nghiệm

### 4.1. Workload

Các workload được chuẩn hóa thành manifest chứa Job ID, model, input và arrival offset. Mọi chính sách trong cùng một workload/repeat sử dụng cùng manifest SHA256.

| Workload | Đặc trưng |
|---|---|
| Low | Request đến thưa, queue thường ngắn |
| Medium | Tải trung bình, có thể xuất hiện queue |
| High | Tốc độ đến cao, tạo áp lực lên worker |
| Burst | Nhiều Job đến theo từng đợt |
| Saturated | Backlog lớn, kiểm tra throughput và tail latency khi hệ thống chịu tải cao |

Các benchmark chính dùng hai model MobileNetV2 và ResNet50. Một số thử nghiệm profiling/batching sử dụng input lặp để cô lập ảnh hưởng của scheduling; các thử nghiệm T20/T21 bổ sung nhiều ảnh khác nhau để kiểm tra tính tổng quát của pipeline.

### 4.2. Quy trình

1. Khóa hardware, runtime packages, model, input/preprocessing và precision.
2. Load model và warm-up trước khi đo.
3. Tạo manifest cố định và phát lại cùng manifest cho các chính sách.
4. Xáo thứ tự cấu hình chạy theo seed để giảm bias do thứ tự khởi động.
5. Lặp mỗi cấu hình tối thiểu ba lần; mở rộng các cấu hình quan trọng lên năm hoặc mười lần khi độ biến động lớn.
6. Lưu cấu hình, manifest, Job logs, lifecycle events, scheduler decisions, resource logs và summary riêng cho từng lượt.
7. Audit độc lập số Job, trạng thái cuối, manifest hash, resource samples, dropped logs và quyết định scheduler.

### 4.3. Định nghĩa chỉ số

- Dispatch wait = dispatch time − arrival time.
- Device queue wait = start time − dispatch time.
- Total queue wait = start time − arrival time.
- Execution time = finish time − start time.
- End-to-end latency = finish time − arrival time.
- Throughput = số Job thành công chia cho thời gian workload được đo.
- P50/P95/P99 được tính từ latency theo từng Job trong mỗi run; khi tổng hợp, báo cáo median của thống kê theo run, không gộp tất cả Job thành một phân vị giả định.
- Paired comparison so sánh cùng workload và cùng repeat index; median của các phần trăm thay đổi theo cặp được phân biệt với tỷ lệ giữa hai group medians.

---

## 5. Quá trình phát triển và kết quả

### 5.1. MVP và nghiệm thu ban đầu (T01–T17)

Các thành phần cốt lõi gồm CPU/GPU ONNX backend, Job lifecycle, queue/controller, bốn scheduler, monitoring, metrics, workload replay, xử lý lỗi và graceful shutdown đã được tích hợp.

T15–T17:
- 48/48 benchmark runs PASS: 4 policies × 4 workload classes × 3 repeats.
- 2.304 Jobs được chấp nhận và hoàn thành.
- 9.216 lifecycle events được audit.
- Không có Job thất bại hoặc thất lạc trong bộ benchmark.
- Demo Resource-aware 12/12 Jobs hoàn tất; CUDA compute được xác minh cho cả MobileNetV2 và ResNet50.

T18 mở rộng độ lặp:
- 80/80 runs PASS: 4 schedulers × 4 workloads × 5 repeats.
- 3.840 Jobs hoàn tất, không có Job thất bại.
- 15.360 lifecycle events.
- 4.434 NVML samples và 439 dmon samples.
- Kết quả tiếp tục cho thấy Resource-aware có lợi thế rõ hơn ở High load, nhưng không phải chính sách tốt nhất ở mọi workload.

### 5.2. Kiểm tra đa ảnh (T20–T21)

T20 dùng 24 ảnh Oxford-IIIT Pet từ 24 nhãn giống khác nhau:
- 48/48 runs PASS.
- 1.152 Jobs và 4.608 lifecycle events được audit.
- Resource-aware có P95 thấp hơn Round Robin trong 10/12 paired trials.

T21 dùng 24 ảnh Caltech-101 từ 24 category:
- 48/48 runs PASS.
- 1.152 Jobs và 4.608 lifecycle events được audit.
- Resource-aware có P95 thấp hơn Round Robin trong 9/12 paired trials.

Hai bộ thử nghiệm này kiểm tra khả năng xử lý nhiều input ảnh và giữ tính nhất quán của workload replay. Chúng không phải đánh giá accuracy của các mô hình trên nhãn Caltech-101/Oxford-IIIT Pet.

### 5.3. GPU batching và preprocessing (T22–T28)

- **T22:** xây dựng pilot batch inference và đo lợi ích throughput theo kích thước batch.
- **T23:** tích hợp bounded same-model batching vào GPU Worker Pool; batch 1 vẫn là mặc định. Batch 8 cho thấy lợi ích ở Medium/Burst/Saturated nhưng không có lợi ở Low.
- **T24:** bổ sung parallel preprocessing. Một GPU worker với bốn preprocessing workers là cấu hình cân bằng tốt trong nhiều workload. Hai GPU workers có thể tăng throughput ở Saturated nhưng tăng VRAM và CPU headroom đáng kể. I/O Binding đã được đo ở chế độ CPU input/output; GPU-resident preprocessing và chi phí H2D/D2H vẫn là việc chưa hoàn tất. ONNX Runtime khuyến nghị I/O Binding khi cần tránh overhead do copy input/output [2].
- **T25–T27:** sweep batch wait và kiểm tra staggered/homogeneous per-model arrivals. Không có một thời gian chờ tối ưu cho mọi tốc độ request.
- **T28:** bổ sung queue depth và oldest-job age theo model, ghi vào resource logs và scheduler snapshots.

Kết luận của giai đoạn này: batching có lợi khi có đủ request tương thích; không nên ép batch lớn hoặc tăng thời gian chờ khi workload thưa.

### 5.4. Batch-aware Resource-aware scheduling (T29–T31)

T29 tích hợp batch service-time profile đã hiệu chuẩn vào Resource-aware Scheduler. Scheduler phân biệt CPU singleton, GPU full batch, partial batch collection và batch đang chạy. Các profile bị ràng buộc theo GPU, runtime, precision, worker count và preprocessing configuration.

T30:
- 105/105 runs PASS: 7 configurations × 5 workloads × 3 repeats.
- 8.064 Jobs được audit.
- 2.304 Resource-aware decisions được đối soát.
- 12.296 resource samples, zero dropped samples.

T31:
- 90/90 runs PASS: 6 configurations × 5 workloads × 3 repeats.
- 6.912 Jobs được audit.
- 2.304 Resource-aware decisions.
- 10.805 resource samples, zero dropped samples.
- Các workload High/Burst/Saturated được mở rộng lên năm repeats; High có thêm phân tích mười repeats.

Các kết quả này xác nhận batch-aware scheduling hoạt động và cung cấp bằng chứng lặp lại. Tuy nhiên, Resource-aware không luôn vượt GPU-only khi tải bão hòa; chính sách tốt nhất phụ thuộc workload.

### 5.5. Adaptive batch collection wait (T32)

T32 bổ sung policy chờ batch theo từng model:
- Ước lượng EMA khoảng cách giữa các request theo model.
- Replay dùng arrival offsets trong manifest; live workload dùng monotonic arrival timestamps.
- Tính số Job cùng model còn thiếu để tạo batch.
- Chỉ chờ khi thời gian dự đoán hình thành batch nằm trong phần ngân sách chờ còn lại.
- Khi batch đầy đã có trong queue thì dispatch ngay; khi batch khó hình thành thì không tiêu hết fixed wait.
- Adaptive policy là opt-in; fixed wait vẫn là mặc định.
- Chỉ dùng batch shapes 1 và 4 đã hiệu chuẩn.

Thiết kế này là một heuristic deterministic trên một GPU worker: nó ước lượng thời gian lấp đầy batch theo từng model rồi so sánh với ngân sách chờ còn lại. Nó hẹp hơn đáng kể so với ACBatch, vốn đồng tối ưu temporal batching và spatial task steering trên edge servers [4], cũng như PRAS, vốn xử lý request-level pipeline/model selection và online accuracy profiling bằng Multi-Armed Bandits [5]. Hai công trình này là hướng tham khảo, không phải thuật toán được triển khai trong project.

T32 benchmark:
- 75/75 runs PASS trên 5 workloads × 3 schedulers × 5 repeats.
- 5.760 Jobs được audit.
- 1.920 Resource-aware decisions.
- 10.526 resource samples.
- 1.956 adaptive-wait decisions.
- Zero dropped samples và zero audit errors.

#### So sánh fixed-wait B4 với adaptive-wait B4

| Workload | Scheduler | Fixed P95 median (ms) | Adaptive P95 median (ms) | Paired P95 change | Throughput change |
|---|---|---:|---:|---:|---:|
| Low | GPU-only | 69.0 | 53.6 | -22.3% | +0.1% |
| Low | Round Robin | 50.7 | 35.5 | -14.6% | -0.0% |
| Low | Resource-aware | 53.0 | 37.9 | -23.9% | +0.3% |
| Medium | GPU-only | 58.9 | 43.3 | -20.1% | +0.5% |
| Medium | Round Robin | 44.6 | 34.3 | -17.4% | +0.8% |
| Medium | Resource-aware | 41.9 | 35.5 | -15.4% | +0.8% |
| High | GPU-only | 83.0 | 77.0 | -11.7% | +8.7% |
| High | Round Robin | 145.2 | 115.2 | -20.7% | +8.4% |
| High | Resource-aware | 102.1 | 64.1 | -19.0% | +5.5% |
| Burst | GPU-only | 65.0 | 56.6 | -5.2% | +0.4% |
| Burst | Round Robin | 91.7 | 81.1 | -11.9% | +0.4% |
| Burst | Resource-aware | 77.6 | 70.5 | -9.1% | +1.6% |
| Saturated | GPU-only | 1,117.3 | 1,035.9 | -7.3% | +6.5% |
| Saturated | Round Robin | 1,907.7 | 1,611.4 | -16.1% | +18.0% |
| Saturated | Resource-aware | 1,174.4 | 1,071.7 | -8.1% | +18.1% |

Median paired P95 change âm trong cả 15 tổ hợp. Throughput median không giảm đáng kể. Low/Medium có ba paired baseline repeats; High/Burst/Saturated có năm paired baseline repeats. Một số paired ranges vẫn rộng, vì vậy không tuyên bố statistical significance.

Điểm đáng chú ý: với mỗi scheduler, khi gộp hai workload Low và Medium (10 runs × 48 Jobs = 480 Jobs), toàn bộ Jobs đều thực thi singleton; không hình thành batch-4. Policy không ép tạo batch khi tốc độ request đến không đủ, qua đó tránh chờ gom batch không cần thiết.

### 5.6. Final integrated demo (T33)

Một demo tích hợp được chạy với:
- Resource-aware scheduler.
- MobileNetV2 và ResNet50.
- Một CPU worker và một GPU worker.
- Batch tối đa 4, collection wait tối đa 1 ms.
- Adaptive GPU batch wait bật rõ ràng.
- Bốn preprocessing workers.
- Workload burst hỗn hợp 48 Jobs.

Kết quả:
- 48/48 Jobs completed; 0 failed; 0 unfinished.
- CPU xử lý 12 Jobs, GPU xử lý 36 Jobs.
- 48 scheduler decisions và 9 adaptive batch-wait decisions.
- 192 lifecycle events được ghi.
- 124 resource samples, không dropped/stale samples.
- Throughput 163,41 Jobs/s.
- End-to-end latency P50 181,36 ms; P95 291,03 ms.
- GPU memory quan sát cực đại 1.291,95 MB.
- Controller, workers, monitor, logger và collector đều đóng sạch.

Artifact: `logs/t33_final_demo/20261113T191208Z_18803c34/`.

---

## 6. Đánh giá và thảo luận

### 6.1. Những gì đã đạt được

1. Có pipeline CPU/GPU thực thi ONNX thực tế, không chỉ kiểm tra provider availability.
2. Có bốn scheduler và cơ chế theo dõi Job lifecycle.
3. Có benchmark replay với manifest cố định và audit độc lập.
4. Có Resource-aware scheduler sử dụng profiling và queue/worker state.
5. Có bounded batching, parallel preprocessing và adaptive batch wait.
6. Có kiểm tra đa ảnh trên hai bộ dữ liệu.
7. Có final integrated demo sử dụng hai model, CPU/GPU, scheduler và telemetry.

### 6.2. Những gì kết quả chưa chứng minh

- Không chứng minh scheduler tối ưu về mặt lý thuyết.
- Không chứng minh hard real-time deadline guarantee.
- Không đại diện cho mọi GPU, CPU, NPU hoặc Jetson.
- Không đánh giá accuracy của MobileNetV2/ResNet50 trên Oxford-IIIT Pet hoặc Caltech-101.
- Không có đủ cơ sở để tuyên bố statistical significance cho mọi phép so sánh.
- Không cô lập hoàn toàn mọi ảnh hưởng từ nhiệt độ, công suất, clock, driver và tải nền.
- Chưa có trace arrival được ghi từ ứng dụng mục tiêu; workload hiện tại là manifest replay có kiểm soát.
- Chưa có CUDA kernel timeline chi tiết. Tài liệu ONNX Runtime nêu GPU profiling cần CUPTI và bản ONNX Runtime được build với `--enable_cuda_profiling`; đây là điều kiện bổ sung so với profiling host/operator thông thường [6].
- Các benchmark replay không thay thế một trace từ ứng dụng triển khai thực tế.

### 6.3. Hướng phát triển

Các hướng có thể thực hiện sau khi nghiệm thu môn học:
- Thu thập trace thực tế từ ứng dụng mục tiêu.
- Hiệu chuẩn lại trên Jetson hoặc thiết bị Edge khác.
- Đánh giá power/thermal-aware scheduling.
- Bổ sung deadline/priority scheduling.
- Thử TensorRT hoặc NPU backend.
- Mở rộng sang nhiều GPU worker khi có đủ VRAM và cần thiết.

Không nên mở rộng sang DRL hoặc nhiều policy mới trước khi có trace thực tế và một yêu cầu đo lường cụ thể.

---

## 7. Kết luận

Đề tài đã xây dựng được một hệ thống điều phối suy luận AI trên CPU/GPU có kiến trúc module, vòng đời Job rõ ràng, nhiều chính sách scheduling, monitoring, metrics, workload replay và khả năng benchmark có thể kiểm toán. Các mở rộng batching và adaptive wait được triển khai theo hướng đo lường trước, hiệu chuẩn theo phần cứng và giữ mặc định an toàn.

Kết quả thực nghiệm cho thấy hiệu quả của scheduler và batching phụ thuộc vào workload. Resource-aware có lợi thế trong một số trường hợp nhưng không phải lúc nào cũng vượt GPU-only hoặc Round Robin. Adaptive batch wait cho kết quả paired P95 tích cực trong các workload đã kiểm tra, đồng thời tránh ép batching khi request đến thưa.

Về mặt kỹ thuật, hệ thống đã đạt mức có thể trình diễn và báo cáo như một project Edge AI CPU/GPU scheduling trên máy kiểm thử. Việc nghiệm thu chính thức của giảng viên, chạy lại trên môi trường của người chấm và xác nhận theo rubric môn học vẫn là các bước riêng.

---

## 8. Tài liệu tham khảo

1. NVIDIA, *Triton Inference Server User Guide: Batchers — Dynamic Batcher*, tài liệu chính thức về per-model batching, maximum batch size và maximum queue delay, https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html. Project không dùng Triton; tài liệu chỉ được dùng làm tham chiếu thiết kế.
2. ONNX Runtime, *CUDA Execution Provider*, tài liệu về CUDA EP, I/O Binding và hiệu năng truyền dữ liệu, https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html.
3. Y. Inoue, “Queueing analysis of GPU-based inference servers with dynamic batching: A closed-form characterization,” *Performance Evaluation*, 2021, Article 102183, https://doi.org/10.1016/j.peva.2020.102183.
4. Z. Yang et al., “ACBatch: Adaptive and Cooperative Batching for Edge Inference,” *IEEE INFOCOM 2025*, https://doi.org/10.1109/INFOCOM55648.2025.11044583.
5. H. Sun et al., “Adaptive scheduling of online inference pipelines at the edge: A post-hoc request-oriented approach,” *Journal of Systems Architecture*, vol. 169, 103597, 2025, https://doi.org/10.1016/j.sysarc.2025.103597.
6. ONNX Runtime, *Profiling Tools — GPU Profiling*, tài liệu về yêu cầu CUPTI và build option `--enable_cuda_profiling`, https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html.

---

## Phụ lục A — Các báo cáo kỹ thuật chi tiết

- T15–T17: `reports/20261112_T15_T16_T17_ACCEPTANCE.md`
- T18: `reports/20261112_T18_HARDWARE_AUDIT.md`
- T19: `reports/20261112_T19_DIAGNOSTICS_AND_LOGGING.md`
- T20: `reports/20261112_T20_MULTI_IMAGE_AND_CACHE.md`
- T21: `reports/20261112_T21_CALTECH101_MULTI_IMAGE.md`
- T23: `reports/20261113_T23_BOUNDED_GPU_BATCHING.md`
- T24: `reports/20261113_T24_PREPROCESSING_AND_IO_BINDING.md`
- T25–T28: các báo cáo tương ứng trong thư mục `reports/`
- T32: `reports/20261114_T32_ADAPTIVE_BATCHING_ACCEPTANCE.md`
- T33: `reports/20261114_T33_FINAL_DEMO_ACCEPTANCE.md`

## Phụ lục B — Reproducibility

Các thư mục benchmark chính, manifest, plan, audit, CSV/JSONL và summary được giữ trong `logs/`. Không chạy lại toàn bộ benchmark chỉ để xem báo cáo; dùng audit scripts trên thư mục run đã lưu.

Các lệnh kiểm tra tổng quát từ project root:

```bash
.venv/bin/python -m pip check
.venv/bin/python -m compileall -q src scripts tests
T06_TEST_GPU=1 T08_TEST_GPU=1 PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
git diff --check
```

Không commit, push hoặc merge thay đổi repository nếu chưa có yêu cầu riêng.
