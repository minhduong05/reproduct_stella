# Tái lập thí nghiệm commonsense của StelLA

Dùng notebook Kaggle offline để fine-tune **LLaMA 3 8B base** trên Commonsense_170k. Sau train, dùng notebook đánh giá trên RTX Pro 6000 để báo accuracy trên **BoolQ, PIQA, SocialIQA, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge và OpenBookQA** cùng trung bình tám điểm. Run đầu dùng **seed 42**. Mốc **86,72%** trong Table 1 là trung bình của ba run. [Notebook train](experiments/commonsense/kaggle_train_stella.ipynb) · [Notebook đánh giá](experiments/commonsense/kaggle_eval_stella.ipynb) · [Paper, §5.1 và Table 1](https://arxiv.org/html/2510.01938v2#S5.SS1)

Cấu hình `full` dùng `stella_diag_s=False`, rank 32, alpha 64, BF16, LR `5e-4`, micro-batch 8, batch hiệu dụng 16 và 3 epoch.

Nếu đã import notebook, gắn Dataset và model **Version 2**, bắt đầu ở **mục 4**. Nếu đang thấy **Draft Session Adding data**, đợi Kaggle nạp Input xong. Khi các cell bắt đầu chạy, để lượt hiện tại hoàn thành.

Nếu run train đã hoàn thành, bắt đầu ở [mục 8 để chấm benchmark và vẽ biểu đồ trên Kaggle](#8-đánh-giá-và-vẽ-biểu-đồ-trên-kaggle).

## 1. Import notebook vào Kaggle

1. Mở notebook StelLA bạn đã tạo trong editor. Để bắt đầu từ một bản mới trong giao diện cuộc thi, mở **Generalist Gaming Agent → Code → New Notebook**. Chọn một draft dành cho StelLA vì thao tác import nạp các cell từ file trên máy. [Notebook của bạn](https://www.kaggle.com/code/minhmit146/notebookc78465df36/edit) · [Trang Code của cuộc thi](https://www.kaggle.com/competitions/generalist-gaming-agent/code)
2. Trên thanh menu, chọn **File → Import Notebook**. Nếu giao diện hiện **File → Import**, chọn tùy chọn tải file từ máy. Chọn [kaggle_train_stella.ipynb](experiments/commonsense/kaggle_train_stella.ipynb) trong thư mục `experiments/commonsense/`. Xác nhận nếu Kaggle hỏi.
3. Sau khi import, kiểm tra cell đầu có tiêu đề **Tái lập thí nghiệm commonsense của StelLA trên Kaggle** và cell code ngay dưới có `RUN_MODE = "smoke"`. Có thể đặt tên notebook `StelLA Llama 3 8B Commonsense` để tìm lại dễ hơn.

Mốc **9 giờ** và **Internet off** trong Code Requirements áp dụng cho notebook nộp cuộc thi. Với thí nghiệm StelLA độc lập, dùng quota GPU được phép cho nghiên cứu. Việc mở notebook từ tab Code chưa xác nhận quyền dùng quota dành riêng của cuộc thi. Nếu quota đó chỉ dành cho bài thi, hãy dùng notebook Kaggle riêng với quota phù hợp và làm tiếp từ bước gắn Input bên dưới. Dùng **Save Version** để lưu run StelLA. [Code Requirements](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/code-requirements) · [Rules](https://www.kaggle.com/competitions/generalist-gaming-agent/rules)

## 2. Gắn hai Input khi Internet off

### Model LLaMA 3 8B base đã upload

1. Trong panel bên phải, chọn **Input → Add Input → Models → Your Work**. Tìm **Meta Llama 3 8B Base for StelLA** của `minhmit146`. Chọn **Transformers → 8b-hf → Version 2** rồi bấm **+** để gắn. Version 2 trong ảnh của bạn có đủ bốn shard `.safetensors`, index, tokenizer và config, tổng khoảng **16,07 GB**. [Model riêng trên Kaggle](https://www.kaggle.com/models/minhmit146/meta-llama-3-8b-base-for-stella/transformers/8b-hf/2) · [Hướng dẫn gắn Kaggle Models](https://www.kaggle.com/docs/models)
2. Sau khi gắn, kiểm tra model trong panel **Input** đang ở **Version 2**. Nếu panel đang hiện bản cũ, gỡ Input đó rồi gắn lại **Version 2**.

### Dataset gồm code, dữ liệu train và thư viện

1. Gắn Dataset **StelLA Commonsense Offline Input** đã dùng trong run gốc. Nếu có bản sao `stella_kaggle_input.zip` trên máy, dùng **Input → Upload → New Dataset** để tạo Dataset riêng. Gói train được lưu riêng trên Kaggle và chứa `commonsense_170k.json`, mã train và diagnostics, manifest cùng các wheel Linux x86_64 cho Python 3.12/3.13. Mã train và hướng dẫn chuẩn bị dữ liệu cũng có trong repo. [Thiết lập thí nghiệm commonsense](experiments/commonsense/README.md)
2. Kiểm tra Dataset đã xuất hiện trong panel **Input**. Nếu chưa, chọn **Add Input → Datasets → Your Work** và gắn Dataset vừa tạo. Gói có thể hiện dưới dạng file `stella_kaggle_input.zip` hoặc thư mục đã giải nén có `stella_input_manifest.json`. Notebook xử lý được cả hai dạng. [Hướng dẫn Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

Hai Input đã đủ để chạy offline. Cell cài thư viện đọc wheel từ Dataset bằng `--no-index`, còn model được đọc từ thư mục Kaggle đã gắn.

## 3. Chọn GPU và điền cell Settings

1. Trong **Session options**, chọn **GPU RTX Pro 6000** và **Internet off**. Giữ **Pin to original environment** và **No persistence** như ảnh của bạn. Cell Settings in tên GPU thực tế khi bắt đầu phiên. Runner hiện tại kiểm tra một RTX PRO 6000, BF16 và CUDA SVD. Dùng con số thời lượng tối đa của **mỗi phiên** cho `SESSION_LIMIT_HOURS`. Quota 30 giờ hiển thị trong menu là ngân sách GPU, còn giới hạn của một lần chạy cần kiểm tra riêng.
2. Trong **Input**, mở cây model **Version 2**, tìm `config.json` và dùng **Copy file path**. Bỏ phần `/config.json` ở cuối rồi dán đường dẫn thư mục vào **`MODEL_DIR`** trong cell **Settings**. Điền trường này trước khi chạy `smoke` để notebook đọc đúng model riêng **Version 2**.

   ```python
   RUN_MODE = "smoke"
   ENABLE_DIAGNOSTICS = True
   INPUT_PATH = ""
   MODEL_DIR = "/kaggle/input/models/minhmit146/meta-llama-3-8b-base-for-stella/transformers/8b-hf/2"
   ```

   Dòng `MODEL_DIR` trên là ví dụ. Dùng chính đường dẫn Kaggle hiện trong phiên của bạn. Nếu panel chưa cho sao chép, có thể chạy một cell tạm để in thư mục chứa index của model riêng rồi bỏ cell tạm trước khi lưu phiên train.

   ```python
   from pathlib import Path

   for index in Path("/kaggle/input").rglob("model.safetensors.index.json"):
       if "meta-llama-3-8b-base-for-stella" in index.parts:
           print(index.parent)
   ```

3. Để `INPUT_PATH = ""` nếu gắn đúng một gói StelLA. Nếu cell Input báo tìm thấy 0 hoặc nhiều gói, dán đường dẫn đầy đủ đến `stella_kaggle_input.zip` hoặc thư mục chứa `stella_input_manifest.json` vào `INPUT_PATH`.

## 4. Chạy smoke, timing rồi full

Chỉnh các dòng có sẵn trong **cell code đầu tiên**, bắt đầu bằng `import hashlib`. Đó là cell **Settings**. Giữ **RTX Pro 6000**, **Internet off** và hai Input ở cả ba lượt.

Giữ các dòng dùng chung dưới đây. Nếu `INPUT_PATH` đã được điền để trỏ tới Dataset đúng, giữ đường dẫn đó. Ví dụ `SESSION_LIMIT_HOURS = 9` dành cho phiên có giới hạn 9 giờ.

```python
INPUT_PATH = ""
MODEL_DIR = "/kaggle/input/models/minhmit146/meta-llama-3-8b-base-for-stella/transformers/8b-hf/2"
ENABLE_DIAGNOSTICS = True
DIAGNOSTICS_EVERY = 250
RUN_WEIGHT_ANALYSIS = False
RUN_VALIDATION_ABLATION = False
RUN_ACTIVATION_METRICS = False
RESUME_RUN_DIR = ""
ANALYSIS_RUN_DIR = ""
SESSION_LIMIT_HOURS = 9
RESERVE_MINUTES = 30
```

### 4.1. `smoke` kiểm tra toàn bộ luồng offline

Đặt `RUN_MODE = "smoke"` và `PLOT_DIAGNOSTICS = True`. Bấm **Run All** trên thanh công cụ trong editor. Nếu `smoke` đã bắt đầu sau khi Input được nạp, để lượt đó chạy tiếp. Lượt thử lấy 96 mẫu, gồm 80 train và 16 validation. Phần chạy có 5 bước cập nhật. Thời gian bạn chờ còn gồm cấp GPU, nạp Input, cài wheel và mở model.

**Kết quả cần thấy**

- Cell Settings in GPU `RTX PRO 6000`. Cell Input in đường dẫn tập train và thư mục model Version 2. Cell thư viện báo `Đã sẵn sàng dùng thư viện offline.`
- Log train có `Diagnostics: 160 active adapters, 9 deep modules.` và cuối lượt hiện `Trạng thái: completed` cùng `Bước cập nhật: 5/5`.
- Trong `/kaggle/working/stella_smoke_seed42_diagnostics_…/` có `train.log`, `run_summary.json`, file adapter và thư mục `diagnostics/`. Khi vẽ thành công, có hình trong `analysis/figures/`.

**Gửi mình** ảnh hoặc đoạn text của cell **Kiểm tra và tải adapter** có `Trạng thái`, `Bước cập nhật` và `Thời gian train`. Nếu dừng vì lỗi, gửi tên cell và traceback ở đó. Nếu lỗi phát sinh ở cell train và đã có thư mục run, gửi thêm khoảng 30 dòng cuối của `train.log`.

### 4.2. `timing` đo tốc độ train trên RTX PRO 6000

Sau khi `smoke` đạt `5/5`, sửa ba dòng dưới đây trong **Settings** rồi bấm lại **Run All**. `ENABLE_DIAGNOSTICS` vẫn là `True`.

```python
RUN_MODE = "timing"
COMPARE_DIAGNOSTIC_OVERHEAD = False
PLOT_DIAGNOSTICS = False
```

Cấu hình này chạy **một lượt 200 bước có diagnostics** trên 3.200 mẫu train và 120 mẫu validation. Nếu bạn muốn đo riêng thời gian tăng thêm do diagnostics, đặt `COMPARE_DIAGNOSTIC_OVERHEAD = True`. Khi đó notebook chạy hai lượt 200 bước cùng dữ liệu và seed, rồi ghi `diagnostics_overhead.json` trong thư mục của lượt diagnostics.

**Kết quả cần thấy** trong cell tổng kết là `Trạng thái: completed`, `Bước cập nhật: 200/200` và `Dự trù train đủ 3 epoch: … giờ`. Thư mục run có tên `stella_timing_seed42_diagnostics_…`.

**Gửi mình** file `run_summary.json` từ đúng thư mục timing có diagnostics. Nếu tiện chụp màn hình, gửi ảnh có cả `Thời gian train` và `Dự trù train đủ 3 epoch`. Nếu đã chạy hai lượt để đo chênh lệch, gửi thêm `diagnostics_overhead.json`. Các giá trị cần đọc trong JSON là `training_seconds`, `wall_seconds` và `estimated_full_training_hours`.

`estimated_full_training_hours` là ngoại suy từ 200 bước, với validation và checkpoint diễn ra trong lượt đo. Khi so với phiên 9 giờ, dùng ngân sách train thực tế thấp hơn **8 giờ 30 phút** vì thời gian cài wheel và nạp model sau cell Settings cũng tính vào mốc đó. Chừa thêm biên cho các mốc diagnostics, validation, checkpoint và bước xuất kết quả của run dài. Nếu dự báo sát hoặc vượt mốc, dùng checkpoint để tiếp tục run trên phiên sau.

### 4.3. `full` train đủ ba epoch và lưu Output

Sau khi xem kết quả `timing`, sửa các dòng dưới đây trong **Settings**. Để `RESUME_RUN_DIR = ""` cho lần bắt đầu mới. Chọn `SESSION_LIMIT_HOURS` theo giới hạn của phiên bạn được cấp và dành `RESERVE_MINUTES = 30` để lưu kết quả. Với phiên 9 giờ, runner sẽ yêu cầu lưu checkpoint và dừng ở cuối bước hiện tại khi chạm khoảng 8 giờ 30 phút tính từ lúc cell Settings chạy.

```python
RUN_MODE = "full"
ENABLE_DIAGNOSTICS = True
DIAGNOSTICS_EVERY = 250
COMPARE_DIAGNOSTIC_OVERHEAD = False
PLOT_DIAGNOSTICS = False
RUN_WEIGHT_ANALYSIS = False
RUN_VALIDATION_ABLATION = False
RUN_ACTIVATION_METRICS = False
RESUME_RUN_DIR = ""
ANALYSIS_RUN_DIR = ""
SESSION_LIMIT_HOURS = 9
RESERVE_MINUTES = 30
```

**Thông số fine-tune `full`** đã được runner đặt sẵn và có thể đối chiếu trong `run_config.json → train_arguments`.

| Mục | Giá trị |
| --- | --- |
| Model và dữ liệu | LLaMA 3 8B base, Commonsense_170k có 170.420 mẫu, tách 120 mẫu validation |
| Lượt chạy | 1 run, seed 42, 3 epoch, 31.932 bước cập nhật |
| Batch và độ dài | Micro-batch 8, tích lũy gradient 2 bước để có batch hiệu dụng 16, cutoff 256 token |
| Tối ưu | AdamW, LR `5e-4`, scheduler tuyến tính, weight decay `0.0`, BF16 |
| StelLA | Rank 32, alpha 64, dropout `0.05`, `stella_diag_s=False`, retraction `polar`, init `rando`, gradient scaling bật |
| Vị trí đặt adapter | `q_proj`, `k_proj`, `v_proj`, `up_proj`, `down_proj`, tổng 56.786.944 tham số trainable |
| Validation và checkpoint | Mỗi 200 bước, giữ tối đa 3 checkpoint theo cấu hình Trainer, chọn best adapter theo validation loss thấp nhất |

Sau khi xem xong `timing`, dừng phiên draft nếu vẫn đang mở. Bấm **Save Version** ở góc trên bên phải → **Save & Run All** → **Save**. Chờ version báo **Running**, sau đó có thể đóng tab hoặc tắt máy. Khi quay lại, mở **Logs** và **Output** của version vừa chạy. [Notebook versions và Output](https://www.kaggle.com/docs/notebooks) · [Kaggle xác nhận cách chạy nền](https://www.kaggle.com/general/232625)

**Kết quả cần thấy** trong `/kaggle/working/stella_full_seed42_diagnostics_…/` là `run_summary.json` có `status = completed`, `steps_completed = 31932` và `steps_planned = 31932`, cùng file `stella_adapter_for_colab.zip`. Log, best checkpoint và các file diagnostics nằm trong thư mục run. Nếu báo `incomplete`, xem checkpoint ở mục 5 để tiếp tục cùng run.

**Gửi mình** `run_summary.json` của `full` và giữ Output của Version 1 để gắn vào notebook đánh giá. Nếu `incomplete`, gửi `run_summary.json` cùng tên thư mục `checkpoint-*` mới nhất xuất hiện trong **Output**. Nếu lỗi trước khi sinh summary, gửi traceback trong **Logs**.

## 5. Lấy adapter, tiếp tục từ checkpoint và vẽ lại

- **Train xong.** Trong **Output** của version vừa chạy, mở thư mục `stella_full_seed42_diagnostics_…`. Khi `run_summary.json` báo `completed` và **31.932/31.932 bước**, có thể gắn Output vào notebook đánh giá. Gói `stella_adapter_for_colab.zip` chứa adapter của checkpoint có validation loss thấp nhất trong các mốc đã chấm. Log và CSV diagnostics nằm cùng thư mục run.
- **Train dừng giữa chừng.** Nếu còn Output chứa checkpoint của run `full`, dùng **Add Input** gắn Output của version đó. Đặt `RESUME_RUN_DIR` thành **thư mục run** chứa `run_config.json` và các `checkpoint-*`. Giữ `RUN_MODE="full"`, cùng model, dữ liệu, `ENABLE_DIAGNOSTICS` và `DIAGNOSTICS_EVERY`. Chạy **Save Version → Save & Run All**. Runner chọn checkpoint đầy đủ mới nhất, khôi phục optimizer, scheduler và RNG, rồi tiếp tục cùng run seed 42. Khi Kaggle dừng đột ngột, khả năng resume phụ thuộc vào checkpoint đã được lưu trong Output.
- **Vẽ lại.** Gắn gói StelLA và Output của run đã lưu. Đặt `RUN_MODE="analysis"`, `ANALYSIS_RUN_DIR` trỏ đến thư mục run và `PLOT_DIAGNOSTICS=True`. Giữ `RUN_WEIGHT_ANALYSIS`, `RUN_VALIDATION_ABLATION` và `RUN_ACTIVATION_METRICS` ở `False` để vẽ bằng CPU. Hình mới nằm dưới `/kaggle/working/stella_analysis/` khi đọc run từ Input.

## 6. Từng cell làm gì

Số đếm gồm cả cell Markdown, theo thứ tự từ trên xuống.

| Cell | Nội dung |
| --- | --- |
| **1 · Giới thiệu** | Cấu hình thí nghiệm và hướng dẫn gắn Input. |
| **2 · Settings** | Chọn chế độ, đường dẫn, thời hạn, chu kỳ log và cờ phân tích. |
| **3–4 · Input** | Giải thích vị trí Input, rồi tìm hoặc giải nén ZIP, đọc manifest và xác định thư mục model. |
| **5–6 · Thư viện** | Giải thích môi trường, rồi cài wheel từ Input bằng `--no-index`, kiểm tra checksum mã nguồn, dùng PyTorch có sẵn và đặt Hugging Face ở chế độ offline. |
| **7–8 · Train** | Giải thích các chế độ, rồi gọi `train_kaggle.py`, ghi `train.log`, xử lý timing hoặc resume. Chế độ `analysis` chỉ chọn run đã lưu. |
| **9–10 · Output** | Hướng dẫn lấy checkpoint và adapter, rồi in trạng thái, số bước, thời gian và link tải adapter khi có. |
| **11–12 · Diagnostics** | Giải thích cách đọc log, rồi chạy các phân tích đã bật và dựng hình. Hình của run vừa train nằm trong `analysis/figures/` của run đó. |

## 7. Notebook track những gì khi train?

| File dưới `diagnostics/` | Phép đo hoặc dữ liệu lưu |
| --- | --- |
| `modules.json` | Danh sách adapter thực tế, layer, projection, shape `[out, in]`, rank, scale và mốc trọng số dùng để so sánh. Llama 3 8B dự kiến có 160 adapter ở `q_proj`, `k_proj`, `v_proj`, `up_proj`, `down_proj` trên 32 block. |
| `metrics.csv`, `singular_values.csv` | Phổ singular values, norm Frobenius và spectral, numerical rank, stable rank, năng lượng top-1, k90/k95, norm tương đối và sai số trực chuẩn U/V. Ghi cho update `A` và `D = A − A₀` ở step 0, 1, 10, 50, mỗi 250 bước và cuối epoch/run. |
| `subspaces.csv`, `initial_factors.safetensors`, `snapshots/` | Lưu factor step 0 cho toàn bộ adapter. Với `q_proj`, `v_proj`, `down_proj` ở layer 0, 15, 31, ghi principal angles, overlap U/V, phổ lõi đã nhân scale và bốn phần năng lượng của `D` trong/ngoài span ban đầu. Mốc sâu gồm khởi tạo, gần 1% và 10% số bước, cuối epoch/run. |
| `trainer_log.csv`, `timings.csv`, `validation.json` | Loss train, loss validation, learning rate, gradient norm, thời gian logger và tập validation cố định để phân tích lại. |

`A` là update của nhánh adapter ở chế độ eval. `D` đo phần update thay đổi kể từ step 0. Khi logger xác minh base giữ nguyên qua khởi tạo, độ lệch so với pretrained `E` bằng `A`. Stable rank của `D` ở step 0 để trống vì `D = 0`.

## 8. Đánh giá và vẽ biểu đồ trên Kaggle

Xem [eval_kaggle_readme.md](eval_kaggle_readme.md) để làm từng bước từ import notebook, gắn bốn Input, chạy `smoke` đến đọc Output của `full`.

### Import notebook và gắn Input

1. Tạo một notebook mới cho đánh giá. Chọn **File → Import Notebook**, lấy [kaggle_eval_stella.ipynb](experiments/commonsense/kaggle_eval_stella.ipynb). Trong **Session options**, chọn **RTX Pro 6000** và **Internet off** với quota được cấp cho run này.
2. Mở **Input → Add Input** rồi gắn lại **Meta Llama 3 8B Base for StelLA → Transformers → 8b-hf → Version 2** và Dataset **StelLA Commonsense Offline Input**. Dataset cũ cung cấp thư viện, mã StelLA và công cụ vẽ.
3. Trong **Add Input**, tìm notebook train `notebookc78465df36` trong **Your Work** và gắn **Output của Version 1**. Thư mục run cần có `run_summary.json`, `run_config.json`, `diagnostics/` và adapter đã xuất. Trình đánh giá đọc best adapter trực tiếp từ Output hoặc từ `stella_adapter_for_colab.zip` trong Output. [Kaggle Notebooks và cách dùng Output làm Input](https://www.kaggle.com/docs/notebooks)
4. Dùng **Input → Upload → New Dataset** để tải gói benchmark (~3,75 MB). Đặt tên **StelLA Commonsense Benchmark Input**, giữ **Private** rồi gắn vào notebook. Gói có evaluator và đúng tám `test.json`, đã đối chiếu từng file với nguồn tác giả chỉ dẫn. [Gói Input benchmark](experiments/commonsense/stella_kaggle_eval_input.zip) · [Bộ test LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters/tree/816657208af4db747803f87ba40a4c71383fed7a/dataset)

Bạn chỉ cần import `.ipynb` và upload gói ZIP benchmark mới từ máy. Model base, Dataset train và Output đã có trên Kaggle. Nếu **Add Input** trả về nhiều run đã hoàn thành, sao chép đường dẫn `run_summary.json` từ Input, bỏ tên file ở cuối rồi điền vào `TRAIN_RUN_DIR`.

Nếu không tìm thấy Output của Version 1 trong **Add Input**, tải `run_summary.json`, `run_config.json`, `stella_adapter_for_colab.zip` và thư mục `diagnostics/` từ Output. Giữ các mục đó cùng cấp trong một thư mục run, upload thành Dataset riêng tư rồi gắn Dataset đó. Với hai phân tích sâu tùy chọn, giữ toàn bộ `diagnostics/` và thêm hai file adapter ở thư mục gốc của run nếu muốn chạy validation ablation.

### Chạy thử rồi chấm đủ 8 benchmark

1. Giữ `EVAL_MODE = "smoke"` và `PLOT_DIAGNOSTICS = True` trong cell code đầu tiên. `MODEL_DIR` điền sẵn thư mục Version 2 của bạn. Giữ `TRAIN_RUN_DIR = ""` nếu chỉ có một run train đã hoàn thành trong Input. Bấm **Run All**. Kết quả cần thấy là đường dẫn Output train, `Best checkpoint`, và cuối notebook báo **`completed`**, **`16/16` câu**. `smoke` kiểm tra hai câu mỗi benchmark.
2. Đổi `EVAL_MODE = "full"`, giữ `RESUME_EVAL_DIR = ""` cho lượt mới, rồi chọn **Save Version → Save & Run All**. Evaluator dùng **BF16, batch 1, 4 beams và tối đa 32 token mới** như code tác giả, nạp và merge adapter một lần cho cả tám bộ. [Script gốc của tác giả](https://github.com/SonyResearch/stella/blob/fa5d066506f0fa0c64228b4af8aa6bce43b70cee/experiments/commonsense/llama3_8b_stella.sh)
3. Mở **Output → `stella_evaluation_full_…`**. Khi hoàn thành, **gửi mình `benchmark/evaluation_summary.json`** để đối chiếu chỉ số từng benchmark và trung bình với Table 1.

| Kết quả | Nội dung |
| --- | --- |
| `benchmark/evaluation_summary.json` | `completed`, đủ **22.419/22.419 câu**, accuracy từng benchmark và `macro_accuracy_percent` là trung bình đều của tám accuracy. |
| `benchmark/eval_config.json`, `benchmark/predictions/*.jsonl` | GPU và thiết lập sinh đáp án, hash adapter, checkpoint được chọn, cùng câu trả lời, nhãn trích xuất và đúng/sai cho từng câu. |
| `figures/training_curves.png`, `figures/overview_*.png`, các hình layer 0, 15, 31 | Loss train/validation, learning rate, heatmap, phổ và biến động subspace từ log train. |
| `figures/benchmark_accuracy.png` | Biểu đồ accuracy theo benchmark cho lượt `full` đã hoàn thành. |

Với phiên 9 giờ, notebook dành 20 phút để Kaggle lưu Output. Nếu lượt chấm dừng theo thời hạn và trả `incomplete`, gắn Output của lượt đánh giá đó vào Input. Dán thư mục **`benchmark/`** cũ vào `RESUME_EVAL_DIR`, giữ `EVAL_MODE = "full"` và chạy **Save & Run All**. Notebook kiểm tra model, adapter và dữ liệu rồi tiếp tục từ câu sau kết quả cuối đã lưu. `macro_accuracy_percent` sẽ có giá trị khi cả tám benchmark hoàn thành.

### Vẽ và chạy phân tích sâu

Notebook đánh giá mặc định vẽ biểu đồ train trước khi chấm benchmark. Để chạy một phiên riêng phục vụ hình, dùng `EVAL_MODE = "plots"` và `PLOT_DIAGNOSTICS = True`. Có thể giữ RTX Pro 6000 cho các phép phân tích cần model.

- `PLOT_DIAGNOSTICS=True` vẽ heatmap stable rank, k90 và norm tương đối, đường theo step, phổ và năng lượng trong/ngoài span. `FOCUS_LAYER=15` chọn layer hiển thị trong notebook. Các hình của layer 0 và 31 cũng được lưu.
- `RUN_WEIGHT_ANALYSIS=True` cần model base. Phần này so phổ weight hiệu dụng và các hướng của update với pretrained, có baseline ngẫu nhiên và biểu đồ kiểu LoRA. Nó dùng snapshot optimizer cuối đã lưu. [LoRA §7.2–7.3, Figure 8 và Table 7](https://arxiv.org/pdf/2106.09685v2)
- `RUN_VALIDATION_ABLATION=True` cần model base và adapter trong thư mục run đã lưu. Nó dùng best adapter để đo loss, accuracy tổng và năng lượng giữ lại khi giảm rank ở chín projection. Bật thêm `RUN_ACTIVATION_METRICS` để đo update trên token validation, bỏ padding. Accuracy của tám benchmark nằm ở bảng điểm `full` của notebook đánh giá.
