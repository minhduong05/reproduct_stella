# Đánh giá và vẽ biểu đồ StelLA trên Kaggle

Dùng **RTX Pro 6000** và **Internet off** để chấm best adapter từ run train **Version 1, seed 42**. Notebook đọc kết quả train đã lưu để vẽ biểu đồ và chấm tám benchmark commonsense. [Notebook đánh giá](experiments/commonsense/kaggle_eval_stella.ipynb)

## 1. Import notebook và chuẩn bị phiên

1. Mở một notebook Kaggle mới dành cho đánh giá. Trong editor chọn **File → Import Notebook** và chọn [kaggle_eval_stella.ipynb](experiments/commonsense/kaggle_eval_stella.ipynb) từ máy.
2. Kiểm tra cell đầu có tiêu đề **Đánh giá và phân tích StelLA trên Kaggle**. Có thể đặt tên notebook `StelLA Llama 3 8B - Commonsense Eval`.
3. Mở **Session options**. Chọn **GPU RTX Pro 6000**, **Internet off** và **Pin to original environment** như khi train. Dùng quota GPU được cấp cho lượt đánh giá này.

## 2. Gắn đủ bốn Input

| Input | Thao tác trong editor |
| --- | --- |
| **LLaMA 3 8B base** | **Add Input → Models → Your Work**. Gắn **Meta Llama 3 8B Base for StelLA → Transformers → 8b-hf → Version 2**. |
| **StelLA Commonsense Offline Input** | **Add Input → Datasets → Your Work**. Gắn Dataset đã dùng khi train để lấy wheel offline, mã StelLA và công cụ vẽ. |
| **Output train Version 1** | Trong **Add Input → Your Work**, tìm notebook train `notebookc78465df36` và gắn Output của **Version 1**. Thư mục run có tên `stella_full_seed42_diagnostics_…`. |
| **StelLA Commonsense Benchmark Input** | **Input → Upload → New Dataset**. Chọn `stella_kaggle_eval_input.zip` (~3,75 MB), đặt tên **StelLA Commonsense Benchmark Input**, chọn **Private** rồi bấm **Create**. Nếu Dataset đã tạo, gắn lại qua **Add Input → Datasets → Your Work**. [Gói Input benchmark](experiments/commonsense/stella_kaggle_eval_input.zip) |

Bạn import file `.ipynb` và upload gói ZIP benchmark mới từ máy. Ba Input còn lại đều có thể gắn từ Kaggle. Kaggle có thể hiển thị gói benchmark dưới dạng ZIP hoặc thư mục đã giải nén chứa `stella_eval_manifest.json`. [Hướng dẫn gắn Kaggle Notebook Output](https://www.kaggle.com/docs/notebooks)

Mở cây **Output train** trong panel Input và kiểm tra thư mục run có `run_summary.json`, `run_config.json`, `diagnostics/` và best adapter. Notebook nhận cặp `adapter_config.json` và `adapter_model.safetensors` hoặc `.bin` ở thư mục run. Nếu chỉ có `stella_adapter_for_colab.zip`, notebook lấy adapter từ gói đó.

Nếu không tìm thấy notebook train trong **Add Input**, tải ba file `run_summary.json`, `run_config.json`, `stella_adapter_for_colab.zip` cùng thư mục `diagnostics/` từ Output train. Đặt tất cả trong cùng một thư mục run. Upload thư mục đó dưới dạng **Private Dataset** rồi gắn vào notebook đánh giá.

## 3. Chạy `smoke` để kiểm tra nạp model, vẽ hình và chấm thử

Trong **cell code đầu tiên**, bắt đầu bằng `import hashlib`, kiểm tra các dòng sau. `MODEL_DIR` đã điền theo đúng đường dẫn Version 2 bạn dùng lúc train.

```python
EVAL_MODE = "smoke"
MODEL_DIR = "/kaggle/input/models/minhmit146/meta-llama-3-8b-base-for-stella/transformers/8b-hf/2"
TRAIN_RUN_DIR = ""
RESUME_EVAL_DIR = ""
PLOT_DIAGNOSTICS = True
FOCUS_LAYER = 15
RUN_WEIGHT_ANALYSIS = False
RUN_VALIDATION_ABLATION = False
RUN_ACTIVATION_METRICS = False
```

- `TRAIN_RUN_DIR = ""` để notebook tự tìm khi Input chỉ có một run `full` đã hoàn thành. Nếu notebook tìm thấy nhiều run, vào cây Input, sao chép đường dẫn `run_summary.json` của **Version 1**, bỏ `/run_summary.json` ở cuối rồi dán phần thư mục vào `TRAIN_RUN_DIR`.
- Nếu Kaggle hiện `Adding data`, chờ mount Input xong. Bấm **Run All** trong editor để chạy các cell từ đầu.

| Nơi xem | Kết quả cần thấy |
| --- | --- |
| Cell Settings | `Chế độ: smoke` và `NVIDIA RTX PRO 6000 Blackwell Server Edition`. |
| Cell Input | Đúng thư mục Output train Version 1, `Best checkpoint`, `Best validation loss` và `Đã sẵn sàng dùng thư viện offline.` |
| Cell vẽ hình | `Thư mục hình` và các ảnh như `training_curves.png`, `overview_stable_rank.png`. |
| Cell chấm benchmark | `Trạng thái: completed` và `Câu đã chấm: 16/16`. Bảng có tám benchmark, mỗi bộ hai câu. |

Điểm trên 16 câu dùng để kiểm tra luồng chạy. Nếu `smoke` dừng ở một cell, gửi tên cell và đoạn lỗi đầu tiên trong traceback. Nếu chạy thành công, chỉ cần gửi ảnh cell tổng kết nếu bạn muốn mình kiểm tra trước khi chạy `full`.

Transformers có thể báo `do_sample=False` khi đọc các tham số `temperature`, `top_p` và `top_k` từ evaluator gốc. Evaluator dùng beam search. Kiểm tra kết quả bằng `completed` và `16/16` ở cuối notebook.

## 4. Chạy `full` và lưu Output

1. Từ cấu hình `smoke` đã qua, đổi `EVAL_MODE = "full"`. Giữ `PLOT_DIAGNOSTICS = True` để version mới lưu cả hình train lẫn biểu đồ benchmark. Giữ `RESUME_EVAL_DIR = ""` khi bắt đầu lần chấm đầy đủ.
2. Giữ `SESSION_LIMIT_HOURS = 9` nếu phiên được cấp 9 giờ. `RESERVE_MINUTES = 20` dành thời gian cho Kaggle lưu Output. Chỉnh giới hạn nếu phiên mới được cấp thời lượng khác.
3. Sau khi xem xong kết quả `smoke`, bấm **Stop session** nếu phiên draft còn mở. Sau đó chọn **Save Version → Save & Run All (Commit)**, đặt tên ví dụ `StelLA Commonsense Eval - Seed 42`, giữ **Run with GPU for this session** rồi bấm **Save**. Khi version lên **Running**, có thể đóng tab hoặc tắt máy. [Kaggle xác nhận cách chạy nền](https://www.kaggle.com/general/232625)
4. Mở **Logs** của version đánh giá, kiểm tra `Chế độ: full` và GPU thực tế. Evaluator dùng **BF16, batch 1, 4 beams, tối đa 32 token mới** và cách trích xuất đáp án của tác giả. Log in tiến độ mỗi 100 câu đang chấm và accuracy sau khi xong từng benchmark. [Script đánh giá của tác giả](https://github.com/SonyResearch/stella/blob/fa5d066506f0fa0c64228b4af8aa6bce43b70cee/experiments/commonsense/tools/evaluate_commonsense.py)

Khi xong, vào **Output → `stella_evaluation_full_…`**. Xác nhận **`completed`**, **`22,419/22,419`** và có dòng **Trung bình 8 benchmark**. Gửi mình **`benchmark/evaluation_summary.json`** để đối chiếu với Table 1. Paper báo trung bình qua ba run, còn bảng của bạn dùng run seed 42. [StelLA, Table 1](https://arxiv.org/html/2510.01938v2#S5.SS1)

| File trong Output | Nội dung |
| --- | --- |
| `benchmark/evaluation_summary.json` | Số câu và accuracy từng benchmark, cùng `macro_accuracy_percent` là trung bình đều của tám accuracy. |
| `benchmark/eval_config.json` | Thông tin GPU, cấu hình sinh đáp án, best checkpoint và dấu kiểm tra model, adapter, test set. |
| `benchmark/predictions/*.jsonl` | Đáp án model sinh ra, nhãn trích xuất, nhãn chuẩn và cờ đúng/sai cho từng câu. |
| `figures/benchmark_accuracy.png` | Biểu đồ accuracy theo benchmark sau khi `full` hoàn thành. |
| `figures/training_curves.png` | Đường train loss, validation loss và learning rate từ run train. |
| `figures/overview_*.png`, `trajectory_layer_*.png`, `spectra_*.png` | Heatmap theo layer, quỹ đạo subspace và phổ singular values. Hình chi tiết dùng layer 0, 15 và 31 khi log có đủ. |

## 5. Tiếp tục nếu `full` dừng theo thời hạn

Nếu `evaluation_summary.json` báo `incomplete`, gắn **Output của version đánh giá vừa chạy** vào **Add Input**. Giữ bốn Input ở mục 2 và `EVAL_MODE = "full"`. Đặt `RESUME_EVAL_DIR` thành thư mục **`benchmark/`** của version cũ, tức thư mục chứa `eval_config.json` và `predictions/`. Chọn **Save Version → Save & Run All**. Notebook kiểm tra đúng model, adapter và dữ liệu rồi tiếp tục từ các câu đã lưu.

## 6. Chỉ vẽ hình hoặc chạy phân tích sâu

Dùng `EVAL_MODE = "plots"` và `PLOT_DIAGNOSTICS = True` để vẽ lại từ `diagnostics/` của Output train. Các hình cơ bản có thể vẽ bằng CPU từ Dataset offline và Output train. Giữ RTX Pro 6000 nếu bật một trong các phân tích dùng model dưới đây.

| Cờ | Tạo thêm |
| --- | --- |
| `RUN_WEIGHT_ANALYSIS = True` | Phổ weight hiệu dụng, các hướng so với pretrained và baseline ngẫu nhiên, từ snapshot optimizer cuối. |
| `RUN_VALIDATION_ABLATION = True` | Bảng và hình thay đổi loss, accuracy và năng lượng giữ lại khi giảm rank trên chín projection, dùng best adapter. Cần hai file adapter ở thư mục gốc của run. |
| `RUN_ACTIVATION_METRICS = True` | Thêm phép đo trên token validation. Bật cùng `RUN_VALIDATION_ABLATION`. |

## 7. Từng cell làm gì

| Cell | Nội dung |
| --- | --- |
| **1–2** | Giới thiệu và Settings. Chọn mode, GPU, đường dẫn, thời hạn và cờ vẽ. |
| **3–4** | Tìm Output train đủ 31.932 bước, chuẩn bị adapter, kiểm tra gói Input và cài wheel offline. |
| **5–6** | Đọc diagnostics đã lưu, vẽ hình train và chạy các phân tích sâu được bật. |
| **7–8** | Chấm benchmark, lưu dự đoán và bảng điểm, vẽ biểu đồ accuracy sau `full`. |
