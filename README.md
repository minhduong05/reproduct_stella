# Tái lập StelLA trên LLaMA 3 8B

Run StelLA với **seed 42** đạt **86,63%** accuracy trung bình trên tám benchmark commonsense, với **22.419 câu** đã chấm. Điểm trung bình thấp hơn **0,09 điểm phần trăm** so với StelLA trong paper. [Bảng điểm của run][run-summary] · [StelLA, Table 1][paper-table]

## Kết quả tái lập

Bảng giữ thứ tự phương pháp và các cột của khối **LLaMA3-8B** trong Table 1. Tám hàng từ paper là trung bình của ba run. Hàng màu xanh là run seed 42 của repo tại `checkpoint-31800`. `Params (%)` là tỷ lệ tham số huấn luyện được. `Avg.` là trung bình đều của tám accuracy. [Table 1][paper-table] · [Cấu hình đánh giá][eval-config]

![Bảng so sánh tám phương pháp của Table 1 và run StelLA seed 42 trên LLaMA3-8B][comparison-image]

**In đậm** là điểm cao nhất và <ins>gạch chân</ins> là điểm cao thứ hai trong từng cột accuracy của bảng.

<details>
<summary>Xem số liệu dạng văn bản</summary>

| Method | Params (%) | BoolQ | PIQA | SIQA | HellaS. | WinoG. | ARC-e | ARC-c | OBQA | Avg. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA | 0.700 | 75.16 | 88.14 | 80.18 | 95.41 | 86.74 | 90.84 | 78.70 | <ins>87.00</ins> | 85.27 |
| DoRA | 0.710 | 75.38 | 88.01 | 79.94 | 95.35 | 86.29 | 90.54 | 79.69 | 86.07 | 85.16 |
| PiSSA | 0.700 | 74.67 | 88.12 | 80.50 | 94.98 | 85.22 | 90.15 | 78.87 | 85.60 | 84.76 |
| OLoRA | 0.700 | 74.41 | 87.68 | 79.55 | 94.79 | 85.40 | 90.04 | 78.24 | 85.00 | 84.39 |
| TriLoRA | 0.702 | 73.09 | 86.64 | 78.64 | 93.40 | 82.88 | 87.76 | 75.26 | 84.30 | 82.74 |
| MoSLoRA | 0.702 | 74.88 | 88.43 | 80.31 | 95.50 | 86.26 | 90.00 | 79.86 | 85.80 | 85.13 |
| ScaledAdamW | 0.700 | 75.24 | 88.57 | 80.21 | 95.81 | 85.11 | 91.09 | 80.55 | 86.60 | 85.40 |
| StelLA (paper) | 0.702 | <ins>75.91</ins> | **89.86** | **81.68** | <ins>96.41</ins> | <ins>87.82</ins> | <ins>91.98</ins> | <ins>82.34</ins> | **87.80** | **86.72** |
| **StelLA (seed 42)** | 0.702 | **76.67** | <ins>89.06</ins> | <ins>81.63</ins> | **96.54** | **87.92** | **92.38** | **82.42** | 86.40 | <ins>86.63</ins> |

</details>

Run seed 42 cao hơn StelLA trong paper ở **5/8 benchmark**. Chênh lệch lớn nhất theo hai chiều là **+0,76 điểm** ở BoolQ và **−1,40 điểm** ở OpenBookQA. So với **ScaledAdamW**, baseline có điểm trung bình cao nhất trong Table 1 (**85,40%**), run seed 42 cao hơn **1,23 điểm phần trăm**. [Bảng điểm của run][run-summary] · [Table 1][paper-table]

## Thiết lập thí nghiệm

- Fine-tune LLaMA 3 8B base trên Commonsense_170k trong 3 epoch với AdamW, rank 32, alpha 64, batch hiệu dụng 16, dropout 0,05 và BF16. Adapter được gắn vào `q_proj`, `k_proj`, `v_proj`, `up_proj` và `down_proj`, với **56.786.944 tham số huấn luyện được**. [Cấu hình train][train-config] · [Notebook train][train-notebook]
- Chọn `checkpoint-31800` theo validation loss thấp nhất (**0,85444**), sau đó chấm tám bộ test với BF16, batch 1, 4 beams và tối đa 32 token mới. [Tóm tắt train][train-summary] · [Cấu hình đánh giá][eval-config] · [Notebook đánh giá][eval-notebook]

Repo này dựa trên mã nguồn của Zhizhong Li, Sina Sajadmanesh, Jingtao Li và Lingjuan Lyu. [Mã nguồn StelLA](https://github.com/SonyResearch/stella) · [Giấy phép Apache 2.0](LICENSE)

[paper-table]: https://arxiv.org/html/2510.01938v2#S5.SS1
[comparison-image]: docs/figures/llama3_8b_table1_comparison.png
[run-summary]: results_eval/stella_evaluation_full_20261128_034618_277989/benchmark/evaluation_summary.json
[eval-config]: results_eval/stella_evaluation_full_20261128_034618_277989/benchmark/eval_config.json
[train-config]: results_fine-tune/stella_full_seed42_diagnostics_20261127_150759_574469/run_config.json
[train-summary]: results_fine-tune/stella_full_seed42_diagnostics_20261127_150759_574469/run_summary.json
[train-notebook]: experiments/commonsense/kaggle_train_stella.ipynb
[eval-notebook]: experiments/commonsense/kaggle_eval_stella.ipynb
