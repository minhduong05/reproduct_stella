<h1 align="center">
    <p> StelLA: Subspace Learning in Low-rank Adaptation using Stiefel Manifold <br> (NeurIPS 2025 Spotlight) </p>
</h1>

[![Paper](https://img.shields.io/badge/Paper-NeurIPS%202025%20Spotlight-brightgreen)](https://arxiv.org/abs/2510.01938)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-red.svg)]()

This repository builds on the official implementation of the NeurIPS 2025 Spotlight paper
**“StelLA: Subspace Learning in Low-rank Adaptation using Stiefel Manifold”**  
by [Zhizhong Li](https://zhizhong.li/), [Sina Sajadmanesh](https://sisaman.github.io), [Jingtao Li](https://zlijingtao.github.io/), and [Lingjuan Lyu](https://sites.google.com/view/lingjuan-lyu)

[[Paper](https://arxiv.org/abs/2510.01938)] [[BibTex](#citation)]

**Kết quả tái lập trên LLaMA 3 8B** đạt **86,63%** trung bình trên tám benchmark
commonsense với seed 42, thấp hơn **0,09 điểm phần trăm** so với trung bình ba run
của paper. [Kết quả và diagnostics](#kết-quả-tái-lập-và-diagnostics) ·
[Báo cáo phân tích đầy đủ][diagnostics-report] · [StelLA, Table 1][stella-table]

## Abstract

> Low-rank adaptation (LoRA) has been widely adopted as a parameter-efficient technique for fine-tuning large-scale pre-trained models. However, it still lags behind full fine-tuning in performance, partly due to its insufficient exploitation of the geometric structure underlying low-rank manifolds. In this paper, we propose a geometry-aware extension of LoRA that uses a three-factor decomposition $USV^\top$. Analogous to the structure of singular value decomposition (SVD), it separates the adapter's input and output subspaces, $V$ and $U$, from the scaling factor $S$. Our method constrains $U$ and $V$ to lie on the Stiefel manifold, ensuring their orthonormality throughout the training. To optimize on the Stiefel manifold, we employ a flexible and modular geometric optimization design that converts any Euclidean optimizer to a Riemannian one. It enables efficient subspace learning while remaining compatible with existing fine-tuning pipelines. Empirical results across a wide range of downstream tasks, including commonsense reasoning, math and code generation, image classification, and image generation, demonstrate the superior performance of our approach against the recent state-of-the-art variants of LoRA.

## Installation

StelLA extends the Hugging Face PEFT API. Install PEFT and then install this
package from the repository root:

```bash
pip install git+https://github.com/SonyResearch/stella
```

For the commonsense reasoning experiment environment, see
[`experiments/commonsense/README.md`](experiments/commonsense/README.md).

To work with this repository's reproduction tools, clone this repository and run
`pip install -e .` from the repository root.

## Usage

StelLA is designed to feel like LoRA in PEFT while replacing the usual two-factor
LoRA adapter with a geometry-aware three-factor adapter, `U S V^T`. The `U` and
`V` factors are constrained to the Stiefel manifold, so training must run the
StelLA optimizer hooks around every optimizer update.

### 1. Import StelLA before creating or loading PEFT adapters

Importing `stella` registers StelLA with PEFT and patches PEFT save/load support:

```python
import stella  # registers the STELLA PEFT type
```

If you import only the classes directly, the patching still happens:

```python
from stella import StellaConfig, StellaTrainer
```

### 2. Create a StelLA adapter

Use `StellaConfig` with PEFT's standard `get_peft_model` function:

```python
from peft import get_peft_model
from stella import StellaConfig

config = StellaConfig(
    r=32,
    lora_alpha=64,
    target_modules=["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    stella_retraction="polar",
    stella_diag_s=True,
    init_lora_weights=True,
)

model = get_peft_model(base_model, config)
model.print_trainable_parameters()
```

The most important options are:

| Option | Description |
| --- | --- |
| `r` | StelLA rank, analogous to LoRA rank. |
| `lora_alpha` | Adapter scaling factor. |
| `target_modules` | Module names or a regex identifying layers to adapt. Use the same style as PEFT LoRA configs, for example `["q_proj", "v_proj"]` for many decoder-only LMs. |
| `stella_retraction` | Retraction used after optimizer updates. Supported values are `"polar"` and `"exp_map"`. `"polar"` is the default. |
| `stella_diag_s` | If `True`, uses a diagonal `S` factor. |
| `stella_grad_scaling` | If `True`, scales manifold updates using the model hidden size. A float can be provided as a custom scaling factor. |
| `init_lora_weights` | Initialization for the StelLA factors. Use `True` for the default initialization, or one of the explicit initialization modes supported by `StellaConfig`. |

For the complete set of configuration options and accepted values, see
[`stella/tuner/config.py`](stella/tuner/config.py).

### 3. Train with `StellaTrainer`

When using Hugging Face `Trainer`, replace it with `StellaTrainer`. It installs
the optimizer pre-step and post-step hooks that convert Euclidean gradients to
Riemannian gradients and retract `U` and `V` back to the Stiefel manifold after
each update:

```python
from stella import StellaTrainer
from transformers import TrainingArguments

trainer = StellaTrainer(
    model=model,
    args=TrainingArguments(
        output_dir="outputs/stella-run",
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=5e-4,
        num_train_epochs=3,
        optim="adamw_torch",
        save_safetensors=False,
    ),
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
)

trainer.train()
```

`StellaTrainer` also excludes the Stiefel-constrained `U` and `V` factors from
weight decay.

### 4. Training with a custom loop

If you do not use `StellaTrainer`, call the model hooks once per optimizer
update:

```python
for batch in dataloader:
    loss = model(**batch).loss
    loss.backward()

    model.pre_optimizer_step()
    optimizer.step()
    model.post_optimizer_step()

    optimizer.zero_grad(set_to_none=True)
    scheduler.step()
```

With gradient accumulation, call the hooks only on steps where `optimizer.step()`
is executed.

### 5. Save, load, and merge adapters

StelLA adapters use the normal PEFT checkpoint APIs after `stella` has been
imported:

```python
model.save_pretrained("outputs/stella-adapter")
```

```python
import stella  # required before loading a STELLA adapter
from peft import PeftModel
from transformers import AutoModelForCausalLM

base_model = AutoModelForCausalLM.from_pretrained(base_model_name)
model = PeftModel.from_pretrained(base_model, "outputs/stella-adapter")
```

For inference, you can merge the adapter into the base model:

```python
merged_model = model.merge_and_unload()
```

## Experiments

Reproducible experiment scripts are available under [`experiments/`](experiments).
For example, the commonsense reasoning setup provides an environment file, data
layout instructions, a fine-tuning script, and evaluation commands.

### Notebook và tệp tái lập

| Công việc | Tài liệu và tệp |
| --- | --- |
| Fine-tune LLaMA 3 8B trên Commonsense_170k | [Notebook train](experiments/commonsense/kaggle_train_stella.ipynb) · [Hướng dẫn train][train-guide] · [Runner train](experiments/commonsense/tools/train_kaggle.py) |
| Chấm đủ tám benchmark và vẽ diagnostics | [Notebook đánh giá](experiments/commonsense/kaggle_eval_stella.ipynb) · [Hướng dẫn đánh giá][eval-guide] · [Gói Input benchmark](experiments/commonsense/stella_kaggle_eval_input.zip) |
| Đọc kết quả hoặc kiểm tra từng câu | [Báo cáo đầy đủ][diagnostics-report] · [Bảng điểm][run-summary] · [Cấu hình đánh giá][run-config] · [Dự đoán từng câu][run-predictions] · [Toàn bộ biểu đồ][run-figures] |

Notebook train offline cần model LLaMA 3 8B base và gói Input train trên Kaggle.
Notebook đánh giá dùng thêm adapter đã xuất và thư mục `diagnostics/` từ Output
train. Với Output train đã lưu, đặt `EVAL_MODE = "plots"` và
`PLOT_DIAGNOSTICS = True` để vẽ lại các hình diagnostics trên CPU. Dữ liệu benchmark
đến từ LLM-Adapters, theo giấy phép ODC-By đi kèm gói Input. [Hướng dẫn train][train-guide] ·
[Hướng dẫn đánh giá][eval-guide] · [Dữ liệu LLM-Adapters][benchmark-source]

## Kết quả tái lập và diagnostics

### Accuracy trên tám benchmark

![Accuracy trên tám benchmark commonsense, seed 42][fig-accuracy]

Accuracy dùng adapter từ **`checkpoint-31800`**, được chọn theo validation loss.
Trung bình tính đều theo benchmark. Cột paper là trung bình ba run của StelLA
trên LLaMA 3 8B. [Bảng điểm][run-summary] · [Cấu hình đánh giá][run-config] ·
[StelLA, Table 1][stella-table]

| Benchmark | Số câu đúng / tổng | Seed 42 | Paper | Chênh lệch (điểm %) |
| --- | ---: | ---: | ---: | ---: |
| BoolQ | 2.507 / 3.270 | 76,67% | 75,91% | +0,76 |
| PIQA | 1.637 / 1.838 | 89,06% | 89,86% | −0,80 |
| SocialIQA | 1.595 / 1.954 | 81,63% | 81,68% | −0,05 |
| HellaSwag | 9.695 / 10.042 | 96,54% | 96,41% | +0,13 |
| WinoGrande | 1.114 / 1.267 | 87,92% | 87,82% | +0,10 |
| ARC-Easy | 2.195 / 2.376 | 92,38% | 91,98% | +0,40 |
| ARC-Challenge | 966 / 1.172 | 82,42% | 82,34% | +0,08 |
| OpenBookQA | 432 / 500 | 86,40% | 87,80% | −1,40 |
| **Trung bình đều** | **22.419 câu đã chấm** | **86,63%** | **86,72%** | **−0,09** |

Khi chấm lại 22.419 dự đoán từ JSONL, số câu đúng khớp trên cả tám bộ. Với BoolQ,
450 câu nhãn `false` được dự đoán thành `true` và 313 câu sai theo chiều ngược lại.
OpenBookQA có chênh lệch tuyệt đối lớn nhất với paper, với 68 câu sai trên 500
câu. Kết quả chỉ phản ánh seed 42. [Dự đoán từng câu][run-predictions]

### Cấu hình và các mốc đo

![Train loss, validation loss và learning rate theo optimizer step][fig-training]

Run train trên **Commonsense_170k** trong **3 epoch**, dùng rank 32, alpha 64, batch
hiệu dụng 16, BF16, khởi tạo `rando`, polar retraction và lõi `S` đặc
(`stella_diag_s=False`). Có **160 adapter** ở năm projection `q_proj`, `k_proj`,
`v_proj`, `up_proj` và `down_proj` trên 32 decoder layer, với **56.786.944** tham
số trainable (0,7022%). Các phép đo phổ và subspace chi tiết theo dõi `q_proj`,
`v_proj` và `down_proj` ở layer 0, 15 và 31. [Runner train](experiments/commonsense/tools/train_kaggle.py) ·
[Thiết lập phép đo][diagnostics-report]

Learning rate warmup 500 bước đến $5\times10^{-4}$ rồi giảm tuyến tính. Train
loss giảm nhanh ở đầu run rồi chậm dần. Validation loss trên 120 mẫu giảm về
cuối run và được ghi mỗi 200 bước. Giá trị thấp nhất được ghi nhận là
**0,85444 ở bước 31.800**, mốc của bảng accuracy. Các hình diagnostics cuối run
lấy snapshot ở **bước 31.932**, trước khi Trainer nạp lại best checkpoint.
Các snapshot chi tiết nằm ở bước **0, 319, 3.193, 10.644, 21.288 và 31.932**.
[Cấu hình đánh giá][run-config] · [Logger diagnostics](experiments/commonsense/tools/stella_diagnostics.py)

Adapter tại bước $t$ là $A_t = 2U_tS_tV_t^\top$. Với khởi tạo của run này,
weight gốc giữ nguyên nên thay đổi so với pretrained bằng $A_t$. Phần thay
đổi so với lúc bắt đầu train là $D_t=A_t-A_0$, có thể có tới 64 mode. Ở bước 0,
$A_0$ có 32 singular value xấp xỉ 2 và $\lVert A_0\rVert_F\approx11{,}31$.
$D_0=0$, nên các tỷ phần năng lượng chuẩn hóa theo $D_0$ được để trống.
[Thiết lập phép đo][diagnostics-report]

### Phổ và độ lớn của update

![Heatmap stable rank của A và D tại bước 31.932][fig-rank]

| Phép đo | Quan sát ở bước 31.932 |
| --- | --- |
| [Stable rank][fig-rank], $\lVert M\rVert_F^2/\sigma_1^2$ | $D$ thường có stable rank cao hơn $A$, rõ nhất ở `up_proj` và `down_proj`. |
| [k90][fig-k90], số singular value tối thiểu giữ 90% năng lượng $\sum_i \sigma_i^2$ | $D$ thường cần nhiều mode hơn $A$. Giá trị thấp cho biết phổ tập trung năng lượng vào ít mode. |
| [Relative Frobenius][fig-relative], $\lVert M\rVert_F/\lVert W_{\mathrm{pre}}\rVert_F$ | Với $D$ của `v_proj`, tỷ số xấp xỉ 0,85 ở L0, 0,62 ở L15 và 0,36 ở L31. |

![Quỹ đạo norm, stable rank, trực chuẩn và overlap ở layer 15][fig-track-15]

Ở L15 `v_proj`, Frobenius norm của $A_t$ giảm rõ rệt trong khi norm của $D_t$
duy trì gần độ lớn của $A_0$. Các đường ở layer 0, 15 và 31 cho thấy sai số trực
chuẩn của $U,V$, đo bằng $\lVert U^\top U-I\rVert_F/\sqrt r$ và công thức tương
tự cho $V$, chủ yếu ở bậc $10^{-7}$ đến $10^{-6}$. [Quỹ đạo L0][fig-track-0] ·
[Quỹ đạo L15][fig-track-15] · [Quỹ đạo L31][fig-track-31]

### Hai không gian dịch chuyển và lõi S tập trung phổ theo độ sâu

![Phổ của A, D và lõi S cùng drift ở L15 q_proj][fig-spectra-15q]

Drift của không gian đầu ra là $1-\lVert U_0^\top U_t\rVert_F^2/r$, tính tương tự
cho không gian đầu vào $V$. Ở L15 `q_proj`, drift của cả hai span xấp xỉ **0,87**
ở bước 3.193 và tiến sát 1 ở cuối run. Ở L31 `down_proj`, drift cuối của $V$ khoảng
0,97 và của $U$ khoảng 0,93. Sai số trực chuẩn đo quan hệ giữa các cột của một basis.
Drift đo thay đổi của cả span qua thời gian. [Phổ và drift ở L15 q_proj][fig-spectra-15q] ·
[Phổ và drift ở L31 down_proj][fig-spectra-31down]

Với $U,V$ trực chuẩn, phổ khác 0 của $A_t$ trùng phổ của lõi $2S_t$. Bảng dưới
ghi k90 của lõi ở bước 0 và bước 31.932. Các cột hình ghép phổ và drift với năng
lượng trong và ngoài span khởi tạo cho từng module.

| Layer | Projection | k90 đầu → cuối | Phổ và drift | Năng lượng của D |
| ---: | --- | ---: | --- | --- |
| 0 | `q_proj` | 29 → 26 | [Phổ][fig-spectra-0q] | [Năng lượng][fig-energy-0q] |
| 0 | `v_proj` | 29 → 21 | [Phổ][fig-spectra-0v] | [Năng lượng][fig-energy-0v] |
| 0 | `down_proj` | 29 → 28 | [Phổ][fig-spectra-0down] | [Năng lượng][fig-energy-0down] |
| 15 | `q_proj` | 29 → 27 | [Phổ][fig-spectra-15q] | [Năng lượng][fig-energy-15q] |
| 15 | `v_proj` | 29 → 27 | [Phổ][fig-spectra-15v] | [Năng lượng][fig-energy-15v] |
| 15 | `down_proj` | 29 → 28 | [Phổ][fig-spectra-15down] | [Năng lượng][fig-energy-15down] |
| 31 | `q_proj` | 29 → 24 | [Phổ][fig-spectra-31q] | [Năng lượng][fig-energy-31q] |
| 31 | `v_proj` | 29 → 25 | [Phổ][fig-spectra-31v] | [Năng lượng][fig-energy-31v] |
| 31 | `down_proj` | 29 → 12 | [Phổ][fig-spectra-31down] | [Năng lượng][fig-energy-31down] |

`down_proj` giữ 90% năng lượng với **12 mode ở L31**, so với **28 mode ở L0 và
L15**. Mức tập trung cũng thay đổi trong từng layer. Ở L15 `v_proj`, k90 giảm
xuống 23 cuối epoch đầu rồi lên lại 27 cuối run, dù norm của adapter cuối nhỏ hơn
nhiều so với ban đầu. [Phổ L31 down_proj][fig-spectra-31down] ·
[Phổ L15 v_proj][fig-spectra-15v] · [Quỹ đạo L15][fig-track-15]

### Vì sao năng lượng của D tập trung lại trong span khởi tạo?

![Bốn thành phần năng lượng của D ở L15 q_proj][fig-energy-15q]

Đặt $P=U_0U_0^\top$ và $Q=V_0V_0^\top$ là hai phép chiếu vào span khởi tạo. Hình
chia năng lượng Frobenius bình phương của $D_t$ thành bốn phần tương ứng với
$PD_tQ$, $PD_t(I-Q)$, $(I-P)D_tQ$ và $(I-P)D_t(I-Q)$. Ở L15 `q_proj`, các phần
xấp xỉ **9%, 42%, 46%, 3%** tại bước 319. Đến cuối run, riêng khối nằm trong cả
hai span chiếm khoảng **89%**. Tỷ lệ này đạt khoảng 83% ở L15 `down_proj` và gần
99–100% ở cả ba `v_proj`. Các tỷ lệ được đọc xấp xỉ từ hình.
[Năng lượng L15 q_proj][fig-energy-15q] · [Năng lượng L15 down_proj][fig-energy-15down] ·
[Báo cáo đầy đủ][diagnostics-report]

Vì $PA_0Q=A_0$, ta có $PD_tQ=PA_tQ-A_0$. Khi hai span của $A_t$ đã dịch xa span
khởi tạo, phần $PA_tQ$ có thể nhỏ và $-A_0$ vẫn đóng góp trọn vào khối này. Với
L15 `q_proj`, lấy norm của $A_0$ và $A_t$ cuối khoảng 11,3 và 4. Trong xấp xỉ hai
span cũ và mới trực giao ở cả hai phía, tỷ phần năng lượng trong khối $PD_tQ$ là
$11{,}3^2/(11{,}3^2+4^2)\approx89\%$. Cùng cách diễn giải, cụm singular value của
$D_t$ quanh 2 và điểm gãy sau mode 32 phù hợp với 32 mode của $A_0$.
[Quỹ đạo L15][fig-track-15] · [Phổ L15 q_proj][fig-spectra-15q] ·
[Năng lượng L15 q_proj][fig-energy-15q]

### Phạm vi kết quả và các phép đo bổ sung

Output hiện có gồm benchmark của adapter đầy đủ và diagnostics về trọng số
adapter. Đo overlap với các hướng top-k của pretrained và baseline ngẫu nhiên
cần chạy `RUN_WEIGHT_ANALYSIS` trên snapshot optimizer cuối. Để kiểm tra chất
lượng khi giảm rank, `RUN_VALIDATION_ABLATION` dùng best adapter và can thiệp vào
chín projection đã chọn trên 120 mẫu validation. Bật thêm
`RUN_ACTIVATION_METRICS` để đo norm tương đối và cosine trên các token bỏ
padding. Bảng kết quả hiện tại chưa có số liệu từ các phép đo bổ sung này.
[Hướng dẫn đánh giá][eval-guide] · [Báo cáo đầy đủ][diagnostics-report]

## Citation

If you find this code useful in your research, please consider citing.

```bibtex
@inproceedings{li2025stella,
  title={StelLA: Subspace Learning in Low-rank Adaptation using Stiefel Manifold},
  author={Li, Zhizhong and Sajadmanesh, Sina and Li, Jingtao and Lyu, Lingjuan},
  booktitle={Advances in Neural Information Processing Systems},
  publisher = {Curran Associates, Inc.},
  volume = {38},
  year={2025}
}
```

[diagnostics-report]: stella_diagnostics_analysis.md
[stella-table]: https://arxiv.org/html/2510.01938v2#S5.SS1
[benchmark-source]: https://github.com/AGI-Edgerunners/LLM-Adapters/tree/816657208af4db747803f87ba40a4c71383fed7a/dataset
[train-guide]: train_analyze_readme.md
[eval-guide]: eval_kaggle_readme.md
[run-summary]: results/stella_evaluation_full_20261128_034618_277989/benchmark/evaluation_summary.json
[run-config]: results/stella_evaluation_full_20261128_034618_277989/benchmark/eval_config.json
[run-predictions]: results/stella_evaluation_full_20261128_034618_277989/benchmark/predictions/
[run-figures]: results/stella_evaluation_full_20261128_034618_277989/figures/
[fig-accuracy]: results/stella_evaluation_full_20261128_034618_277989/figures/benchmark_accuracy.png
[fig-training]: results/stella_evaluation_full_20261128_034618_277989/figures/training_curves.png
[fig-rank]: results/stella_evaluation_full_20261128_034618_277989/figures/overview_stable_rank.png
[fig-k90]: results/stella_evaluation_full_20261128_034618_277989/figures/overview_k90.png
[fig-relative]: results/stella_evaluation_full_20261128_034618_277989/figures/overview_relative_frobenius.png
[fig-track-0]: results/stella_evaluation_full_20261128_034618_277989/figures/trajectory_layer_00.png
[fig-track-15]: results/stella_evaluation_full_20261128_034618_277989/figures/trajectory_layer_15.png
[fig-track-31]: results/stella_evaluation_full_20261128_034618_277989/figures/trajectory_layer_31.png
[fig-spectra-0q]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L0_q_proj.png
[fig-spectra-0v]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L0_v_proj.png
[fig-spectra-0down]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L0_down_proj.png
[fig-spectra-15q]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L15_q_proj.png
[fig-spectra-15v]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L15_v_proj.png
[fig-spectra-15down]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L15_down_proj.png
[fig-spectra-31q]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L31_q_proj.png
[fig-spectra-31v]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L31_v_proj.png
[fig-spectra-31down]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L31_down_proj.png
[fig-energy-0q]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L0_q_proj.png
[fig-energy-0v]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L0_v_proj.png
[fig-energy-0down]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L0_down_proj.png
[fig-energy-15q]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L15_q_proj.png
[fig-energy-15v]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L15_v_proj.png
[fig-energy-15down]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L15_down_proj.png
[fig-energy-31q]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L31_q_proj.png
[fig-energy-31v]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L31_v_proj.png
[fig-energy-31down]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L31_down_proj.png
