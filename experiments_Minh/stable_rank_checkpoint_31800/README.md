# StelLA cập nhật những hướng nào trong LLaMA 3 8B?

Ở `checkpoint-31800`, **135/160** ma trận thay đổi stable rank toàn cục trong khoảng **±1%**. Trong các hướng kỳ dị của chính $\Delta W$, chuẩn Frobenius sau cộng lại bằng **7,68 lần** chuẩn nền ở trung vị. Hai phép đo cho thấy tác động của cùng một cập nhật ở hai phạm vi khác nhau. Phân tích dùng seed 42 và bao phủ cả 32 layer của năm projection `k`, `v`, `q`, `up`, `down`. [Tóm tắt run](../../results_fine-tune/stella_full_seed42_diagnostics_20261127_150759_574469/run_summary.json)

## So sánh ba cơ sở theo Table 7

![Bảng theo Table 7 so sánh chuẩn chiếu của W0 lên hướng cập nhật, top 32 hướng của W0 và hướng ngẫu nhiên, kèm chuẩn trong không gian cập nhật sau khi cộng](table7_stella.png)

Ba cột đầu chiếu **cùng một** ma trận pretrained $W_0$ lên ba cặp cơ sở 32 chiều. Cột **Hướng của $\Delta W$** cho biết $W_0$ có bao nhiêu tín hiệu trong các hướng mà adapter cập nhật. **Top 32 của $W_0$** cho thấy chuẩn lớn nhất có thể đạt với một khối chiếu cùng kích thước. **Ngẫu nhiên** là trung vị của 16 phép chiếu lên hai cơ sở trực chuẩn lấy mẫu độc lập. Ba cột bên phải giữ cố định cơ sở của $\Delta W$ để so độ lớn của cập nhật và đo kết quả sau khi cộng. [LoRA, §7.3 và Table 7](../../docs/2106.09685v2.pdf#page=12) · [Số liệu phép chiếu](direction_metrics.csv)

### 1. Các hướng cập nhật chứa tín hiệu pretrained có chuẩn thấp

Chuẩn của $W_0$ trong các hướng của $\Delta W$ vượt trung vị chiếu ngẫu nhiên ở **148/160** ma trận, với tỷ số trung vị **1,11×**. Cùng chuẩn này chỉ bằng **2,75%** chuẩn chiếu lên top 32 của $W_0$ ở trung vị. Ví dụ, ở `q_proj` layer 0, ba giá trị lần lượt là **1,786** theo hướng cập nhật, **0,560** theo hướng ngẫu nhiên và **49,417** theo top 32 pretrained.

Phép đo độ chồng lấp cho kết quả tương ứng. Top 32 của hai ma trận chồng lấp trung vị **1,17%** ở phía đầu vào và **1,30%** ở phía đầu ra. Chỉ **0,0147%** năng lượng Frobenius bình phương của $\Delta W$ ở trung vị nằm trong khối được chiếu đồng thời lên hai cơ sở top 32 của $W_0$. [Biểu đồ chồng lấp](directional_overlap.png)

### 2. Tác động trong các hướng được chọn lớn nhất ở hai projection MLP

Sau khi cộng, chuẩn khối chiếu trong các hướng cập nhật bằng **22,32×** chuẩn nền ở `up_proj` và **17,19×** ở `down_proj` theo trung vị qua layer. Ba projection attention nằm trong khoảng **4,15–6,02×**. Ở `up_proj` layer 1, khối chiếu tăng từ **0,388** lên **9,528** (**24,58×**), còn đáp ứng dọc theo cặp hướng kỳ dị số 1 của chính $W_0$ chỉ tăng **0,55%**.

Để đọc mức tác động, giữ cả chuẩn tuyệt đối và tỷ số. Chẳng hạn, khối nền nhỏ có thể tạo ra tỷ số lớn. LoRA §H.4 lấy chuẩn của **phần cập nhật** chia cho chuẩn nền trong cùng cơ sở. Cột cuối của bảng lấy chuẩn **sau khi cộng** chia cho chuẩn nền, nên phản ánh cả cộng hưởng và triệt tiêu trong khối chiếu. [LoRA, §H.4](../../docs/2106.09685v2.pdf#page=25) · [Các tỷ số theo layer](directional_ratios.png)

### 3. Một layer có thể đổi dấu ở hướng này và giảm độ lớn ở hướng khác

Ở `down_proj` layer 31, stable rank toàn ma trận trước và sau cộng đều làm tròn thành **582,04**, trong khi chuẩn khối chiếu tăng **14,71%**. Trong cơ sở của $\Delta W$, đáp ứng có dấu ở cặp hướng số 1 đổi từ **−0,0313** thành **+0,1222**. Ở cặp số 21, đáp ứng đi từ **−0,0204** tới **−0,0049**, tức độ lớn giảm vì cập nhật bù một phần đáp ứng âm. Kết quả ở đây mô tả đáp ứng của trọng số tại một checkpoint. [Đáp ứng có dấu theo hướng](directional_modes.png) · [Dữ liệu 5.120 cặp hướng](direction_modes.csv)

## Chỉ số toàn ma trận theo layer

Frobenius norm tăng ở cả **160/160** ma trận, với trung vị **+0,36%**. Spectral norm tăng ở **129/160**, với trung vị **+0,049%** và đỉnh **+2,44%** ở `v_proj` layer 24. Stable rank giảm mạnh nhất ở `up_proj` layer 1 (**−2,71%**) vì chuẩn phổ tăng **2,07%**, nhanh hơn chuẩn Frobenius (**0,68%**). [Spectral norm](spectral_norm.png) · [Frobenius norm](frobenius_norm.png) · [Phần trăm thay đổi hai chuẩn](norm_changes_pct.png)

Stable rank của $\Delta W$ trải từ **2,64** ở `down_proj` layer 31 đến **25,20** ở `down_proj` layer 26. Tại layer 31, riêng giá trị kỳ dị lớn nhất chiếm khoảng **37,94%** năng lượng Frobenius bình phương của cập nhật. [Stable rank của cập nhật](delta_stable_rank.png) · [Stable rank trước và sau cộng](pretrained_and_merged_stable_rank.png) · [Heatmap thay đổi](stable_rank_change_pct.png) · [CSV toàn bộ chỉ số](stable_rank.csv)

## Cách đo và tái lập

Đặt $\Delta W=\frac{64}{32}USV^\top$ từ adapter đã xuất, rồi lấy SVD $\Delta W=U_\Delta\Sigma_\Delta V_\Delta^\top$. Trong cơ sở này, ba ma trận chiếu lần lượt là $B_0=U_\Delta^\top W_0V_\Delta$, $\Sigma_\Delta$ và $B_0+\Sigma_\Delta$. Phần tử đường chéo thứ $i$ là đáp ứng có dấu dọc theo cặp $(u_i,v_i)$. Chuẩn toàn khối tính cả các phần tử ngoài đường chéo. Stable rank toàn ma trận là $\|M\|_F^2/\sigma_1(M)^2$. [Mã nguồn StelLA](../../stella/tuner/layer.py#L367)

Phần cập nhật dùng QR mỏng và SVD lõi FP64. Trọng số pretrained BF16 được chuyển sang FP32 để cộng và chiếu. Top 32 của $W_0$ lấy bằng Lanczos trên toán tử Gram, với phần dư tương đối tối đa $3{,}34\times10^{-6}$ trong phép đo hướng. Chuẩn Frobenius toàn ma trận được tích lũy ở FP64. SHA-256 của adapter và metadata pretrained khớp với cấu hình train. Chuẩn Frobenius của $W_0$ trên cả 160 ma trận khớp diagnostics gốc với sai lệch tương đối tối đa $8{,}54\times10^{-8}$. [Cấu hình train](../../results_fine-tune/stella_full_seed42_diagnostics_20261127_150759_574469/run_config.json) · [Diagnostics](../../results/stella_checkpoint_31800_adapter/adapter_metrics.csv) · [Bản LLaMA 3 8B dùng để đo](https://huggingface.co/NousResearch/Meta-Llama-3-8B/tree/315b20096dc791d381d514deb5f8bd9c8d6d3061)

Chạy từ thư mục gốc repo với Python 3.11 trở lên và `torch`, `safetensors`, `numpy`, `scipy`, `matplotlib`. Nếu dùng lại cache trên máy này, đặt `--model-dir output/stable_rank_checkpoint_31800/base` và thêm `--projection-cache output/stable_rank_checkpoint_31800/projections` vào mỗi lệnh.

```sh
python experiments_Minh/stable_rank_checkpoint_31800/analyze.py --model-dir /path/to/llama3-8b
python experiments_Minh/stable_rank_checkpoint_31800/analyze_directions.py --model-dir /path/to/llama3-8b
```
