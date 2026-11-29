# Phân tích diagnostics StelLA trên LLaMA 3 8B

**Run seed 42 đạt 86,63% trên 8 benchmark**, chênh **−0,09 điểm phần trăm** so với trung bình ba run trong Table 1 của paper. Diagnostics cho thấy hai diễn biến cùng xảy ra. Hai không gian $U$ và $V$ dịch chuyển mạnh so với khởi tạo, trong khi năng lượng phổ của adapter tập trung ở các mức rất khác nhau tùy projection và độ sâu. Để ghép hai quan sát này với phép chiếu của $D_t=A_t-A_0$, xem mục 4.3. [Kết quả chạy][summary] · [StelLA, Table 1][stella]

## Bản đồ các hình theo prompt

Các số **H1–H8** dưới đây đặt thứ tự đọc và vị trí có thể dùng khi viết báo cáo. Số trong ngoặc chỉ mục của [prompt diagnostics][prompt]. Hình chi tiết dùng **layer 15** làm ví dụ chính và đối chiếu **layer 0, 31**.

| Câu hỏi | Hình dùng | Đặt ở đâu |
| --- | --- | --- |
| Run đạt kết quả nào trên 8 benchmark? | [H1 · Accuracy][h1] | Mục 1.1 và bảng đối chiếu Table 1 |
| Train tiến triển ra sao, chọn checkpoint nào? | [H2 · Loss và learning rate][h2] | Mục 1.2 |
| Adapter đặt ở đâu và lấy mốc nào? (1–2) | Các trục của [H3][h3]–[H5][h5] và bảng shape ở mục 2 | Mục 2 |
| Update mạnh đến đâu, phổ tập trung ở đâu? (3) | [H3 · Stable rank][h3], [H4 · k90][h4], [H5 · Relative Frobenius][h5] | Mục 3.1, bước 31.932 |
| Norm, trực chuẩn và overlap thay đổi thế nào? (3–4) | [H6a · Layer 0][h6a], [H6b · Layer 15][h6b], [H6c · Layer 31][h6c] | Mục 3.2 và 4.1. Dùng H6b trước, rồi đối chiếu hai độ sâu còn lại. |
| Phổ của $A_t$, $D_t$ và lõi thay đổi thế nào? (3–4) | H7a–H7i trong danh mục mục 4.4 | Mục 4.2. H7d làm ví dụ chính, H7i cho trường hợp tập trung mạnh. |
| Năng lượng của $D_t$ nằm ở đâu quanh span ban đầu? (4) | H8a–H8i trong danh mục mục 4.4 | Mục 4.3. Đặt H8d ngay sau H7d khi trình bày hai phép đo cùng module. |
| Update trùng với hướng mạnh nào của pretrained? (5) | Họ hình overlap, phép chiếu kiểu LoRA Table 7 và phổ weight hiệu dụng | Mục 5.1 ghi các hình cần tạo từ phân tích weight ngoại tuyến. |
| Rank thấp hơn có giữ chất lượng không? Activation đổi thế nào? (6) | Họ hình ablation theo rank và activation metrics | Mục 5.2 ghi phép kiểm tra còn cần chạy. |
| Kiểm tra log, mốc và khả năng lặp lại thế nào? (7) | H2–H8 và các CSV/snapshot của notebook train | Mục 6 |

Thư mục `figures/` chứa 26 PNG gốc cho H1–H8. Các ảnh nhúng trong bản xuất notebook Kaggle lặp lại H1, H2, H3 và H6b. Trong tài liệu này, số liệu benchmark được tính từ JSONL. Các mức gần đúng của norm, overlap và tỷ phần năng lượng đọc từ ảnh được ghi rõ là xấp xỉ.

## 1. Kết quả tái lập và đường huấn luyện

### 1.1. Accuracy trên tám bộ test

![Accuracy từng benchmark của run seed 42][h1]

**Hình H1.** Accuracy từng bộ test của adapter từ `checkpoint-31800`. Đường đứt là trung bình đều **86,63%** của tám accuracy trong run này. Nguồn đối chiếu paper nằm ở cột riêng của bảng dưới. [Bảng điểm][summary] · [Cấu hình đánh giá][eval_config] · [StelLA, Table 1][stella]

| Benchmark | Đúng / Tổng | Run này | Paper | Chênh lệch (điểm %) |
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

Mỗi benchmark có trọng số bằng nhau trong trung bình. Điều này đặc biệt quan trọng vì riêng HellaSwag chiếm gần 45% số câu. Khi chấm lại cả 22.419 dòng bằng bộ trích xuất đáp án của evaluator, số câu đúng khớp với bảng điểm trên cả tám bộ và tất cả dòng đều có nhãn dự đoán hợp lệ. Đơn vị đối chiếu là một run seed 42 và trung bình ba run của paper. Dữ liệu hiện tại chưa cho biết độ biến thiên giữa các seed của thí nghiệm này. [Evaluator][evaluator] · [Bảng điểm][summary] · [StelLA, Table 1][stella]

**Phân tích thêm từ dự đoán.** BoolQ có 450 câu nhãn `false` bị dự đoán thành `true`, còn chiều ngược lại có 313 câu. Tỷ lệ đúng trong nhóm nhãn `true` là 1.720/2.033 (84,6%), trong nhóm `false` là 787/1.237 (63,6%). Đây là mẫu lỗi cụ thể để phân tích trên run này. OpenBookQA có chênh lệch tuyệt đối lớn nhất với paper và còn 68 câu sai trong 500 câu. Có thể truy ngược từng lỗi từ trường `answer`, `pred` và `output_pred`. [Dự đoán BoolQ][boolq] · [Dự đoán OpenBookQA][obqa]

### 1.2. Loss, learning rate và lựa chọn checkpoint

![Đường train loss, validation loss và learning rate][h2]

**Hình H2.** Loss theo optimizer step ở bên trái và learning rate ở bên phải. Learning rate tăng trong **500 bước warmup** đến $5\times10^{-4}$ rồi giảm tuyến tính. Train loss giảm nhanh ở đầu run, sau đó tiếp tục giảm chậm và dao động theo minibatch. Validation loss trên 120 mẫu được ghi mỗi 200 bước và giảm dần về cuối. Log đánh giá xác định **`checkpoint-31800`** có validation loss thấp nhất được ghi nhận, **0,85444**. [Mã cấu hình Trainer][finetune] · [Cấu hình đánh giá][eval_config]

**Hai mốc cần ghi vào caption.** Các hình diagnostics cuối lấy snapshot optimizer ở **bước 31.932**, trước khi Trainer nạp best checkpoint để xuất adapter. Accuracy trong H1 dùng adapter từ **bước 31.800**. Kết quả accuracy vì vậy gắn với adapter đã chọn theo validation, còn các heatmap cuối mô tả trạng thái huấn luyện cuối cùng. [Logger][logger] · [Mã export adapter][finetune]

## 2. Thiết lập phép đo (prompt §1–2)

Run fine-tune LLaMA 3 8B base với Commonsense_170k, 3 epoch, rank 32, alpha 64, seed 42, batch hiệu dụng 16, BF16, khởi tạo `rando`, polar retraction và lõi **S đặc**. Log train ghi **160 adapter đang hoạt động** và **56.786.944 tham số trainable** (0,7022%). Các phép đo sâu lấy 9 module ở layer 0, 15 và 31. [Runner train][runner] · [Logger][logger]

| Projection | Shape của weight $[d_{\mathrm{out}},d_{\mathrm{in}}]$ | Tổng quan | Phép đo sâu |
| --- | ---: | --- | --- |
| `q_proj` | 4.096 × 4.096 | H3–H6 | H7–H8 ở layer 0, 15, 31 |
| `k_proj` | 1.024 × 4.096 | H3–H6 | |
| `v_proj` | 1.024 × 4.096 | H3–H6 | H7–H8 ở layer 0, 15, 31 |
| `up_proj` | 14.336 × 4.096 | H3–H6 | |
| `down_proj` | 4.096 × 14.336 | H3–H6 | H7–H8 ở layer 0, 15, 31 |

- **Pretrained và base.** $W_{\mathrm{pre}}$ là trọng số pretrained trước khi gắn adapter. $W_{\mathrm{base}}$ là weight frozen lúc train. Trong run `rando` này, logger đối chiếu tham số và phiên bản tensor rồi ghi tham chiếu $W_{\mathrm{pre}}$. [Logger][logger] · [H5][h5]
- **Adapter ở bước $t$.** $A_t=cU_tS_tV_t^\top$ với $c=\alpha/r=2$. $V$ ánh xạ vào tọa độ rank 32, $S$ trộn và co giãn trong hệ tọa độ đó, $U$ ánh xạ về phía đầu ra. Logger đọc các factor của nhánh tuyến tính ở chế độ eval, sau retraction. [Mã adapter][adapter] · [Logger][logger]
- **Hai mốc sai khác.** $W_{\mathrm{eff},t}=W_{\mathrm{base}}+A_t$. Với tham chiếu đã xác minh, $E_t=W_{\mathrm{eff},t}-W_{\mathrm{pre}}=A_t$. Thay đổi tính từ lúc bắt đầu train là $D_t=W_{\mathrm{eff},t}-W_{\mathrm{eff},0}=A_t-A_0$. $D_t$ có thể có tới 64 mode do là hiệu của hai toán tử hạng tối đa 32. [Logger][logger]
- **Bước 0.** Khởi tạo `rando` đặt $S_0=I$ và hai basis trực chuẩn. Vì $c=2$, phổ của $A_0$ phẳng quanh 2, $\|A_0\|_F\approx 2\sqrt{32}=11{,}31$, stable rank lý thuyết là 32 và $k_{90}=\lceil0{,}9\times32\rceil=29$. $D_0=0$ có phổ bằng 0. Các tỷ phần chuẩn hóa theo năng lượng của $D_0$ được để trống. [Mã khởi tạo][adapter] · [H7d][h7d]

Tổng quan lấy bước 0, 1, 10, 50, sau đó mỗi 250 bước và cuối epoch/run. Sáu mốc cho phổ và subspace chi tiết là **0, 319, 3.193, 10.644, 21.288, 31.932**. Biểu đồ năng lượng H8 có năm cột dương vì bước 0 có $D_0=0$. H6 dùng trục bước `symlog` để hiển thị mốc sớm và toàn bộ run cùng lúc. H7 dùng trục bước tuyến tính ở hàng cuối, còn H8 đặt năm cột cách đều theo danh mục snapshot. [Mã vẽ][plotter]

## 3. Phổ và độ lớn của update (prompt §3)

### 3.1. Heatmap toàn mạng ở bước 31.932

![Heatmap stable rank của A và D ở bước 31.932][h3]

**Hình H3.** Stable rank của $A$ bên trái và $D$ bên phải, dùng chung thang màu trong hình. Mỗi hàng là decoder layer từ 0 đến 31. Các cột theo thứ tự `down_proj`, `k_proj`, `q_proj`, `up_proj`, `v_proj`.

| Hình | Đại lượng | Quan sát từ run |
| --- | --- | --- |
| [H3 · Stable rank][h3] | $\lVert M\rVert_F^2/\sigma_1(M)^2$. Nghịch đảo là tỷ phần năng lượng của mode mạnh nhất. | Stable rank của $D$ thường lớn hơn của $A$. `up_proj` và `down_proj` có nhiều vùng $D$ sáng. Một số projection ở layer cuối có stable rank của $A$ thấp. |
| [H4 · k90][h4] | Số mode nhỏ nhất giữ ít nhất 90% tổng $\sum_i\sigma_i^2$. | $D$ thường cần nhiều mode hơn $A$. `up_proj` và `down_proj` là hai cột dễ thấy. Stable rank và k90 đều mô tả độ dồn phổ theo hai tiêu chí khác nhau. |
| [H5 · Relative Frobenius][h5] | $\lVert M\rVert_F/\lVert W_{\mathrm{pre}}\rVert_F$ cho từng module. | Cột `v_proj` nổi rõ ở panel $D$, nhất là các layer đầu. Tỷ số của `v_proj` trong panel $A$ thấp hơn nhiều so với panel $D$. |

Ở `v_proj`, đồ thị norm tương đối của $D$ cuối run xấp xỉ **0,85 ở L0**, **0,62 ở L15** và **0,36 ở L31**. Tỷ số này phụ thuộc vào norm của cả tử số lẫn weight tham chiếu của từng module. Khi muốn nói về độ lớn của adapter được cộng vào pretrained, đọc panel $A$, vì $E=A$ trong run này. Để hiểu phần lệch từ khởi tạo, đối chiếu đường Frobenius tuyệt đối trong H6 với đường tương đối trong H5. [H5][h5] · [H6a][h6a] · [H6b][h6b] · [H6c][h6c]

### 3.2. Quỹ đạo từng lớp

![Quỹ đạo optimizer ở decoder layer 15][h6b]

**Hình H6b.** Mỗi hình H6 có sáu panel. Ba panel hàng trên là stable rank, Frobenius norm và spectral norm. Hàng dưới lần lượt là relative Frobenius, sai số trực chuẩn và overlap với khởi tạo. Bốn panel đầu dùng đường liền cho $A$ và nét đứt cho $D$. Hai panel cuối dùng đường liền cho $U$ và nét đứt cho $V$. Các đường overlap chỉ hiện cho ba projection có snapshot sâu. [H6a · Layer 0][h6a] · [H6c · Layer 31][h6c]

- **Độ lớn của A và D.** Sau giai đoạn đầu, Frobenius norm của nhiều $A_t$ giảm trong khi norm của $D_t$ tăng. Ở L15, $A_t$ của `v_proj` nhỏ dần rõ rệt, còn $D_t$ duy trì norm gần mức khởi tạo của $A_0$. Đây là trường hợp cần đọc cả hai đường để hiểu run thay đổi gì kể từ bước 0. [H6b][h6b]
- **Trực chuẩn của từng basis.** Sai số được đo bằng $\|U^\top U-I\|_F/\sqrt r$ và công thức tương tự cho $V$. Ở các layer minh họa, đường sai số chủ yếu ở bậc $10^{-7}$–$10^{-6}$, phù hợp với việc duy trì trực chuẩn về số học khi dùng polar retraction. [H6a][h6a] · [H6b][h6b] · [H6c][h6c]
- **Độ rộng của phổ.** Stable rank và k90 đo phân bố năng lượng. Để kiểm tra có bao nhiêu singular value vượt ngưỡng, cần cột `numerical_rank` trong `metrics.csv`. Logger dùng ngưỡng tương đối $10^{-5}\sigma_1$ cùng ngưỡng tuyệt đối theo scale của snapshot đầu. Độ nổi của cột màu hoặc một giá trị k90 thấp chỉ cho biết phổ tập trung. [Logger][logger]

## 4. Vai trò của U, S và V (prompt §4)

### 4.1. Hai không gian dịch chuyển dù mỗi basis vẫn trực chuẩn

Panel overlap của H6 đo $\|U_0^\top U_t\|_F^2/r$ và đại lượng tương tự cho $V$ sau khi trực chuẩn hóa các basis. H7 hiển thị **drift = 1 − overlap**. Đây là thuộc tính của span, bất biến khi xoay basis trong cùng span. Principal angles được tính từ các singular value của $U_0^\top U_t$ hoặc $V_0^\top V_t$ và lưu trong `subspaces.csv`. [Logger][logger]

Ở **L15 `q_proj`**, drift còn nhỏ tại bước 319, tăng lên khoảng **0,87** ở bước 3.193 và tiến sát 1 ở các snapshot cuối. Các đường của $U$ và $V$ ở module này gần nhau. Với **L31 `down_proj`**, đến cuối run $V$ drift mạnh hơn $U$ trên hình, khoảng **0,97 so với 0,93**. Vì drift là trung bình từ nhiều góc chính, các giá trị này mô tả độ lệch tổng thể của span. Các đường nối giữa snapshot là hướng dẫn đọc, chỉ các điểm snapshot đã được đo. [H7d][h7d] · [H7i][h7i]

Sai số trực chuẩn nhỏ kiểm tra các cột **trong cùng một basis ở cùng thời điểm**. Overlap so sánh **hai span ở hai thời điểm**. Một basis có thể vẫn trực chuẩn sau retraction trong khi span của nó đã thay đổi mạnh.

### 4.2. Lõi S học phổ khác nhau theo projection và độ sâu

![Phổ của A, D và lõi S tại L15 q_proj qua các snapshot][h7d]

**Hình H7d.** Ba hàng đầu là phổ suy giảm (trái) và năng lượng tích lũy (phải) của $A$, $D$ và $|c|S$. Đường ngang chấm là mốc giữ 90% năng lượng. Hàng cuối đặt k90 của lõi cạnh drift của hai span. Với hai basis trực chuẩn, phổ khác 0 của $A$ trùng phổ $|c|S$. Logger vẫn tính phổ $A$ qua thin QR và SVD lõi để xử lý sai số trực chuẩn. [Logger][logger]

Bảng dưới đọc từ panel **Scaled S modes for 90% energy** của từng hình H7. Các ô là số mode tại snapshot.

| Layer | Projection | 0 | 3.193 | 10.644 | 21.288 | 31.932 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `q_proj` | 29 | 28 | 27 | 26 | 26 |
| 0 | `v_proj` | 29 | 28 | 26 | 19 | 21 |
| 0 | `down_proj` | 29 | 28 | 27 | 28 | 28 |
| 15 | `q_proj` | 29 | 28 | 27 | 26 | 27 |
| 15 | `v_proj` | 29 | 28 | 23 | 24 | 27 |
| 15 | `down_proj` | 29 | 28 | 27 | 28 | 28 |
| 31 | `q_proj` | 29 | 27 | 23 | 22 | 24 |
| 31 | `v_proj` | 29 | 28 | 21 | 21 | 25 |
| 31 | `down_proj` | 29 | 26 | 13 | 11 | 12 |

**Điểm khác biệt rõ nhất là `down_proj` theo độ sâu.** Cuối run, `down_proj` ở layer 31 chỉ cần **12 mode** để giữ 90% năng lượng của lõi, còn cùng projection ở layer 0 và 15 cần **28 mode**. Ở L15 `q_proj`, drift đã rất cao nhưng k90 cuối vẫn là 27. Vì vậy mức dịch chuyển của span và mức tập trung phổ là hai đặc tính cần báo riêng. [H7c][h7c] · [H7d][h7d] · [H7f][h7f] · [H7i][h7i]

**Phổ có thể dàn lại sau khi tập trung.** Chẳng hạn, L15 `v_proj` có k90 bằng **23** tại cuối epoch 1 và **27** ở cuối run, dù Frobenius norm cuối của adapter nhỏ hơn nhiều so với khởi tạo. k90 được chuẩn hóa theo tổng năng lượng ở mỗi mốc, nên một phổ nhỏ về độ lớn tuyệt đối vẫn có thể phân tán năng lượng qua nhiều mode. [H6b][h6b] · [H7e][h7e]

### 4.3. Bốn thành phần của D và vai trò của −A₀

![Bốn khối năng lượng của D ở L15 q_proj][h8d]

**Hình H8d.** Gọi $P=U_0U_0^\top$ và $Q=V_0V_0^\top$ sau khi trực chuẩn hóa basis khởi tạo. Bốn màu lần lượt biểu diễn $PDQ$, $PD(I-Q)$, $(I-P)DQ$ và $(I-P)D(I-Q)$. Mỗi chiều cao là norm Frobenius bình phương của khối chia cho $\|D\|_F^2$. Bốn khối trực giao theo tích Frobenius và cộng thành 100% trong sai số tính toán. [Logger][logger]

- **Mốc 319.** Hai khối chỉ giữ một phía ban đầu chiếm phần lớn năng lượng ở cả chín module. Với L15 `q_proj`, bốn phần xấp xỉ **9%, 42%, 46%, 3%** theo thứ tự trong caption. Giai đoạn này phần thay đổi đầu tiên phân bố mạnh vào các khối một phía. [H8d][h8d]
- **Cuối run.** Phần trong cả hai span chiếm khoảng **89% ở L15 `q_proj`**, **83% ở L15 `down_proj`** và **gần 99–100% ở ba `v_proj`**. Với `down_proj`, tỷ phần ngoài cả hai span giảm theo độ sâu ở ba layer lấy mẫu, khoảng **32%, 17%, dưới 1%** tương ứng layer 0, 15, 31. Các tỷ lệ được ước lượng từ chiều cao trên PNG, làm tròn đến phần trăm. Chúng là tỷ lệ bên trong từng module, nên dùng thêm norm tuyệt đối nếu muốn so năng lượng giữa các module. [H8c][h8c] · [H8d][h8d] · [H8e][h8e] · [H8f][h8f] · [H8i][h8i]

**Vì sao D nằm trong span cũ khi U và V đã dịch chuyển?** Phép chiếu giữ nguyên $A_0$ vì $PA_0Q=A_0$. Do đó

$$
P D_t Q = P A_t Q-A_0.
$$

Khi hai span hiện tại đã rời span cũ nhiều, phần $P A_t Q$ có thể nhỏ và khối trong cả hai span sẽ chủ yếu đến từ $-A_0$. Nếu $A_t$ còn có norm nhỏ hơn $A_0$, tỷ phần này có thể tiếp tục tăng. Trong giới hạn hai span cũ và mới trực giao ở cả hai phía, tỷ phần trong cả hai span xấp xỉ $\|A_0\|_F^2/(\|A_0\|_F^2+\|A_t\|_F^2)$. Với L15 `q_proj`, lấy khoảng **11,3** ở bước 0 và **4** ở cuối run từ H6b, phép tính minh họa cho khoảng **89%**, gần chiều cao của H8d. Đây là diễn giải tương thích với hình theo giả thiết gần trực giao. Để đo trực tiếp phần adapter cuối còn nằm trong span cũ, có thể tính riêng $\|PA_tQ\|_F^2/\|A_t\|_F^2$ từ các snapshot. [H6b][h6b] · [H7d][h7d] · [H8d][h8d]

**Dấu gãy quanh mode 32 của D.** H7d và H7i có một khối singular values của $D_t$ gần **2** trong các snapshot muộn, rồi giảm mạnh sau mode 32. Khi hai basis đầu và cuối gần tách nhau, phổ của hiệu tiến gần hợp phổ của biên độ hai thành phần $A_t$ và $-A_0$. Khối gần 2 phù hợp với 32 mode của $A_0$, còn phần đuôi có biên độ tương thích với adapter cuối nhỏ hơn. SVD của $D$ đo các hướng của thay đổi tổng từ khởi tạo. Dùng phổ $A/E$ để đặt câu hỏi về nén adapter cuối chồng lên pretrained. [H7d][h7d] · [H7i][h7i]

### 4.4. Danh mục đủ 18 hình theo layer và projection

Mỗi hàng ghép hai hình cùng module. Đọc **H7** để xem phổ và drift, sau đó **H8** để xem vị trí năng lượng của $D_t$. Ba hàng layer 15 là ví dụ chính. Layer 0 và 31 giúp kiểm tra xem nhận xét có lặp lại ở độ sâu khác.

| Layer | Projection | Phổ, k90 lõi và drift | Năng lượng của D |
| ---: | --- | --- | --- |
| 0 | `q_proj` | [H7a · spectra L0 q_proj][h7a] | [H8a · energy L0 q_proj][h8a] |
| 0 | `v_proj` | [H7b · spectra L0 v_proj][h7b] | [H8b · energy L0 v_proj][h8b] |
| 0 | `down_proj` | [H7c · spectra L0 down_proj][h7c] | [H8c · energy L0 down_proj][h8c] |
| 15 | `q_proj` | [H7d · spectra L15 q_proj][h7d] | [H8d · energy L15 q_proj][h8d] |
| 15 | `v_proj` | [H7e · spectra L15 v_proj][h7e] | [H8e · energy L15 v_proj][h8e] |
| 15 | `down_proj` | [H7f · spectra L15 down_proj][h7f] | [H8f · energy L15 down_proj][h8f] |
| 31 | `q_proj` | [H7g · spectra L31 q_proj][h7g] | [H8g · energy L31 q_proj][h8g] |
| 31 | `v_proj` | [H7h · spectra L31 v_proj][h7h] | [H8h · energy L31 v_proj][h8h] |
| 31 | `down_proj` | [H7i · spectra L31 down_proj][h7i] | [H8i · energy L31 down_proj][h8i] |

## 5. Các phép phân tích bổ sung của prompt (§5–6)

### 5.1. Hướng của pretrained và phân tích kiểu LoRA

H6–H8 dùng **span khởi tạo của adapter** làm mốc. LoRA Table 7 so chuẩn Frobenius của weight pretrained khi chiếu vào basis của update, basis kỳ dị mạnh của pretrained và basis ngẫu nhiên. Fig. 8 và Appendix H.3 khảo sát độ giao giữa các hướng của weight và update. Muốn trả lời câu hỏi tương ứng cho StelLA, cần thêm SVD của weight tham chiếu và baseline ngẫu nhiên. Output hiện tại chứa H1–H8 và chưa có các báo cáo weight ngoại tuyến dưới đây. [LoRA, §7.3 và Appendix H.3–H.4][lora] · [Mã phân tích weight][weights]

| Câu hỏi | Hình cần đặt ở mục này sau khi chạy | Cách đọc |
| --- | --- | --- |
| Update đi vào các hướng top-k của pretrained ở mức nào? | `lora_overlap_L*_*.png` và `pretrained_energy_L*_*.png` | So trái/phải, so observed với random, ghi rõ $p,k$ và mốc $W_{\mathrm{pre}}$. Ngoài top-k gộp cả phần giữa và đuôi phổ. |
| Biên độ update lớn thế nào trong hệ hướng đã chọn? | `table7_L*_*.png` | So $\lVert L_p^\top W_{\mathrm{ref}}R_p\rVert_F$ trong basis update, basis top của tham chiếu và random. Đọc tỷ số cùng mẫu số để nhận ra trường hợp mẫu số rất nhỏ. |
| Từng hướng được tăng, giảm hay trộn thế nào? | `directions_L*_*.png` và `fixed_basis_L*.png` | Xem đáp ứng có dấu trước/sau và cấu trúc ngoài đường chéo. Các đáp ứng chiếu và singular values của weight hiệu dụng là hai đại lượng riêng. |
| Weight hiệu dụng thay đổi thế nào so với pretrained? | `weight_spectra_L*.png` và `relative_spectral_L*.png` | So Frobenius, spectral norm, stable rank theo mốc. Khi dùng kết quả solver xấp xỉ, ghi phương pháp và residual đi cùng. |

Có thể tạo họ hình này trong notebook đánh giá với `EVAL_MODE = "plots"`, `PLOT_DIAGNOSTICS = True`, `RUN_WEIGHT_ANALYSIS = True`. Phân tích weight của notebook dùng snapshot optimizer cuối. Trình bày rõ mốc đó nếu đặt hình cạnh accuracy của best checkpoint. [Notebook và hướng dẫn chạy][eval_guide]

### 5.2. Từ năng lượng ma trận đến ảnh hưởng lên dữ liệu

k90 trả lời câu hỏi nén ma trận theo sai số Frobenius. Giữ 90% năng lượng cho sai số Frobenius tương đối của phần bỏ đi tối đa khoảng $\sqrt{0{,}1}=31{,}6\%$. Muốn biết phần giữ lại có đủ để dự báo chính xác, cần đo sau khi can thiệp vào các projection trên cùng tập validation. H1 là accuracy của adapter đầy đủ. Output tải xuống chưa có ablation theo rank hoặc phép đo activation. [Mã validation ablation][ablation]

| Câu hỏi | Hình và dữ liệu sau khi chạy | Cấu hình notebook |
| --- | --- | --- |
| Giảm rank còn bao nhiêu mà giữ loss và accuracy? | `validation_rank_ablation.png`, `validation_ablation.csv` | Bật `RUN_VALIDATION_ABLATION`. So pretrained, step 0, best adapter đầy đủ và các mốc $k=0,1,4,8,16,32$ trên 120 mẫu validation. Can thiệp ở 9 projection đã chọn, giữ adapter ở các vị trí khác. |
| Các hướng update được kích hoạt bao nhiêu trên đầu vào thật? | `activation_metrics_L*.png`, `activation_metrics.csv` | Bật thêm `RUN_ACTIVATION_METRICS`. Đọc norm tương đối và cosine trên token validation đã loại padding. |

Nếu cần đánh giá đóng góp của ràng buộc Stiefel hoặc của việc cho $U,V$ học, cần so sánh với run Euclidean ba factor hoặc run chỉ học $S$ khi đóng băng $U,V$, với data, target, rank, ngân sách và quy trình chọn learning rate được kiểm soát. Các hình hiện có mô tả một quỹ đạo tối ưu. [StelLA, §5.5][stella_ablation]

## 6. Kiểm tra và nguồn dữ liệu (prompt §7)

| Nguồn | Dùng để xác minh |
| --- | --- |
| `benchmark/evaluation_summary.json`, `eval_config.json`, `predictions/*.jsonl` trong `results/` | Seed, best checkpoint, cấu hình inference và kiểm tra lại accuracy từng câu. |
| `figures/` trong `results/` | Quan sát toàn mạng, chuỗi snapshot và các ví dụ trong tài liệu này. |
| `diagnostics/modules.json` và `metrics.csv` của **Output notebook train** | Shape, dtype, mốc tham chiếu, numerical rank, norm, k90/k95 và sai số trực chuẩn ở độ chính xác gốc. |
| `diagnostics/singular_values.csv`, `subspaces.csv`, `initial_factors.safetensors` và `snapshots/` | Phổ đầy đủ, góc chính, overlap với snapshot trước và tỷ phần năng lượng để kiểm tra các con số xấp xỉ đọc từ PNG. |
| `diagnostics/trainer_log.csv`, `timings.csv` và `run_summary.json` của train | Định lượng loss, thời gian logger và thiết lập đối chiếu overhead. |

**Kiểm tra đã có.** Logger đo bằng factor tách khỏi graph trong FP32 với thin QR và SVD trên lõi nhỏ. Nó kiểm tra tổng bốn tỷ phần năng lượng tại mỗi snapshot và ghi lý do khi mẫu số quá nhỏ. Smoke trên RTX Pro 6000 trước lượt thật đã hoàn thành 5 bước train, và smoke đánh giá đã chấm đủ 16/16 câu. Phần full đã được đối chiếu lại bằng JSONL. Lượt timing 200 bước sử dụng logger để ước tính runtime. Để tách riêng overhead của logger cần lượt timing đối chứng cùng cấu hình. [Logger][logger] · [Hướng dẫn train][train_guide]

**Vị trí hình khi đưa vào báo cáo.** Dùng H1 để báo kết quả, H2 để ghi lịch train và checkpoint, H3–H5 để trình bày ảnh toàn mạng. Đặt H6b, H7d và H8d cạnh phần giải thích drift, phổ lõi và mốc $A_0$. Dùng H7i để minh họa khác biệt theo độ sâu. Các panel của layer còn lại và những projection tương ứng có thể đặt ở phụ lục theo danh mục mục 4.4.

[prompt]: prompt_codex_stella_diagnostics.md
[stella]: https://arxiv.org/html/2510.01938v2#S5.SS1
[stella_ablation]: https://arxiv.org/html/2510.01938v2#S5.SS5
[lora]: https://arxiv.org/pdf/2106.09685v2
[runner]: experiments/commonsense/tools/train_kaggle.py
[finetune]: experiments/commonsense/tools/finetune.py
[adapter]: stella/tuner/layer.py
[logger]: experiments/commonsense/tools/stella_diagnostics.py
[plotter]: experiments/commonsense/tools/plot_stella_diagnostics.py
[evaluator]: experiments/commonsense/tools/evaluate_commonsense.py
[weights]: experiments/commonsense/tools/analyze_stella_weights.py
[ablation]: experiments/commonsense/tools/analyze_stella_validation.py
[train_guide]: train_analyze_readme.md
[eval_guide]: eval_kaggle_readme.md
[summary]: results/stella_evaluation_full_20261128_034618_277989/benchmark/evaluation_summary.json
[eval_config]: results/stella_evaluation_full_20261128_034618_277989/benchmark/eval_config.json
[boolq]: results/stella_evaluation_full_20261128_034618_277989/benchmark/predictions/boolq.jsonl
[obqa]: results/stella_evaluation_full_20261128_034618_277989/benchmark/predictions/openbookqa.jsonl
[h1]: results/stella_evaluation_full_20261128_034618_277989/figures/benchmark_accuracy.png
[h2]: results/stella_evaluation_full_20261128_034618_277989/figures/training_curves.png
[h3]: results/stella_evaluation_full_20261128_034618_277989/figures/overview_stable_rank.png
[h4]: results/stella_evaluation_full_20261128_034618_277989/figures/overview_k90.png
[h5]: results/stella_evaluation_full_20261128_034618_277989/figures/overview_relative_frobenius.png
[h6a]: results/stella_evaluation_full_20261128_034618_277989/figures/trajectory_layer_00.png
[h6b]: results/stella_evaluation_full_20261128_034618_277989/figures/trajectory_layer_15.png
[h6c]: results/stella_evaluation_full_20261128_034618_277989/figures/trajectory_layer_31.png
[h7a]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L0_q_proj.png
[h8a]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L0_q_proj.png
[h7b]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L0_v_proj.png
[h8b]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L0_v_proj.png
[h7c]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L0_down_proj.png
[h8c]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L0_down_proj.png
[h7d]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L15_q_proj.png
[h8d]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L15_q_proj.png
[h7e]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L15_v_proj.png
[h8e]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L15_v_proj.png
[h7f]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L15_down_proj.png
[h8f]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L15_down_proj.png
[h7g]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L31_q_proj.png
[h8g]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L31_q_proj.png
[h7h]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L31_v_proj.png
[h8h]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L31_v_proj.png
[h7i]: results/stella_evaluation_full_20261128_034618_277989/figures/spectra_L31_down_proj.png
[h8i]: results/stella_evaluation_full_20261128_034618_277989/figures/projection_energy_L31_down_proj.png
