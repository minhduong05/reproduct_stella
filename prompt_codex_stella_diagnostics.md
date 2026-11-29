# Prompt cho Codex — phân tích StelLA trên LLaMA 3 8B

Chỉnh notebook hiện có để ghi lại quá trình học của StelLA trong thí nghiệm commonsense reasoning, phân tích checkpoint và sinh biểu đồ. Đọc các cell khởi tạo adapter, forward, optimizer/retraction và evaluation trước khi sửa. Giữ nguyên cấu hình tái lập, lịch train, dữ liệu, seed và cách chấm benchmark. Các phân tích thêm phải có thể bật/tắt và cell vẽ phải chạy lại được từ log và checkpoint đã lưu.

## 1. Chọn các lớp và projection

Đọc danh sách module được gắn adapter từ notebook, kiểm tra shape và báo danh sách thực tế. StelLA §5.1 dùng q_proj, k_proj, v_proj, up_proj, down_proj. Nếu áp dụng ở cả 32 decoder block thì tổng cộng có 160 adapter.

| Chế độ | Layer index, bắt đầu từ 0 | Projection | Lịch mặc định |
|---|---|---|---|
| Tổng quan | 0–31 | Tất cả adapter thực tế | Step 0, sau optimizer step 1, 10, 50, sau đó mỗi 250 optimizer step, cuối mỗi epoch và cuối run |
| Phân tích sâu | 0, 15, 31 | q_proj, v_proj, down_proj, tổng 9 | Snapshot sau khởi tạo, sau step gần 1% và 10%, cuối mỗi epoch và cuối run. Gộp mốc trùng nhau. |
| Phổ của weight sau merge | 0, 15, 31 | 9 ma trận ở trên | Step 0 và cuối run. Tính ngoại tuyến. |

Đây là mẫu theo độ sâu đầu, giữa, cuối. Dùng layer 15 cho hình chính, kiểm tra layer 0 và 31 trước khi diễn giải. q_proj và v_proj dùng để đối chiếu với LoRA. down_proj cho một góc nhìn từ MLP và có kích thước đầu vào lớn hơn đầu ra. Nếu cần mở rộng, ưu tiên k_proj để đối chiếu với v_proj có cùng shape, rồi thêm up_proj để so sánh hai chiều chuyển của MLP. LLaMA 3 8B dùng grouped-query attention, thông thường Q có shape 4096 × 4096, K/V 1024 × 4096, up 14336 × 4096 và down 4096 × 14336 theo quy ước [out, in]. Xác minh shape từ module thực tế. Với o_proj và gate_proj, chỉ tính phép đo adapter nếu chúng thực sự có adapter.

## 2. Định nghĩa trọng số và mốc so sánh

- W_pre là trọng số pretrained trước khi gắn adapter. W_base là trọng số frozen mà module notebook thực sự sử dụng. Kiểm tra chúng có trùng nhau hay notebook đã trừ update ban đầu theo kiểu pseudo-zero. Nếu base quantized, ghi rõ phân tích dùng bản dequantized của base đang chạy hay checkpoint pretrained gốc. Chuẩn hóa mốc cho từng phép đo để tránh gộp chênh lệch do quantization vào update adapter.
- A_t = c_t U_t S_t V_tᵀ là ma trận tuyến tính của nhánh adapter ở chế độ eval. Đọc c_t, chiều của factor, cách dựng S và trạng thái merge/active adapter từ code. Paper dùng c = α/r. Nếu forward dùng dropout, lấy ma trận tương đương ở eval và thu step sau retraction.
- W_eff,t = W_base + A_t. Dùng E_t = W_eff,t − W_pre để đo độ lệch so với pretrained, và D_t = W_eff,t − W_eff,0 = A_t − A_0 để đo thay đổi kể từ khi bắt đầu train, với W_base frozen. Khi W_base = W_pre thì E_t = A_t. Với pseudo-zero đúng nghĩa và cùng độ chính xác đại diện, E_t = D_t. Khi mất W_pre hoặc snapshot khởi tạo, ghi rõ phép đo nào thiếu mốc tham chiếu.
- Paper StelLA dùng S_0 = I với U_0, V_0 trực chuẩn. Nếu đúng cấu hình đó và c khác 0 thì stable rank của A_0 bằng r về lý thuyết, còn D_0 là ma trận 0. Stable rank, cosine và các tỷ số có mẫu số 0 hoặc quá nhỏ được ghi missing kèm lý do. Giữ giá trị thô để kiểm tra và chọn ngưỡng theo dtype và scale.

## 3. Ghi phổ và độ lớn của update

Cho từng adapter ở các mốc tổng quan, log riêng A_t và D_t. Khi E_t trùng một trong hai, ghi ánh xạ để biểu đồ dùng đúng tên. Nếu E_t khác và hiệu chỉnh base biểu diễn được low-rank, tính riêng ở các mốc snapshot. Nếu chênh lệch base không có dạng low-rank, chỉ phân tích riêng E_t ngoại tuyến khi cần.

- Frobenius norm ||M||_F, spectral norm ||M||_2 = σ₁, stable rank ||M||_F² / σ₁², năng lượng top-1 σ₁²/∑σᵢ² và k90/k95 là số mode ít nhất giữ 90%/95% năng lượng. Stable rank và tỷ phần năng lượng top-1 là nghịch đảo của nhau.
- Log dãy singular values sắp giảm và numerical rank dùng ngưỡng tương đối có ghi trong config. Log ||A_t||_F / ||W_pre||_F và ||D_t||_F / ||W_pre||_F. Với các ma trận phân tích sâu, thêm tỷ số spectral norm ở các snapshot. Nếu tham chiếu là W_base thì đổi tên cột và nhãn biểu đồ.
- Log ||UᵀU−I||_F/√r và ||VᵀV−I||_F/√r sau retraction. Tính norm trong FP32 hoặc tốt hơn. Khi U, V trực chuẩn, phổ khác 0 của A_t bằng phổ của |c_t|S_t. Khi lỗi trực chuẩn đáng kể, dùng QR mỏng U = Q_U R_U, V = Q_V R_V và lấy SVD của c_t R_U S_t R_Vᵀ. Có thể dùng luôn QR cho ma trận phân tích sâu.
- Tính phổ D_t bằng QR mỏng của [U_t, U_0] và [V_t, V_0], với lõi blockdiag(c_t S_t, −c_0 S_0) trước khi nhân các R. Rồi SVD ma trận lõi cỡ tối đa 2r × 2r. Lấy vector kỳ dị của update bằng cách nhân vector kỳ dị của lõi qua các Q. D_t có rank tối đa 2r và có thể lớn hơn r về numerical rank. Tách rõ trục rank khi vẽ A_t và D_t.
- Với W_pre frozen, cache Frobenius norm một lần cho toàn bộ projection được theo dõi. Tính spectral norm và stable rank của W_pre hoặc W_base một lần cho 9 ma trận phân tích sâu. Tính cùng ba metric cho W_eff ở step 0 và cuối run. Ưu tiên power iteration có kiểm tra hội tụ hoặc truncated SVD cho spectral norm và ghi solver, tiêu chí hội tụ, dtype. Có thể tính Frobenius norm của W_eff chính xác qua ||W_base||_F² + 2⟨W_base,A_t⟩_F + ||A_t||_F². Dùng tích ma trận–vector với các factor để tính spectral norm của W_eff mà không merge vào checkpoint đang train.

## 4. Đo vai trò của U, S và V

V đưa activation đầu vào về tọa độ r chiều, S trộn và đổi độ lớn trong các tọa độ đó, U đưa kết quả về không gian đầu ra. S có thể là ma trận đặc. Nếu S = PΣQᵀ thì các hướng kỳ dị của A_t khi hai cơ sở trực chuẩn là U_tP và V_tQ, với dấu của c_t hấp thụ vào một phía khi cần.

1. **Độ dịch chuyển của không gian.** Với cơ sở trực chuẩn, tính principal angles giữa span(U_t) và span(U_0), tương tự cho V. Cosin của góc là singular values của U_0ᵀU_t hoặc V_0ᵀV_t. Log overlap ||U_0ᵀU_t||_F²/r, phía V tương tự. Với các snapshot, log thêm overlap với snapshot trước. Dùng góc/overlap để tránh nhiễu do xoay cơ sở hoặc đổi dấu cột.
2. **Năng lượng học được trong và ngoài hai không gian ban đầu.** Đặt P = U_0U_0ᵀ và Q = V_0V_0ᵀ sau khi trực chuẩn hóa. Với M = D_t, phân M thành PMQ, PM(I−Q), (I−P)MQ và (I−P)M(I−Q). Log bình phương Frobenius norm của mỗi khối chia cho ||M||_F². Bốn khối trực giao theo Frobenius và tổng tỷ phần xấp xỉ 1. Dùng các basis mỏng để tính. Ví dụ ||PMQ||_F² bằng ||U_0ᵀM V_0||_F², rồi dùng ||U_0ᵀM||_F² và ||M V_0||_F² để suy ra phần còn lại. PMQ là xấp xỉ Frobenius tốt nhất khi giữ cả hai không gian ban đầu và cho lõi thay đổi tùy ý. Tỷ phần ngoài cho biết mức update vượt khỏi hai không gian ban đầu trong run quan sát.
3. **Tiến hóa của lõi.** Vẽ phổ của |c_t|S_t và k90 cùng đường drift của U/V. Một phổ dồn năng lượng cho thấy vài mode chi phối, còn drift cao cho thấy không gian thay đổi. Hai kết quả có thể cùng xuất hiện. Phép xoay cơ sở trong span có thể hấp thụ vào S nên ưu tiên phổ và các khối chiếu để diễn giải vai trò của factor. Nếu cần giải thích accuracy do Stiefel hay do cách dùng ba factor, chạy thêm cấu hình Euclidean ba factor và LoRA cùng target module/rank, kiểm soát init, data, budget và ghi rõ cách chọn learning rate. Có thể thêm run freeze U/V từ init, chỉ train S, để kiểm tra tác dụng của việc học hai không gian. Tham khảo StelLA §5.5 Table 5.

## 5. Đo tác động lên các hướng của W_pre

Làm theo LoRA §7.3, Table 7 và Appendix H.3/H.4. LoRA §7.2 và Fig. 8 dùng factor A trong phép so subspace của họ. Với notebook này, dùng vector kỳ dị của E_t và D_t để phân tích trực tiếp toán tử cập nhật. Cache top-k vector của W_pre ngoại tuyến cho 9 ma trận, bắt đầu với k đến 128. Tính cả phía input và output. Dùng k ≤ min(d_out, d_in) và p ≤ numerical rank thực của update.

1. **Overlap theo độ sâu của phổ.** Gọi L_p, R_p là top-p vector kỳ dị trái/phải của update M. So với các vector tương ứng của W_pre, ký hiệu L_W,k và R_W,k. Tính φ_L(p,k) = ||L_pᵀL_W,k||_F²/min(p,k), φ_R tương tự. Dùng p trong {1, 4, 8, 16, r}, k trong {1, 4, 8, 16, 32, 64, 128}. Vẽ heatmap và lấy baseline Gaussian trực chuẩn ngẫu nhiên độc lập theo shape, seed cố định. Báo thêm tỷ phần năng lượng của M nằm trong top-k ở từng phía và cả hai phía, ví dụ ||L_W,kᵀ M R_W,k||_F²/||M||_F². Đo thêm các khoảng giữa/cuối phổ hoặc SVD đầy đủ ở vài ma trận nếu cần kết luận cụ thể về hướng yếu. Phần nằm ngoài top-k là một vùng tổng hợp. Với các singular values trùng/gần trùng, đặc biệt A_0, dùng cả cụm hoặc cả subspace để tránh diễn giải top-p tùy ý.
2. **Phép chiếu kiểu Table 7.** Tính B = L_pᵀW_pre R_p và ||B||_F. So cùng p với cặp top-p hướng của W_pre và cặp cơ sở ngẫu nhiên hai phía. Ghi giá trị thô, tỷ số với ||W_pre||_F và dải biến thiên của ngẫu nhiên. Tính tỷ số kiểu LoRA ||diag(σ₁:p(M))||_F / ||B||_F. Khi M = D_t, chạy thêm tùy chọn dùng W_eff,0 làm tham chiếu cho so sánh đúng từ lúc bắt đầu train và ghi rõ tên tham chiếu. Dùng seed riêng cho baseline, mặc định 32 mẫu nếu chi phí phù hợp. Có thể cache phép chiếu ngẫu nhiên và top-p theo weight tham chiếu cố định để tái sử dụng.
3. **Tăng, giảm và trộn hướng.** Với M = E_t và tham chiếu W_pre hoặc M = D_t và tham chiếu W_eff,0, tính B_after = B + diag(σ₁:p(M)). Ghi ||B_after||_F / ||B||_F và cosine Frobenius giữa B với diag(σ₁:p(M)). Ghi từng cặp hướng trước/sau theo bᵢ = ℓᵢᵀW_ref rᵢ và bᵢ + σᵢ, so cả dấu lẫn độ lớn. Để phân tích trong hệ hướng kỳ dị cố định của pretrained, tính G = L_W,kᵀ E_t R_W,k, vẽ đường chéo có dấu và nhiệt đồ từng phần tử. Trên từng cặp hướng kỳ dị cố định, đáp ứng sau là σᵢ(W_pre) + Gᵢᵢ. Phần ngoài đường chéo cho biết mức trộn giữa các hướng trong khối đang xét. Tách các đại lượng chiếu khỏi singular values thực của W_eff. Tỷ số update/base lớn có thể xuất hiện khi mẫu số rất nhỏ hoặc update triệt tiêu đáp ứng ở hướng cũ.

## 6. Kiểm tra tác động lên dữ liệu và thiết kế biểu đồ

- Sau train, chạy eval trên một tập validation cố định bằng pipeline notebook đang dùng. So sánh pretrained, nguyên model ở step 0 nếu snapshot có đủ, adapter đã train và phiên bản truncate update lúc inference ở k ∈ {1, 4, 8, 16, r}, cắt theo numerical rank thực và bổ sung mốc full. Dùng pretrained + E_t,k hoặc W_eff,0 + D_t,k và đánh dấu rõ mốc. Nếu ablation chỉ áp vào 9 projection thì giữ các adapter khác nguyên trạng và so với model đã train đầy đủ. Báo loss, accuracy theo task nếu có, macro average và tỷ lệ năng lượng giữ lại. Có thể chạy k = 0 như kiểm tra mốc. Dùng validation để chọn k.
- Trên cùng tập validation, có thể thu đầu vào x thực tế của từng projection qua hook eval. Ghi sqrt(∑||E_t x||² / ∑||W_pre x||²) và cosine giữa hai đầu ra, thay theo đúng mốc khi dùng D_t. Bỏ padding khỏi thống kê. Đây là phép đo update mà dữ liệu thực sự kích hoạt. Với dự báo của model, dùng thí nghiệm truncate để kiểm tra mode quan trọng.
- Sinh heatmap layer × projection tại checkpoint cuối cho stable rank, k90 và relative Frobenius. Sinh line plot theo optimizer step cho stable rank, norms và overlap U/V. Sinh scree plot và cumulative energy theo mốc. Sinh stacked area hoặc stacked bar cho bốn khối học được, heatmap overlap trái/phải có baseline, bảng/biểu đồ Table 7-style cùng biểu đồ bᵢ trước/sau. Sinh plot accuracy/loss theo k cho ablation và bảng so sánh W_pre, W_eff,0, W_eff,final. Dùng chung thang màu cho các heatmap đối chiếu và ghi rõ E, D hoặc A trên nhãn.

## 7. Tích hợp và kiểm tra

- Log sau retraction theo optimizer/global step. Chỉ một process ghi nếu chạy phân tán. Lưu CSV hoặc Parquet có run_id, global_step, epoch, layer, module, target, reference, rank, scale, dtype và phương pháp tính. Lưu riêng singular values và snapshot factors các mốc đã chọn. Ghi metadata về cấu hình model, quantization và seed. Dùng seed/random generator riêng cho phép đo. Hỗ trợ resume với đúng mốc step 0 nếu snapshot đã tồn tại.
- Chạy logger với no_grad, tách tensor khỏi graph, tránh lấy hoặc copy dense weight tại mỗi step. Dùng QR/SVD nhỏ hoặc svdvals(S) cho log trong khi train. Chạy SVD weight, baseline projection và ablation ngoại tuyến. Phục hồi trạng thái train/eval sau eval. Ghi thời gian logger trong một lần chạy thử ngắn có và không có logger để biết overhead.
- Chạy smoke check trên tensor chữ nhật nhỏ và một adapter thật nếu notebook có môi trường phù hợp. Đối chiếu singular values low-rank với SVD dense cho A_t và D_t, scaling với output của adapter ở eval, D_0 bằng 0, bốn tỷ phần cộng thành 1 và Frobenius qua inner product. Kiểm tra log/plot với snapshot bị thiếu hoặc norm bằng 0. Ghi rõ các kiểm tra đã chạy và phần cần chạy trong môi trường notebook.

## Tài liệu đối chiếu

- [StelLA, §4, §5.1 và §5.5](https://papers.neurips.cc/paper_files/paper/2025/file/6cb0c6e7d50d5d65613f0456ca85e2db-Paper-Conference.pdf)
- [LoRA v2, §7.2–7.3 và Appendix G/H.3–H.4](https://arxiv.org/pdf/2106.09685v2)
- [Cấu hình LLaMA 3 8B](https://huggingface.co/bofenghuang/Meta-Llama-3-8B/blob/main/config.json)
