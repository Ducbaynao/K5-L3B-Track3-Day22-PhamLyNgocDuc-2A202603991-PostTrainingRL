# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | _(điền)_ |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | **Kết quả dev** (`results/dev.json`, 160 prompt, 2400 mẫu): Base `pass@1=0.5547`, `pass@4=0.8125`, `format_rate=0.9938`; GRPO `pass@1=0.9766`, `pass@4=1.0000`, `format_rate=0.9988` (Δpass@1=+0.4219, CI 95% [0.3781, 0.4641]; Δpass@4=+0.1875, CI 95% [0.1313, 0.2438]); DAPO `pass@1=0.9984`, `pass@4=1.0000`, `format_rate=1.0000` (Δpass@1=+0.4438, CI 95% [0.4000, 0.4859]; Δpass@4=+0.1875, CI 95% [0.1313, 0.2438]). **5 threshold (`ACCEPTANCE.yaml`, đơn vị tỷ lệ):** `min_delta_pass_at_1=0.05` (yêu cầu cải thiện tối thiểu 5 điểm % pass@1 so với Base để có ý nghĩa thực tế khi tổng quát hóa sang 2 họ bài mới); `min_ci_lower_pass_at_1=0.0` (cận dưới CI 95% của Δpass@1 phải dương chặt, loại trừ dao động ngẫu nhiên); `min_delta_pass_at_4=0.03` (do Base đã đạt `pass@4=0.8125` trên dev nên biên tăng hẹp hơn, ngưỡng 0.03 vẫn đòi hỏi tăng độ phủ đa mẫu thực chất); `min_format_rate=0.95` (duy trì độ tuân thủ định dạng C1 ≥ 95% trên bài mới); `max_family_drop_pass_at_1=0.05` (không họ bài nào giảm quá 5 điểm % so với Base). Phần held-out, quyết định cuối, lỗi cụ thể theo ID và giới hạn sẽ bổ sung sau khi đánh giá held-out. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.
