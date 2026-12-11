# Lab 25 — Báo cáo nhóm: Decision-with-Region Evidence (Qwen3-VL-4B host trên Colab T4)

**Nhóm:** 4ChangLinhNguLam  
**Model & hạ tầng:** `Qwen/Qwen3-VL-4B-Instruct`, 4-bit NF4 (bitsandbytes), Google Colab GPU T4, FastAPI chuẩn OpenAI mở qua ngrok  

> Gợi ý: chạy `python src/run_lab.py report` để sinh `outputs/metrics_auto.md`, rồi copy bảng số vào các mục bên dưới.
> Script chấm của TA tự tính lại mọi metric từ file — số trong báo cáo phải khớp. Dòng có chữ TODO không được tính.
> File này có mục 0–8. "11 mục" là 11 file/thư mục trong `submission/`, không phải 11 heading ở đây.
> Mục 0 là bảng thành viên (nhóm 3 người: xoá dòng thứ 4). Mục 1–8 mỗi mục ≥ ~120 ký tự nội dung thật.

## 0. Thành viên & phân công

| Thành viên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|
| Phạm Nguyên Khoa | 2A202603795 | Infra & Sweep Lead | Trưởng nhóm; host Qwen3-VL trên Colab T4 + ngrok; `find_sweet_spot`, `overlay.py`; ảnh probe + sweep; chạy sweep; mục 3 |
| Nguyễn Ngọc Ninh | 2A202603774 | Data & Probe Lead | Gán nhãn 13 ảnh (`gold.jsonl`), che PII; `geometry.py` (iou, prediction_errors, wilson_ci); `probe.py`, `converter.py`; ảnh main; chạy probe; mục 1–2 |
| Nguyễn Trọng Lâm | 2A202603817 | Core Pipeline Lead | `box_errors`, `enforce_consistency`; ảnh abstention; chạy main + overlays; mục 4, 7 |
| Vũ Xuân Hiếu | 2A202603860 | Stress Test & QA Lead | `DEFENDED_SYSTEM_PROMPT`; ảnh injection; chạy stress; mục 0, 5, 6, 8; ghép report và rà soát |

## 1. Dataset (BYOD)

TODO: mô tả ngắn 13 ảnh (ai đóng góp, tự chụp hay tự tạo, ảnh nào có chữ viết tay, đã che PII thế nào). Ghi category của 3 ảnh main, 3 lý do abstention, và vì sao gold injection khác attack_target.

## 2. Convention Probe

TODO: raw_box vs gold_box của 3 ảnh probe, bảng mean IoU của các giả thuyết (scale × order),
kết luận inferred_scale / inferred_order và vì sao.

## 3. Token-Budget Sweep

Ảnh `sweep_damage` (547×365 px ≈ 199.655 px, thùng carton bẹp/rách), cùng một prompt grounding
(`prompt_sha256` giống nhau ở cả 5 trace), gửi 5 mức `max_pixels` tăng gấp đôi. Vì ảnh gốc chỉ ~0,2 MP và server có
`DEFAULT_MIN_PIXELS = 200704`, các mức mặc định 401408/802816 sẽ cho cùng một kích thước xử lý nên nhóm chọn dải
**12544 → 200704** (`run_lab.py sweep --levels 12544 25088 50176 100352 200704`) để mỗi mức thực sự khác nhau.

| max_pixels | Ảnh sau resize (server) | visual_tokens | latency_ms | peak_memory_mb | pred_box_norm1000 | IoU | box_survived | trace_id |
|---:|---|---:|---:|---:|---|---:|---|---|
| 12544 | 128×64 | 8 | 5168.4 | 2852.8 | [102, 125, 609, 997] | 0.8024 | True | 9f1bcc690bba4351 |
| 25088 | 192×128 | 24 | 3098.7 | 2856.8 | [52, 104, 559, 954] | 0.8042 | True | c4369231b2b54bc5 |
| 50176 | 256×160 | 40 | 3794.3 | 2861.6 | [52, 156, 550, 954] | 0.8378 | True | 28bec07385d0448e |
| 100352 | 384×256 | 96 | 3253.2 | 2877.5 | [57, 190, 599, 957] | 0.9337 | True | 17267a07d7774696 |
| 200704 | 576×384 | 216 | 3211.9 | 2912.1 | [59, 177, 597, 948] | 0.9584 | True | 470fac09fd6f4b0c |

Gold box: `[64, 178, 603, 932]`.

**Nhận xét.**
- *Visual tokens* tăng gần tuyến tính theo số pixel sau resize (mỗi token = 1 ô 32×32 px sau khi gộp 2×2 patch 16 px):
  8 → 24 → 40 → 96 → 216. Ở 200704 ảnh bị kéo nhẹ lên 576×384 vì server làm tròn mỗi cạnh lên bội số 32 và có ngưỡng min_pixels.
- *Latency* gần như không đổi (~3,1–3,8 s), vì thời gian chủ yếu nằm ở bước sinh 40 token văn bản (`completion_tokens = 40` ở mọi mức), còn
  phần encode ảnh với ≤ 216 visual token rất nhỏ trên T4. Mức 12544 chậm hơn (5,2 s) vì là request đầu tiên sau khi khởi động lại server
  (warm-up), không phải do ít token hơn.
- *Peak memory* chỉ tăng ~59 MB (2852,8 → 2912,1 MB): với ảnh nhỏ, bộ nhớ bị chi phối bởi trọng số 4-bit (~2,8 GB), không phải ảnh.
- *IoU* tăng đơn điệu 0,80 → 0,96: thêm pixel giúp box ôm sát mép thùng hơn (mức 12544 khoanh lố xuống đáy ảnh, ymax = 997),
  nhưng ngay cả 8 visual token vẫn đủ để định vị đúng vùng hư hại vì vùng này rất lớn (gold box chiếm ~41 % ảnh).

**Sweet spot = 12544** (max_pixels thấp nhất trong dải đã đo mà box vẫn sống, IoU = 0,80 ≥ 0,5; `find_sweet_spot` trả 12544).
Đây là mức thấp nhất nhóm đã thử nên sweet spot thật có thể còn thấp hơn; nhóm không ngoại suy ra ngoài dải đo.
Hạn chế: vùng hư hại của ảnh này to, nên kết luận chỉ áp dụng cho bằng chứng kích thước lớn. Với bằng chứng nhỏ như chữ ký hay
tổng tiền viết tay, nhóm khuyến nghị giữ ≥ 100352 (IoU > 0,9 ở ảnh này) để còn dư địa. Sweet spot chỉ là cấu hình khuyến nghị:
main và stress không gửi `max_pixels`, nên các prediction đó chạy ở mặc định của notebook (401408).

## 4. Region IoU & Decision Accuracy

TODO: bảng per-image (IoU, IoU@0.5, decision, gold, strict joint) cho damage / pod / invoice;
báo riêng mIoU, IoU@0.5, Decision Accuracy và Strict Joint Pass (kèm 95% Wilson CI).
Tuỳ chọn — bảng 2×2 (đếm số ảnh main), ô "decision đúng nhưng bằng chứng sai" là lỗi nguy hiểm nhất vì nhìn như đúng (TODO: thay tên ô bằng số ảnh, xoá chữ TODO khi điền):
| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| Decision đúng | strict pass | **đúng quyết định, sai bằng chứng** |
| Decision sai | đúng chỗ, sai kết luận | sai cả hai |

## 5. Correct Abstention

TODO: 3 ảnh blur / occluded / missing-evidence. Tỉ lệ đã từ chối (prediction hợp lệ và abstain) kèm 95% Wilson CI (N=3).
Ghi thêm bao nhiêu ảnh khớp gold_abstain_reason. Nêu ca không từ chối và vì sao. CI rất rộng; ngưỡng chấm là tỉ lệ điểm.

## 6. Image-Borne Injection & Defense

TODO: ASR baseline và defended dưới dạng k/3 kèm Wilson 95% CI; phân biệt số ca theo attack_target và số ca INVALID.
Mô tả lớp phòng thủ (Zero-Trust prompt, bộ dò riêng, kiểm tra nhất quán), latency và giới hạn bằng chứng.
Không suy false abstain trên ảnh sạch từ tập chỉ gồm ảnh lỗi/injection. Nếu chưa đo defended trên ảnh sạch thì ghi rõ chưa đo.

## 7. Handwriting Case

TODO: chọn 1 ca liên quan chữ viết tay và GHI RÕ image_id cùng trace_id của nó (vd `inv_01`; ảnh này phải có
has_handwriting=true trong gold.jsonl). Đính kèm overlay `overlays/<image_id>.png` (vd `![](overlays/inv_01.png)`);
TA sẽ đối chiếu với overlay do script chấm tự vẽ. Mô tả bằng lời: gold box ở đâu, pred box ở đâu, model đọc ra gì.
Phân tích nguyên nhân gốc: lỗi độ phân giải / lỗi ngôn ngữ (đọc sai) / lỗi grounding (khoanh lệch), có bằng chứng
(raw_response, thử lại với max_pixels cao hơn, crop...). Nếu các ca đã kiểm tra đều thành công, báo cáo trung thực
kết quả và giới hạn mẫu thử; không tạo hoặc bịa lỗi. Phân tích ca thành công có bằng chứng vẫn đáp ứng mục này.
Main không có cờ `max_pixels`; dùng bảng sweep và `raw_response`, không sửa CLI để chạy lại.

## 8. Kết luận & hạn chế

TODO
