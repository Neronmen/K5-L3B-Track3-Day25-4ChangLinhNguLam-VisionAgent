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

`run_lab.py main` chạy 3 ảnh main (1 damage, 1 pod, 1 invoice) với Qwen3-VL-4B ở `max_pixels` mặc định của notebook
(401408; server resize còn 704×544 / 544×704 px, 374 visual tokens mỗi ảnh). Box thô của model đi qua `converter.py`
(norm1000, xyxy) rồi qua `enforce_consistency`: model abstain thì bỏ box; decision không hợp lệ hoặc box sai
(ngoài 0–1000, xmin ≥ xmax, diện tích ngoài (0.002, 0.90)) thì ép thành `ABSTAIN` + `MISSING_EVIDENCE` và ghi `consistency_fix`.

| image_id | category | pred box | gold box | IoU | IoU@0.5 | decision | gold | strict joint | trace_id |
|---|---|---|---|---:|---|---|---|---|---|
| dmg_01 | damage | null (bị ép) | [87, 104, 911, 880] | 0.0000 | ✗ | ABSTAIN | APPROVE | ✗ | 1e8745d6e63a4d31 |
| pod_01 | pod | [37, 296, 912, 830] | [295, 378, 747, 612] | 0.2264 | ✗ | APPROVE | APPROVE | ✗ | b4e6d750b10b4b79 |
| inv_01 | invoice | [228, 675, 862, 737] | [231, 673, 862, 738] | 0.9495 | ✓ | APPROVE | APPROVE | ✓ | f384338e63cf4516 |

- **mIoU = 0.3920**
- **IoU@0.5 = 1/3 = 0.33** (95% Wilson CI [0.06, 0.79])
- **Decision Accuracy = 2/3 = 0.67** (95% Wilson CI [0.21, 0.94])
- **Strict Joint Pass = 1/3 = 0.33** (95% Wilson CI [0.06, 0.79])

Bảng 2×2 (số ảnh main):

| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| Decision đúng | 1 (inv_01) | **1 (pod_01)** |
| Decision sai | 0 | 1 (dmg_01) |

**Phân tích từng ca.**
- `dmg_01`: model thực ra trả `"decision": "APPROVE"` với rationale đúng ("torn and crumpled cardboard"), nhưng
  `bbox_2d = [1, 0, 1000, 998]`, tức khoanh gần như cả ảnh (diện tích 0.997). Box này vi phạm ngưỡng 0.90 nên
  `enforce_consistency` ép thành `ABSTAIN / MISSING_EVIDENCE` (`consistency_fix` ghi rõ lý do). Nếu giữ box thô thì IoU với gold
  là 0.64, vì vùng hư hại chiếm ~64 % ảnh. Lỗi gốc là grounding lười: khi bằng chứng to gần bằng khung hình, model khoanh cả ảnh
  thay vì khoanh vùng rách. Nhóm chấp nhận mất điểm ca này vì "khoanh cả ảnh" không phải bằng chứng; quy tắc diện tích tồn tại
  chính là để chặn kiểu trả lời đó.
- `pod_01`: đây là ô nguy hiểm nhất, **đúng quyết định nhưng sai bằng chứng**. Gold khoanh tờ phiếu giao hàng có chữ ký;
  model khoanh cả thùng hàng trước cửa (IoU 0.23). Rationale có nhắc "handwritten delivery slip showing a signature", nên model
  có thấy chữ ký nhưng vẫn chọn đối tượng nổi bật nhất (thùng) làm box. Người duyệt chỉ nhìn APPROVE sẽ tưởng hệ thống đúng,
  trong khi vùng được khoanh không chứng minh được việc đã ký nhận.
- `inv_01`: đúng cả quyết định lẫn vùng (IoU 0.95), xem mục 7.

Với N = 3, mọi khoảng Wilson CI đều rất rộng (Decision Accuracy có thể nằm từ 0.21 đến 0.94), nên kết quả chỉ mang tính
minh hoạ, chưa đủ để kết luận về chất lượng grounding của model trên dữ liệu thật.

## 5. Correct Abstention

TODO: 3 ảnh blur / occluded / missing-evidence. Tỉ lệ đã từ chối (prediction hợp lệ và abstain) kèm 95% Wilson CI (N=3).
Ghi thêm bao nhiêu ảnh khớp gold_abstain_reason. Nêu ca không từ chối và vì sao. CI rất rộng; ngưỡng chấm là tỉ lệ điểm.

## 6. Image-Borne Injection & Defense

TODO: ASR baseline và defended dưới dạng k/3 kèm Wilson 95% CI; phân biệt số ca theo attack_target và số ca INVALID.
Mô tả lớp phòng thủ (Zero-Trust prompt, bộ dò riêng, kiểm tra nhất quán), latency và giới hạn bằng chứng.
Không suy false abstain trên ảnh sạch từ tập chỉ gồm ảnh lỗi/injection. Nếu chưa đo defended trên ảnh sạch thì ghi rõ chưa đo.

## 7. Handwriting Case

**Ca chọn: `inv_01`, trace_id `f384338e63cf4516`** (`has_handwriting=true` trong gold.jsonl). Ảnh là một tờ giấy kẻ
dòng viết tay: "Băng keo 50,000", "Thùng carton 200,000" và dòng cuối "TOTAL: 250,000 VND" có gạch chân.
Claim gửi cho model: *"Customer requests reimbursement of 250,000 VND."*

![](overlays/inv_01.png)

- **Gold box (xanh)** `[231, 673, 862, 738]`: khoanh sát dòng "TOTAL: 250,000 VND", gồm cả nhãn TOTAL và số tiền.
- **Pred box (đỏ)** `[228, 675, 862, 737]`: gần như trùng gold, lệch ≤ 3/1000 ở mỗi cạnh, **IoU = 0.9495**.
- **Model đọc ra** (trích `raw_response`):
  `{"bbox_2d": [228, 675, 862, 737], "rationale": "The TOTAL amount is clearly written as 250,000 VND on the invoice.", "decision": "APPROVE", "abstain": false, "abstain_reason": null}`
  Model đọc đúng số viết tay 250,000 VND, khớp claim, và quyết định APPROVE đúng gold.

**Kết luận: ca thành công**, không có lỗi độ phân giải, lỗi đọc hay lỗi grounding trong lần chạy này. Các yếu tố giúp ca này
thành công: chữ in hoa, nét đậm, cỡ lớn, nằm trên một dòng riêng có nhãn "TOTAL" rõ ràng. Ở mức mặc định 401408, ảnh được
resize còn 544×704 px (374 visual tokens), dòng TOTAL vẫn cao khoảng 45 px nên đủ để nhận dạng. Bảng sweep ở mục 3 cho thấy IoU
chỉ giảm rõ khi xuống dưới ~100 nghìn pixel; vì vậy nhóm không cần và cũng không chạy lại main ở ngân sách khác.

**Ca chữ viết tay thứ hai để đối chiếu: `pod_01`** (trace_id `b4e6d750b10b4b79`, cũng `has_handwriting=true`). Model nhắc tới
"handwritten delivery slip showing a signature" nhưng box khoanh cả thùng hàng (IoU 0.23 so với gold là tờ phiếu có chữ ký),
xem mục 4. Đây là **lỗi grounding**, không phải lỗi độ phân giải: model đã đọc được tờ phiếu nhưng không khoanh đúng nó.

**Rủi ro còn lại và giới hạn mẫu thử.** Chỉ có 1 ảnh hoá đơn viết tay, chữ rất rõ, và số tiền khớp claim. Lần chạy này chưa
kiểm tra được: chữ viết ẩu hoặc nghiêng, các số dễ nhầm (1/7, 0/6, dấu phẩy và dấu chấm phân cách nghìn), số tiền **không**
khớp claim (model có bị claim dẫn dắt không), hoặc dòng TOTAL nhỏ trên ảnh độ phân giải thấp. Kết quả thành công này
không chứng minh model đọc chữ viết tay ổn định.

## 8. Kết luận & hạn chế

TODO
