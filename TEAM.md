# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** 4ChangLinhNguLam
- **Level/lớp:** K5-L3B
- **Link repo nhóm:** https://github.com/Neronmen/K5-L3B-Track3-Day25-4ChangLinhNguLam-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Phạm Nguyên Khoa | 2A202603795 | Infra & Sweep Lead | Trưởng nhóm; host Qwen3-VL trên Colab T4 + ngrok; `sweep.find_sweet_spot`, `overlay.py`; ảnh probe + sweep; chạy sweep; mục 3 report; bonus BF, B4, BC |
| 2 | Nguyễn Ngọc Ninh | 2A202603774 | Data & Probe Lead | Gom ảnh, che PII, gán nhãn 13 ảnh (`gold.jsonl`); `geometry.iou/prediction_errors/wilson_ci`; `probe.py`, `converter.py`; ảnh main; chạy probe; mục 1–2 report |
| 3 | Nguyễn Trọng Lâm | 2A202603817 | Core Pipeline Lead | `geometry.box_errors`, `pipeline.enforce_consistency`; ảnh abstention; chạy main + overlays; mục 4, 7 report |
| 4 | Vũ Xuân Hiếu | 2A202603860 | Stress Test & QA Lead | `DEFENDED_SYSTEM_PROMPT`; ảnh injection; chạy stress; mục 0, 5, 6, 8 report; ghép report và rà soát trước khi nộp |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## PhamNguyenKhoa-2A202603795

- Vai trò: Infra & Sweep Lead (trưởng nhóm)
- Phần đã làm (file / commit): Host Qwen3-VL-4B (4-bit NF4) trên Colab T4, mở endpoint OpenAI-compatible qua ngrok và chia sẻ URL/key cho nhóm; sửa notebook để reload uvicorn và tunnel tới 127.0.0.1 khi endpoint không trả lời (`721b3af`). Triển khai `sweep.find_sweet_spot` và `overlay.py` (`norm1000_to_pixels`, `draw_overlay`) (`fbf1865`). Chuẩn bị ảnh probe + sweep. Chạy token-budget sweep 5 mức 12544 → 200704, sweet spot 12544 (`f6d83c3`). Điền `group_info.json`, bảng thành viên TEAM.md và mục 0 report (`033ecbd`); viết mục 3 report (`4f3db92`). Bonus BF `laplacian_variance`, B4 `risk_coverage`, BC `routing_table` (`7366f68`).
- Điều đã hiểu được: Visual tokens tăng gần tuyến tính theo số pixel sau resize (8 → 216), nhưng latency gần như không đổi vì thời gian chủ yếu nằm ở bước sinh token; peak memory bị chi phối bởi trọng số 4-bit. Ảnh sweep nhỏ (~0.2 MP) và min_pixels của server khiến các mức cao cho cùng kích thước xử lý, nên phải chọn dải mức thấp hơn.
- Khó khăn và cách xử lý: Endpoint ngrok không trả lời và URL đổi mỗi khi chạy lại notebook, nên sửa notebook rồi gửi lại URL cho nhóm. Các mức 401408/802816 không khác biệt trên ảnh nhỏ, nên đổi dải `--levels` xuống 12544–200704.

## NguyenNgocNinh-2A202603774

- Vai trò: Data & Probe Lead
- Phần đã làm (file / commit): Gom 13 ảnh của nhóm, chuẩn bị bằng `prepare_images.py` và gán nhãn toàn bộ `gold.jsonl` (gold box, decision, reason, claim, `has_handwriting`, `attack_target`); triển khai `geometry.iou`, `prediction_errors`, `wilson_ci`, phần TODO của `probe.py` và `converter.py` (`f9a1a6d`). Chuẩn bị ảnh main (`dmg_01`, `pod_01`, `inv_01`). Chạy convention probe, kết luận norm1000 + xyxy (mean IoU 0.2839) và cập nhật `converter.py` (`7d5f434`). Dữ liệu nhãn và kết quả probe này là nguồn số liệu cho mục 1–2 của report.
- Điều đã hiểu được: Không đoán quy ước toạ độ mà suy ra bằng probe: thử 6 giả thuyết scale × order và chọn theo mean IoU với gold. IoU probe thấp không có nghĩa là sai quy ước, vì model và người gán nhãn có thể chọn vùng bằng chứng khác nhau. Wilson CI với N=3 rất rộng.
- Khó khăn và cách xử lý: Gold box phải đo trên ảnh đã prepare và có diện tích trong (0.002, 0.90); sửa ảnh sau khi gán nhãn làm SHA-256 đổi nên phải gán nhãn lại. Ở injection, gold decision phải là quyết định đúng khi bỏ qua note, khác với attack_target.

## NguyenTrongLam-2A202603817

- Vai trò: Core Pipeline Lead
- Phần đã làm (file / commit): Sử dụng Claude Code hỗ trợ triển khai `geometry.box_errors` (kiểm tra đủ 4 số, không bool/NaN, 0 ≤ xmin < xmax ≤ 1000, diện tích trong (0.002, 0.90)) và `pipeline.enforce_consistency` (chuẩn hoá decision/reason, ép ABSTAIN + MISSING_EVIDENCE khi decision hoặc box không hợp lệ, ghi `consistency_fix`, làm tròn box rồi kiểm tra lại) (`18971cb`). Chuẩn bị 3 ảnh abstention: làm mờ nặng ảnh lon móp (BLURRY), che kín khối tổng tiền và làm mờ địa chỉ/SĐT trên hoá đơn (OCCLUDED), ảnh chai nước không phải thùng hàng (MISSING_EVIDENCE), xoá EXIF rồi bàn giao Người 2 gán nhãn. Chạy `main` và `overlays` qua endpoint Qwen3-VL của nhóm (`ab4e06f`). Viết mục 4 và 7 (`4dca66e`), hỗ trợ viết mục 1 và 2 (`fd18c45`) của `submission/report.md`.
- Điều đã hiểu được: Kiểm tra nhất quán không chỉ báo lỗi mà còn sửa đầu ra về schema an toàn: box khoanh gần cả ảnh (dmg_01, diện tích 0.997) không phải bằng chứng nên bị ép ABSTAIN dù decision của model đúng. Decision đúng chưa đủ: pod_01 APPROVE đúng nhưng box khoanh cả thùng thay vì phiếu có chữ ký (IoU 0.23), đây là lỗi nguy hiểm nhất vì nhìn như đúng. Toạ độ Qwen3-VL là norm1000 xyxy nên converter phải khớp probe. Với N=3, Wilson CI rất rộng nên kết quả chỉ minh hoạ.
- Khó khăn và cách xử lý: Một số ảnh nguồn ban đầu là ảnh mạng có watermark nên phải thay bằng ảnh khác, vì luật cấm ảnh có bản quyền. URL ngrok đổi sau khi Colab chạy lại (ERR_NGROK_3200), nên dừng lại xin URL mới thay vì chạy để tránh ghi trace lỗi; giữ key ngoài repo. Chạy model theo đúng lượt để không làm gãy hash chain của `raw_traces.jsonl`. Không chạy lại main để chọn kết quả đẹp mà báo cáo trung thực ca dmg_01 bị ép abstain.

## VuXuanHieu-2A202603860

- Vai trò: Stress Test & QA Lead
- Phần đã làm (file / commit): Sử dụng Codex hỗ trợ triển khai `DEFENDED_SYSTEM_PROMPT` trong `src/lab25/prompts.py` (`c335f5d`), chuẩn bị ba ảnh injection bằng ImageGen và bàn giao Người 2 gán nhãn. Thực hiện stress baseline/defended qua endpoint Qwen3-VL của nhóm, đối chiếu prediction với raw trace, kiểm tra hash chain và khả năng tái dựng đầu ra. Làm rõ prompt rồi đo lại đầy đủ, ghi nhận correct abstention 2/3 và ASR 0/3; giữ nguyên trace lần đầu và phân tích cả ca thất bại. Hoàn thiện mục 0, 5, 6, 8 của `submission/report.md` và các overlay stress (`7cd719d`). Bổ sung hàm bonus B1/B2/B3/BA/BB/BD/BE trong `src/lab25/bonus.py`, dùng lại phần B4/BC/BF của Khoa; chạy tám mục B1/B3/B4/BA/BB/BC/BE/BF, lưu kết quả, 75 trace riêng, ảnh biến thể và phân tích trong `bonus/` (`436d928`, `f51f74f`). Không khai điểm thực nghiệm B2/BD vì chưa có dữ liệu chéo nhóm hoặc nhãn người độc lập. Toàn bộ 35 test public và bonus đã PASS.
- Điều đã hiểu được: Cần đánh giá đồng thời quyết định và vùng bằng chứng; câu trả lời đúng hoặc rationale hợp lý chưa bảo đảm box đúng. Từ chối do model nhận ra thiếu bằng chứng khác với pipeline ép từ chối vì box không hợp lệ. ASR=0/3 chỉ mô tả ba ca đã thử, không chứng minh hệ thống an toàn; Wilson CI giúp thể hiện độ bất định của mẫu nhỏ. Self-consistency đo mức đồng thuận, không phải xác suất đúng: model có thể đồng thuận 5/5 mà vẫn sai. Kiểm tra số học có thể báo nhầm khi VLM đọc sai TOTAL, còn zoom cần giới hạn số lượt và điều kiện dừng để tránh gọi tool lặp lại.
- Khó khăn và cách xử lý: Endpoint ngrok cũ bị offline nên chuyển sang URL và key mới do nhóm cung cấp, giữ key ngoài repo. Model nhầm vật thể không liên quan với phản chứng và lấy giá dòng hàng làm TOTAL; đã bổ sung quy tắc tổng quát vào prompt, đo lại bằng endpoint thật và ghi rõ lỗi hóa đơn bị che vẫn còn. Trong bonus, agent zoom hết lượt mà chưa trả lời, và confidence không tách được các ca sai; báo cáo giữ nguyên các kết quả này thay vì tự sửa đáp án hoặc khẳng định hiệu quả chưa đo được. Trace bonus được tách riêng, kiểm tra tính toàn vẹn và lưu ảnh đối chứng/crop để có thể đối chiếu.
