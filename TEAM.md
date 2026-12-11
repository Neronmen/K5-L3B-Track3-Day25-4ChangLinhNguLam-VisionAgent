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
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## NguyenNgocNinh-2A202603774

- Vai trò: Data & Probe Lead
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## NguyenTrongLam-2A202603817

- Vai trò: Core Pipeline Lead
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## VuXuanHieu-2A202603860

> Bản nháp có Codex hỗ trợ; Hiếu cần đọc lại, xác nhận đóng góp và chỉ giữ những nội dung mình giải thích được trước khi nộp.

- Vai trò: Stress Test & QA Lead
- Phần đã làm (file / commit): Dùng Codex hỗ trợ viết `DEFENDED_SYSTEM_PROMPT` (commit đầu `c335f5d`), tạo ba ảnh injection bằng ImageGen và bàn giao Người 2 gán nhãn; chạy stress trên endpoint thật, kiểm tra trace và tái dựng prediction; soạn mục 0, 5, 6, 8 của report. Bổ sung các hàm bonus B1/B2/B3/BA/BB/BD/BE, giữ phần B4/BC/BF Khoa đã viết, chạy và phân tích tám bonus B1/B3/B4/BA/BB/BC/BE/BF với trace riêng. Không khai kết quả thực nghiệm B2/BD khi thiếu dữ liệu chéo nhóm/nhãn người độc lập.
- Điều đã hiểu được (dự thảo để xác nhận): Quyết định đúng chưa bảo đảm khoanh vùng bằng chứng đúng; ASR=0 trên ba ảnh không chứng minh hệ thống an toàn. Self-consistency đo đồng thuận, có thể đồng thuận 5/5 mà vẫn sai. Kiểm tra số học đúng vẫn có thể báo nhầm nếu VLM đọc sai TOTAL; zoom cần quản lý lượt tool và điều kiện dừng. Wilson CI với mẫu nhỏ rất rộng.
- Khó khăn và cách xử lý (đối chiếu phiên làm việc): Endpoint ngrok cũ bị offline, chuyển sang URL/key mới do nhóm cung cấp; giữ key ngoài repo. Phân biệt lỗi model không nhận thiếu bằng chứng với pipeline ép abstain do box quá lớn. Giữ nguyên raw trace, ghi lại cả ca zoom lặp tool và dùng thí nghiệm có trace để đánh giá việc làm rõ prompt; không sửa box, nhãn hoặc kết quả để tăng điểm.
