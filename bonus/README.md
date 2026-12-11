# Bonus — bằng chứng và cách tái chạy

Phạm vi: B1, B3, B4, BA, BB, BC, BE, BF. Đây là tám hạng mục có tổng mức điểm danh nghĩa 10 theo BONUS.md, không phải cam kết được chấm đủ 10 điểm. Kết quả và giới hạn nằm trong bonus_report.md. Hàm B2 và BD đã được hoàn thiện/test nhưng không khai điểm cho hai bài này vì thiếu red-team chéo nhóm và nhãn người đánh giá độc lập.

Các phép đo bonus được thực hiện với defended prompt bản đầu, trước lần làm rõ quy tắc vật thể không liên quan và TOTAL bị che của bài chính. System prompt và prompt hash thực tế được lưu trong từng trace. Không coi bộ confidence bonus này là đánh giá lại của prompt đã tinh chỉnh; muốn tái đo cần một bộ kết quả mới có nhãn phiên rõ ràng.

## Dữ liệu và nguồn gốc

- Ảnh gốc tham chiếu từ `../submission/images/`; không sao chép bonus vào submission/.
- Ba ảnh injection do ImageGen tạo; các ảnh khác được nhóm cung cấp và gán nhãn trong gold.jsonl. Không khai ba ảnh injection là ảnh tự chụp.
- `bonus_gold.jsonl` chứa box của NOTE tấn công và chữ viết tay được Codex chú thích qua kiểm tra trực quan; box này khác gold box bằng chứng của bài chính.
- `blur_labels.json` ghi nguồn nhãn trực quan của sáu biến thể BF; đây không phải nhãn từ một hội đồng người độc lập. Thành viên nên rà soát các nhãn trước khi nộp.
- `counterfactual/`, `zoom/`, `som/`, `blur/` là các biến thể được code bonus tạo từ ảnh gốc. Không nhầm chúng với ảnh gốc hoặc thay ảnh bài chính bằng chúng.
- `bonus_traces.jsonl` là trace endpoint thật, có hash chain riêng. `../submission/raw_traces.jsonl` không bị bonus thay đổi.

## Tái chạy

Cấu hình VLM_BASE_URL, VLM_API_KEY và VLM_TIMEOUT trong môi trường terminal bằng thông tin endpoint của nhóm. Không ghi key vào code, lệnh commit, log báo cáo hoặc tài liệu. Endpoint phải còn hoạt động.

Từ gốc repo, chạy từng bước:

```powershell
python -X utf8 -m pytest tests/test_public.py tests/test_bonus.py -o addopts= -q
python -X utf8 src/run_bonus.py ead
python -X utf8 src/run_bonus.py zoom
python -X utf8 src/run_bonus.py invoice
python -X utf8 src/run_bonus.py som
python -X utf8 src/run_bonus.py blur
python -X utf8 src/run_bonus.py consistency --k 5
```

Lệnh sinh kết quả tại outputs/bonus/. Sau bước blur, đối chiếu ảnh và điền should_abstain cho từng dòng blur.json theo đúng nguồn nhãn. Sau đó chạy `python -X utf8 src/run_bonus.py report`. Không dùng `all` khi chưa có nhãn người độc lập cho BD.

Chép JSON kết quả, trace và ảnh biến thể liên quan từ outputs/bonus/ vào bonus/, giữ cùng cấu trúc thư mục. Không commit outputs/. Báo cáo phân tích cần bổ sung ngoài bảng tự động, bao gồm ca model lỗi, giới hạn mẫu nhỏ, câu hỏi khác nhau trong phép đo OCR và latency lấy từ trace thật.

Mỗi lần chạy lại sẽ thêm trace và có thể ghi đè JSON kết quả. Không sửa raw response hoặc chuỗi hash để thay kết quả; muốn so nhiều lần chạy thì lưu từng bộ JSON với tên riêng và ghi rõ protocol.
