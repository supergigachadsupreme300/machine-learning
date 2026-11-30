# PHASE 5.1 — UNICODE CLI FIX REPORT (BUG-13)

- **Ngày giờ thực hiện:** 2026-11-26 00:01 (+07:00)
- **Git HEAD trước fix:** `37a0de521090d719530c1af5b6c38c9b67851834`
- **Git HEAD sau fix:** `37a0de521090d719530c1af5b6c38c9b67851834`
- **Bug xử lý:** `BUG-13` (High / P0) — kèm khôi phục test `test_bug03_predict_cli_handles_unicode_path` về trạng thái xanh.

---

## 1. File đã sửa & tạo mới

- Sửa: `Danh-model/predict.py` (thêm `_configure_safe_stdio()`, `format_json_for_stream()`, cập nhật `main()`).
- Tạo mới: `Danh-model/tests/test_phase5_1_unicode_cli.py` (5 test cases).

---

## 2. Nguyên nhân gốc & Cách sửa

- **Nguyên nhân gốc:** `predict.py:main()` gọi trực tiếp `print(json.dumps(..., ensure_ascii=False))` ra `sys.stdout`. Trên môi trường Windows có console/pipe mặc định `cp1252`, việc ghi các ký tự tiếng Việt trong đường dẫn `image` gây `UnicodeEncodeError: 'charmap' codec can't encode character ...`.
- **Cách sửa:**
  1. `_configure_safe_stdio()`: Với `sys.stderr`, an toàn cấu hình `errors="replace"` (và UTF-8 nếu non-UTF) trong khối `try/except` không làm lỗi khi stream thiếu `.reconfigure()`. Với `sys.stdout`, nếu là interactive TTY không phải UTF-8 thì an toàn thử `reconfigure(encoding="utf-8", errors="replace")`.
  2. `format_json_for_stream(payload, stream)`: Ưu tiên xuất `ensure_ascii=False` (giữ nguyên Unicode đọc trực tiếp) nếu encoding hiện hành của `stream` mã hóa được toàn bộ chuỗi; nếu không (ví dụ pipe/redirected `cp1252`), chuyển sang `ensure_ascii=True` (chuẩn RFC 8259 với `\uXXXX`, bảo toàn 100% thông tin Unicode khi `json.loads()` giải mã mà không gây mojibake hay crash).
  3. Bọc `try/except UnicodeEncodeError` tại `print(output_text)` để phòng vệ tầng cuối cùng.
- **Tác động tới JSON contract:** Cấu trúc JSON (`image`, `status`, `label`, `raw_label`, `confidence`, `latency_ms`) giữ nguyên hoàn toàn.

---

## 3. Kiểm thử thực tế (Verification)

1. `PYTHONIOENCODING=cp1252 python -m pytest Danh-model/tests/test_phase5_1_unicode_cli.py Danh-model/tests/test_phase1_critical.py -k "bug13 or bug03" -v`:
   - **6 passed, 0 failed** (`12.05s`), bao gồm `test_bug03_predict_cli_handles_unicode_path`, piped `cp1252`, piped `utf-8`, redirected file `cp1252`, và mock stream không có `reconfigure()`.
2. Kiểm thử trực tiếp trên ảnh thật `CLICK` sao chép sang đường dẫn tiếng Việt dưới `PYTHONIOENCODING=cp1252`:
   - Kết quả: Exit code `0`, `status='OK'`, `label='CLICK'`, trường `image` khớp 100% đường dẫn Unicode gốc sau `json.loads()`.

---

## 4. Xác nhận bảo toàn & Phase tiếp theo

- Không sửa dataset gốc, không sửa `Quy-model/`, không ghi đè artifacts trong `Danh-model/models/`.
- **Phase tiếp theo:** **PHASE 5.2 — FIX BUG-14** (`train_and_tune(param_grid=...)` với custom/partial grid).
