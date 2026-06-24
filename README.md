# Web API sắc thái nội dung trên môi trường số  (ViBERT)

Dự án tinh chỉnh (Fine-tuning) và triển khai mô hình học sâu `BERT` với kiến trúc API FastAPI, có khả năng phân biệt văn bản Tích cực (POS), Tiêu cực (NEG), Trung lập (NEU). Đặc biệt đã tích hợp khiên bảo mật kiểm tra ngôn ngữ và chuẩn hóa dữ liệu nhiễu.

---

## 1. Yêu cầu Cài đặt (Requirements)

Phiên bản tương thích ổn định nhất đã được thử nghiệm:
- **Ngôn ngữ:** **Python 3.12** (khuyến nghị) hoặc 3.10. **Không dùng Python 3.13:** bộ `transformers==4.41.2` / `tokenizers==0.19.1` không có wheel cho 3.13 và build từ mã nguồn sẽ lỗi PyO3.
- **Driver GPU:** NVIDIA CUDA Driver 12.0 trở xuống tương thích PyTorch cu118 (Nếu chạy máy host nội bộ).

Tạo môi trường ảo với Python 3.12 rồi cài phụ thuộc (macOS Homebrew: thường là `python3.12`):
```bash
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r req.txt
```

Nếu đã dùng [pyenv](https://github.com/pyenv/pyenv), file `.python-version` trong repo sẽ chọn nhánh 3.12; sau đó `python -m venv .venv` như trên.
*(Nếu cài đặt trên môi trường có Card màn hình rời hãng NVIDIA, hệ thống sẽ tự động tải PyTorch phiên bản tăng tốc cu118).*

---

## 2. Các Bước Chạy Dự Án

### Bước 1: Tiền Xử Lý Dữ Liệu
Chạy luồng gộp dữ liệu giữa tập dữ liệu chuẩn Kaggle (UIT-VSFC) và các bộ câu nói mở rộng ngoài đời thật (Custom Data) để tạo thư viện tri thức đa chiều.
```bash
python 1_prepare_data.py
```
**Kết quả:** Sẽ sinh ra file `train_clean.csv` dưới thư mục `./data`.

### Bước 2: Huấn Luyện (Fine-Tune) Mô Hình
Tiến hành nạo vét não bộ của mô hình nguyên gốc để dạy thêm các dữ liệu mới và ánh xạ lại Index Nhãn (Label Mapping). Tùy chọn 3 Epoch.
```bash
python 2_train_model.py
```
**Kết quả:** Bụi bặm qua đi, tàng thư mô hình trọng số mới toanh sẽ được thiết lập tự động lưu vào `./visobert_finetuned`.

*(Lưu ý: Nếu không có GPU NVIDIA mà chỉ chạy bằng CPU thì quá trình Train khá mất thời gian do giới hạn phần cứng).*

### Bước 3: Đưa Lên Chạy Trực Tiếp Website
Khởi động cổng API và Giao diện UI Glassmorphism hiện đại:
```bash
python app.py
```
**Kết quả:** Hệ thống sẽ In ra cửa sổ Terminal xác nhận sử dụng thư mục `./visobert_finetuned` và mở Server ứng dụng tại cổng `9087`.
Truy cập qua trình duyệt Web: `http://localhost:9087`

---

## 3. Kiến trúc Cốt Lõi

1. **Auto Fallback CPU/GPU:** Tự động điều hướng quá trình giải mã sang CPU nếu không có Card Màn Hình. Giúp App không bao giờ văng.
2. **LangDetect Shield:** Lớp bảo vệ chặn đứng mọi cố gắng nhập văn bản gây nghẽn bằng các từ viết tắc ("jsjaosn") hoặc các thứ ngôn ngữ quặc quéo. Nếu gõ sai ngôn ngữ có nghĩa, web sẽ báo lỗi thẳng thay vì chuyển cho AI gánh toán học vô ích.
3. **Mô hình Khắc phục Tokenizer:** Dấu chấm dứt mộng đau của các chuỗi Char BPE. Hệ thống vận hành nhờ bản `transformers==4.41.2` chuẩn bài!
