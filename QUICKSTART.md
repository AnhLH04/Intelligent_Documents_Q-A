# 🚀 Hướng dẫn Cài đặt và Sử dụng Nhanh

## Bước 1: Cài đặt Hệ thống

### Windows (PowerShell)
```powershell
# Clone repository (nếu từ Git)
git clone https://github.com/AnhLH04/Intelligent_Documents_Q-A.git
cd Intelligent_Documents_Q-A

# Cài đặt hệ thống
.\\scripts\\run.ps1 -Command install
```

### Linux/Mac (Bash)
```bash
# Clone repository (nếu từ Git)
git clone https://github.com/AnhLH04/Intelligent_Documents_Q-A.git
cd Intelligent_Documents_Q-A

# Cài đặt hệ thống
./scripts/run.sh install
```

## Bước 2: Cấu hình

1. **Chỉnh sửa file `.env`** và thêm API keys:
   ```env
   GEMINI_API_KEY="your_gemini_api_key_here"
   OPENAI_API_KEY="your_openai_api_key_here"  # Tùy chọn
   LOCAL_LLM_ENDPOINT="http://localhost:8000/v1"  # Cho local models
   ```

2. **Khởi động Qdrant** (Vector Database):
   ```bash
   docker run -p 6333:6333 -p 6334:6334 \\
       -v $(pwd)/qdrant_storage:/qdrant/storage \\
       qdrant/qdrant
   ```

## Bước 3: Thêm Tài liệu

Sao chép tài liệu (PDF, hình ảnh) vào thư mục `data/raw/`:
```
data/
├── raw/
│   ├── document1.pdf
│   ├── scan1.jpg
│   └── report.png
```

## Bước 4: Xử lý Tài liệu (Ingestion)

### Windows
```powershell
.\\scripts\\run.ps1 -Command ingest
```

### Linux/Mac
```bash
./scripts/run.sh ingest
```

## Bước 5: Khởi động API Server

### Windows
```powershell
.\\scripts\\run.ps1 -Command api
```

### Linux/Mac
```bash
./scripts/run.sh api
```

API sẽ chạy tại: `http://localhost:8000`

## Bước 6: Sử dụng Hệ thống

### Sử dụng Demo Client
```bash
# Chế độ tương tác
python demo_client.py --interactive

# Hỏi câu hỏi trực tiếp
python demo_client.py --query "Tài liệu nói về vấn đề gì?"

# Kiểm tra tình trạng hệ thống
python demo_client.py --health
```

### Sử dụng Web Interface
Truy cập: `http://localhost:8000/docs` để xem Swagger UI

### Sử dụng API trực tiếp
```python
import requests

# Hỏi câu hỏi
response = requests.post("http://localhost:8000/query", json={
    "query": "Tài liệu này nói về chủ đề gì?",
    "language": "vietnamese"
})

print(response.json()["answer"])
```

## 🔧 Lệnh Hữu ích

### Kiểm tra Tình trạng Hệ thống
```bash
# Windows
.\\scripts\\run.ps1 -Command status

# Linux/Mac  
./scripts/run.sh status
```

### Xem Thống kê
```bash
python demo_client.py --stats
```

### Dọn dẹp Hệ thống
```bash
# Windows
.\\scripts\\run.ps1 -Command clean

# Linux/Mac
./scripts/run.sh clean
```

## 🎯 Các Endpoint API Chính

- **POST /query** - Hỏi câu hỏi
- **POST /upload** - Tải lên file đơn lẻ
- **POST /ingest** - Xử lý thư mục tài liệu
- **GET /health** - Kiểm tra tình trạng
- **GET /stats** - Xem thống kê
- **GET /providers** - Xem các LLM provider

## 🆘 Khắc phục Sự cố

### Lỗi kết nối Qdrant
```bash
# Khởi động Qdrant
docker run -p 6333:6333 qdrant/qdrant

# Kiểm tra kết nối
curl http://localhost:6333/collections
```

### Lỗi thiếu API Key
Đảm bảo đã cấu hình API key trong file `.env`:
```env
GEMINI_API_KEY="your_actual_api_key"
```

### Lỗi PaddleOCR
```bash
# Cài đặt lại dependencies
pip install paddlepaddle paddleocr
```

### Lỗi memory khi xử lý file lớn
Điều chỉnh trong `config.yaml`:
```yaml
text_splitter:
  chunk_size: 500  # Giảm kích thước chunk
embedding:
  batch_size: 16   # Giảm batch size
```

## 📱 Sử dụng với Local Models

### Khởi động vLLM
```bash
python -m vllm.entrypoints.openai.api_server \\
    --model microsoft/DialoGPT-medium \\
    --port 8001
```

### Cấu hình trong .env
```env
LOCAL_LLM_ENDPOINT="http://localhost:8001/v1"
DEFAULT_LOCAL_MODEL="microsoft/DialoGPT-medium"
```

---

🎉 **Chúc bạn sử dụng vui vẻ!** 

Để được hỗ trợ, vui lòng tạo issue trên GitHub hoặc xem tài liệu chi tiết trong `README.md`.