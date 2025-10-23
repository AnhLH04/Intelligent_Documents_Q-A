# Intelligent_Documents_Q-A

**Intelligent_Documents_Q-A** là một hệ thống Hỏi-Đáp thông minh (Q&A) được xây dựng dựa trên kiến trúc RAG (Retrieval-Augmented Generation) tiên tiến. Hệ thống cho phép người dùng "trò chuyện" với bộ tài liệu nội bộ, kể cả các tài liệu dạng scan, hình ảnh nhờ khả năng tích hợp OCR mạnh mẽ.

## 🚀 Giới thiệu

Trong môi trường doanh nghiệp, kiến thức quý giá thường bị "mắc kẹt" trong các tài liệu phi cấu trúc như file PDF, hợp đồng scan, báo cáo, hay hình ảnh. Intelligent_Documents_Q-A được sinh ra để giải quyết vấn đề này, biến kho tài liệu tĩnh thành một cơ sở tri thức động, nơi người dùng có thể đặt câu hỏi bằng ngôn ngữ tự nhiên và nhận về câu trả lời chính xác, được tổng hợp trực tiếp từ nội dung tài liệu.

## ✨ Tính năng nổi bật

*   **🔍 Nhận dạng ký tự quang học (OCR) mạnh mẽ**: Tích hợp **PaddleOCR**, cho hiệu quả cao trong việc nhận dạng văn bản tiếng Việt từ các file scan, PDF, và hình ảnh.
*   **✂️ Chia nhỏ văn bản thông minh (Smart Chunking)**: Thay vì chia nhỏ văn bản một cách máy móc, hệ thống thực hiện **chunking dựa trên tiêu đề (title)**, giúp giữ vững ngữ cảnh và tính mạch lạc của thông tin trong mỗi đoạn.
*   **⚡ Kiến trúc RAG nâng cao**:
    *   **Retrieval (Truy vấn)**: Sử dụng **Qdrant** làm Vector Database, đảm bảo tốc độ tìm kiếm tương đồng (similarity search) cực nhanh và khả năng mở rộng cho hàng triệu tài liệu.
    *   **Reranking (Sắp xếp lại)**: Sau khi truy vấn, hệ thống áp dụng một bước **Reranker với Cross-Encoder** để đánh giá lại mức độ liên quan của các đoạn văn bản được tìm thấy, giúp tăng độ chính xác của ngữ cảnh cung cấp cho LLM.
*   **🧠 Sinh câu trả lời linh hoạt (Flexible Generation)**:
    *   Sử dụng **LiteLLM** làm lớp trung gian, cho phép dễ dàng chuyển đổi giữa các nhà cung cấp mô hình ngôn ngữ lớn (LLM).
    *   Hỗ trợ gọi API tới các dịch vụ đám mây như **Google Gemini**.
    *   Hỗ trợ gọi tới các model tự host (self-hosted) thông qua các endpoint được tối ưu hóa bởi **vLLM/SGLang**.

## 🏗️ Kiến trúc hệ thống

Hệ thống hoạt động theo hai luồng chính: **Nạp dữ liệu (Ingestion)** và **Hỏi-Đáp (Q&A)**.

**1. Luồng nạp dữ liệu (Ingestion Pipeline)**
```mermaid
graph TD
    A[Tài liệu gốc <br> (PDF, JPG, PNG)] --> B{PaddleOCR};
    B --> C[Trích xuất Text];
    C --> D[Chunking theo Tiêu đề];
    D --> E[Tạo Embeddings];
    E --> F[(Qdrant Vector DB)];
```

**2. Luồng Hỏi-Đáp (Q&A Pipeline)**
```mermaid
graph TD
    A[Câu hỏi người dùng] --> B[Tạo Embedding cho câu hỏi];
    B --> C{Qdrant: Tìm kiếm tương đồng};
    C --> D[Top-K chunks];
    D --> E{Cross-Encoder Reranker};
    E --> F[Top-N chunks liên quan nhất];
    F --> G{LiteLLM Client <br> (Gemini / vLLM / SGLang)};
    G -- "Ngữ cảnh + Câu hỏi" --> H[LLM xử lý];
    H --> I[Câu trả lời];
```

## 📂 Cấu trúc thư mục

```
.
├── data/
│   ├── raw/                  # Nơi chứa tài liệu gốc
│   └── processed/            # (Tùy chọn) Lưu kết quả sau OCR
├── manager/
│   ├── core/
│   │   ├── ocr_processor.py  # Module tích hợp PaddleOCR
│   │   ├── text_splitter.py  # Logic chunking theo tiêu đề
│   │   ├── embedder.py       # Module tạo vector embeddings
│   │   └── vector_store.py   # Client tương tác với Qdrant
│   │
│   ├── pipelines/
│   │   ├── ingestion.py      # Kịch bản chạy luồng nạp dữ liệu
│   │   └── qa.py             # Logic xử lý câu hỏi, truy vấn, rerank và sinh câu trả lời
│   │
│   ├── api/                  # API server (FastAPI)
│   │   ├── main.py
│   │   └── models.py
│   │
│   └── utils/
│       └── litellm_client.py # Class LiteLLMClient để gọi các LLM khác nhau
│
├── scripts/
│   └── run.sh                # Script tiện ích để chạy các tác vụ
│
├── .env                      # Lưu trữ API keys và các biến môi trường
├── .env.example              # File mẫu cho .env
├── config.yaml               # Cấu hình các tham số của hệ thống
├── requirements.txt          # Danh sách thư viện Python
└── README.md                 # Chính là file này
```

## 🛠️ Cài đặt và Chuẩn bị

### 1. Yêu cầu hệ thống
*   Python 3.9+
*   Docker và Docker Compose (khuyến nghị để chạy Qdrant)
*   Các dependencies hệ thống cho PaddleOCR (chi tiết xem tại [tài liệu của PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR))

### 2. Các bước cài đặt
1.  **Clone repository:**
    ```bash
    git clone https://github.com/AnhLH04/Intelligent_Documents_Q-A.git
    cd Intelligent_Documents_Q-A
    ```

2.  **Tạo và kích hoạt môi trường ảo (khuyến nghị):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # Trên Windows: venv\Scripts\activate
    ```

3.  **Cài đặt các thư viện Python:**
    ```bash
    ./scripts/run.sh install
    ```

4.  **Chạy Qdrant bằng Docker:**
    ```bash
    docker run -p 6333:6333 -p 6334:6334 \
        -v $(pwd)/qdrant_storage:/qdrant/storage \
        qdrant/qdrant
    ```

5.  **Cấu hình biến môi trường:**
    *   Tạo file `.env` từ file mẫu: `cp .env.example .env`
    *   Mở file `.env` và điền các thông tin cần thiết (API key cho Gemini, URL của Qdrant, địa chỉ endpoint của model local...).

    **Nội dung file `.env.example`:**
    ```env
    # Qdrant Configuration
    QDRANT_URL="http://localhost:6333"

    # Gemini API Key
    GEMINI_API_KEY="your_gemini_api_key_here"

    # Local LLM Endpoint (if using vLLM/SGLang)
    LOCAL_LLM_ENDPOINT="http://localhost:8000/v1"
    ```

## 💡 Hướng dẫn sử dụng

### 1. Chuẩn bị tài liệu
*   Copy tất cả các tài liệu (PDF, JPG, PNG...) bạn muốn hệ thống học vào thư mục `data/raw/`.

### 2. Nạp dữ liệu vào hệ thống (Ingestion)
*   Chạy lệnh sau. Quá trình này sẽ thực hiện OCR, chunking, embedding và lưu vào Qdrant.
    ```bash
    ./scripts/run.sh ingest
    ```

### 3. Khởi chạy API Server
*   Để cung cấp endpoint cho các ứng dụng khác, chạy lệnh:
    ```bash
    ./scripts/run.sh api
    ```
    API sẽ có sẵn tại `http://localhost:8000` và tài liệu Swagger UI tại `http://localhost:8000/docs`.

### 4. Khởi chạy giao diện người dùng (Streamlit - nếu có)
*   Nếu bạn có xây dựng giao diện demo, chạy lệnh:
    ```bash
    ./scripts/run.sh ui
    ```

## ⚙️ Cấu hình
*   **`config.yaml`**: File này chứa các tham số quan trọng để bạn tinh chỉnh hệ thống mà không cần sửa code, ví dụ:
    *   Tên collection trong Qdrant.
    *   Tên model embedding.
    *   Tên model cross-encoder.
    *   Các tham số `top_k` cho retrieval và reranking.
    *   Kích thước chunk, độ chồng chéo (overlap).
*   **`.env`**: Dùng để lưu trữ các thông tin nhạy cảm như API keys, credentials. **Không bao giờ commit file này lên Git.**

## 🛣️ Lộ trình phát triển (Roadmap)
- [ ] Xây dựng giao diện người dùng hoàn chỉnh bằng Streamlit/Gradio.
- [ ] Tích hợp cơ chế đánh giá (Evaluation) pipeline sử dụng Ragas.
- [ ] Hỗ trợ thêm nhiều định dạng tài liệu hơn (DOCX, PPTX...).
- [ ] Tối ưu hóa tốc độ của pipeline ingestion.

---
