#!/usr/bin/env python3
"""
Demo client for testing the Intelligent Documents Q&A API
This script demonstrates how to interact with the API endpoints
"""

import requests
import json
import time
from typing import Dict, Any, Optional
import argparse


class QAAPIClient:
    """Client for interacting with the Q&A API"""

    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize API client

        Args:
            base_url: Base URL of the API server
        """
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

    def health_check(self) -> Dict[str, Any]:
        """Check API health status"""
        try:
            response = self.session.get(f"{self.base_url}/health")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}

    def query(
        self,
        question: str,
        provider: Optional[str] = None,
        language: str = "vietnamese",
        include_sources: bool = True,
    ) -> Dict[str, Any]:
        """
        Send a query to the Q&A system

        Args:
            question: Question to ask
            provider: LLM provider to use (optional)
            language: Response language
            include_sources: Whether to include source information

        Returns:
            API response
        """
        payload = {
            "query": question,
            "language": language,
            "include_sources": include_sources,
        }

        if provider:
            payload["provider"] = provider

        try:
            response = self.session.post(
                f"{self.base_url}/query",
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}

    def upload_file(self, file_path: str) -> Dict[str, Any]:
        """
        Upload a file for processing

        Args:
            file_path: Path to file to upload

        Returns:
            Upload response
        """
        try:
            with open(file_path, "rb") as f:
                files = {"file": (file_path, f)}
                response = self.session.post(f"{self.base_url}/upload", files=files)
                response.raise_for_status()
                return response.json()
        except (requests.exceptions.RequestException, IOError) as e:
            return {"error": str(e)}

    def ingest_directory(
        self, directory_path: str, recursive: bool = True
    ) -> Dict[str, Any]:
        """
        Ingest documents from a directory

        Args:
            directory_path: Path to directory containing documents
            recursive: Whether to process subdirectories

        Returns:
            Ingestion response
        """
        payload = {"directory_path": directory_path, "recursive": recursive}

        try:
            response = self.session.post(
                f"{self.base_url}/ingest",
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}

    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        try:
            response = self.session.get(f"{self.base_url}/stats")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}

    def get_providers(self) -> Dict[str, Any]:
        """Get available LLM providers"""
        try:
            response = self.session.get(f"{self.base_url}/providers")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}


def print_response(response: Dict[str, Any], title: str = "Response"):
    """Pretty print API response"""
    print(f"\\n{'='*50}")
    print(f"{title}")
    print("=" * 50)
    print(json.dumps(response, indent=2, ensure_ascii=False))


def interactive_mode(client: QAAPIClient):
    """Interactive Q&A mode"""
    print("\\n🤖 Chế độ Hỏi-Đáp Tương Tác")
    print("Nhập 'exit' để thoát, 'help' để xem trợ giúp\\n")

    while True:
        try:
            question = input("❓ Câu hỏi của bạn: ").strip()

            if not question:
                continue

            if question.lower() in ["exit", "quit", "thoát"]:
                print("Tạm biệt! 👋")
                break

            if question.lower() == "help":
                print(
                    """
Các lệnh có sẵn:
- Nhập câu hỏi để hỏi hệ thống
- 'stats' - Xem thống kê hệ thống
- 'health' - Kiểm tra tình trạng hệ thống
- 'providers' - Xem các nhà cung cấp LLM
- 'exit' - Thoát chương trình
                """
                )
                continue

            if question.lower() == "stats":
                response = client.get_stats()
                print_response(response, "Thống kê hệ thống")
                continue

            if question.lower() == "health":
                response = client.health_check()
                print_response(response, "Tình trạng hệ thống")
                continue

            if question.lower() == "providers":
                response = client.get_providers()
                print_response(response, "Nhà cung cấp LLM")
                continue

            print("\\n🔍 Đang xử lý câu hỏi...")
            start_time = time.time()

            response = client.query(question)

            processing_time = time.time() - start_time

            if "error" in response:
                print(f"❌ Lỗi: {response['error']}")
            else:
                print(f"\\n✅ Câu trả lời ({processing_time:.2f}s):")
                print("-" * 50)
                print(response.get("answer", "Không có câu trả lời"))

                if response.get("sources"):
                    print("\\n📚 Nguồn tài liệu:")
                    for i, source in enumerate(response["sources"], 1):
                        print(f"  {i}. {source['source_file']}")
                        if source.get("title"):
                            print(f"     Tiêu đề: {source['title']}")
                        print(f"     Điểm tương đồng: {source['similarity_score']:.3f}")

                metadata = response.get("metadata", {})
                print(f"\\n📊 Thông tin xử lý:")
                print(f"  - Thời gian tổng: {metadata.get('total_time', 0):.2f}s")
                print(
                    f"  - Tài liệu tìm thấy: {metadata.get('documents_retrieved', 0)}"
                )
                print(f"  - Model sử dụng: {metadata.get('model_used', 'unknown')}")

        except KeyboardInterrupt:
            print("\\n\\nTạm biệt! 👋")
            break
        except Exception as e:
            print(f"❌ Lỗi không mong muốn: {e}")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Demo client for Intelligent Documents Q&A API"
    )
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--query", help="Single query to process")
    parser.add_argument("--provider", help="LLM provider to use")
    parser.add_argument("--upload", help="Upload a file for processing")
    parser.add_argument("--ingest", help="Ingest documents from directory")
    parser.add_argument("--stats", action="store_true", help="Show system statistics")
    parser.add_argument("--health", action="store_true", help="Check system health")
    parser.add_argument(
        "--interactive", action="store_true", help="Start interactive mode"
    )

    args = parser.parse_args()

    # Create client
    client = QAAPIClient(args.url)

    # Check if API is running
    print(f"🔗 Kết nối tới API: {args.url}")
    health = client.health_check()

    if "error" in health:
        print(f"❌ Không thể kết nối tới API: {health['error']}")
        print("Vui lòng đảm bảo API server đang chạy:")
        print("  python -m manager.api.main")
        return

    print("✅ Kết nối API thành công!")

    # Process arguments
    if args.health:
        print_response(health, "Tình trạng hệ thống")
        return

    if args.stats:
        response = client.get_stats()
        print_response(response, "Thống kê hệ thống")
        return

    if args.upload:
        print(f"📤 Đang tải lên file: {args.upload}")
        response = client.upload_file(args.upload)
        print_response(response, "Kết quả tải lên")
        return

    if args.ingest:
        print(f"📥 Đang xử lý thư mục: {args.ingest}")
        response = client.ingest_directory(args.ingest)
        print_response(response, "Kết quả xử lý")
        return

    if args.query:
        print(f"❓ Đang xử lý câu hỏi: {args.query}")
        response = client.query(args.query, provider=args.provider)

        if "error" in response:
            print(f"❌ Lỗi: {response['error']}")
        else:
            print(f"\\n✅ Câu trả lời:")
            print("-" * 50)
            print(response.get("answer", "Không có câu trả lời"))

            if response.get("sources"):
                print("\\n📚 Nguồn tài liệu:")
                for i, source in enumerate(response["sources"], 1):
                    print(f"  {i}. {source['source_file']}")
        return

    if args.interactive:
        interactive_mode(client)
        return

    # Default: show help and enter interactive mode
    print("\\nKhông có tham số nào được cung cấp. Bắt đầu chế độ tương tác...")
    interactive_mode(client)


if __name__ == "__main__":
    main()
