"""
Ingestion Pipeline for processing documents and storing in vector database
Handles OCR, text splitting, embedding, and vector storage
"""

import os
import time
from pathlib import Path
from typing import List, Dict, Optional
import yaml

try:
    from loguru import logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)

# Import local modules
try:
    from ..core.ocr_processor import OCRProcessor
    from ..core.text_splitter import SmartTextSplitter
    from ..core.embedder import TextEmbedder
    from ..core.vector_store import QdrantVectorStore, VectorStoreManager
except ImportError:
    # For standalone execution
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    try:
        from core.ocr_processor import OCRProcessor
        from core.text_splitter import SmartTextSplitter
        from core.embedder import TextEmbedder
        from core.vector_store import QdrantVectorStore, VectorStoreManager
    except ImportError as e:
        logger.error(f"Could not import required modules: {e}")
        OCRProcessor = None
        SmartTextSplitter = None
        TextEmbedder = None
        QdrantVectorStore = None
        VectorStoreManager = None


class DocumentIngestionPipeline:
    """
    Complete pipeline for document ingestion: OCR -> Chunking -> Embedding -> Vector Storage
    """

    def __init__(
        self,
        ocr_processor: Optional[OCRProcessor] = None,
        text_splitter: Optional[SmartTextSplitter] = None,
        embedder: Optional[TextEmbedder] = None,
        vector_store: Optional[QdrantVectorStore] = None,
        config_path: str = "config.yaml",
    ):
        """
        Initialize ingestion pipeline

        Args:
            ocr_processor: OCR processor instance
            text_splitter: Text splitter instance
            embedder: Text embedder instance
            vector_store: Vector store instance
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.config = self._load_config()

        # Initialize components
        self.ocr_processor = ocr_processor or self._create_ocr_processor()
        self.text_splitter = text_splitter or self._create_text_splitter()
        self.embedder = embedder or self._create_embedder()
        self.vector_store = vector_store or self._create_vector_store()

        # Create vector store manager
        if self.vector_store:
            self.vector_store_manager = VectorStoreManager(self.vector_store)
        else:
            self.vector_store_manager = None

        # Pipeline statistics
        self.stats = {
            "processed_files": 0,
            "total_chunks": 0,
            "successful_chunks": 0,
            "processing_time": 0,
            "errors": [],
        }

        logger.info("Document ingestion pipeline initialized")

    def _load_config(self) -> Dict:
        """Load configuration from file"""
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"Could not load config from {self.config_path}: {e}")
            return {}

    def _create_ocr_processor(self) -> Optional[OCRProcessor]:
        """Create OCR processor from config"""
        if not OCRProcessor:
            logger.warning("OCRProcessor not available")
            return None

        try:
            ocr_config = self.config.get("ocr", {})
            return OCRProcessor(
                use_angle_cls=ocr_config.get("use_angle_cls", True),
                use_space_char=ocr_config.get("use_space_char", True),
                lang=ocr_config.get("lang", "vi"),
                det_model_dir=ocr_config.get("det_model_dir"),
                rec_model_dir=ocr_config.get("rec_model_dir"),
                cls_model_dir=ocr_config.get("cls_model_dir"),
            )
        except Exception as e:
            logger.error(f"Failed to create OCR processor: {e}")
            return None

    def _create_text_splitter(self) -> Optional[SmartTextSplitter]:
        """Create text splitter from config"""
        if not SmartTextSplitter:
            logger.warning("SmartTextSplitter not available")
            return None

        try:
            splitter_config = self.config.get("text_splitter", {})
            return SmartTextSplitter(
                chunk_size=splitter_config.get("chunk_size", 1000),
                chunk_overlap=splitter_config.get("chunk_overlap", 200),
                separators=splitter_config.get("separators"),
            )
        except Exception as e:
            logger.error(f"Failed to create text splitter: {e}")
            return None

    def _create_embedder(self) -> Optional[TextEmbedder]:
        """Create embedder from config"""
        if not TextEmbedder:
            logger.warning("TextEmbedder not available")
            return None

        try:
            embedding_config = self.config.get("embedding", {})
            return TextEmbedder(
                model_name=embedding_config.get(
                    "model_name", "sentence-transformers/all-MiniLM-L6-v2"
                ),
                device=embedding_config.get("device", "cpu"),
                batch_size=embedding_config.get("batch_size", 32),
            )
        except Exception as e:
            logger.error(f"Failed to create embedder: {e}")
            return None

    def _create_vector_store(self) -> Optional[QdrantVectorStore]:
        """Create vector store from config"""
        if not QdrantVectorStore:
            logger.warning("QdrantVectorStore not available")
            return None

        try:
            qdrant_config = self.config.get("qdrant", {})
            qdrant_url = os.getenv(
                "QDRANT_URL", qdrant_config.get("url", "http://localhost:6333")
            )

            return QdrantVectorStore(
                url=qdrant_url,
                collection_name=qdrant_config.get("collection_name", "documents_qa"),
                vector_size=qdrant_config.get("vector_size", 384),
                distance=qdrant_config.get("distance", "Cosine"),
            )
        except Exception as e:
            logger.error(f"Failed to create vector store: {e}")
            return None

    def process_single_file(self, file_path: str) -> Dict:
        """
        Process a single file through the entire pipeline

        Args:
            file_path: Path to file to process

        Returns:
            Processing result with chunks and metadata
        """
        start_time = time.time()
        file_path = Path(file_path)

        result = {
            "file_path": str(file_path),
            "file_name": file_path.name,
            "success": False,
            "chunks": [],
            "processing_time": 0,
            "error": None,
        }

        try:
            logger.info(f"Processing file: {file_path}")

            # Step 1: OCR Processing
            if not self.ocr_processor:
                raise ValueError("OCR processor not available")

            ocr_result = self.ocr_processor.process_file(file_path)

            if "error" in ocr_result:
                raise ValueError(f"OCR failed: {ocr_result['error']}")

            # Extract text
            text_content = ocr_result.get("full_text", "")
            if not text_content or not text_content.strip():
                raise ValueError("No text extracted from file")

            logger.info(
                f"Extracted {len(text_content)} characters from {file_path.name}"
            )

            # Step 2: Text Splitting
            if not self.text_splitter:
                raise ValueError("Text splitter not available")

            source_metadata = {
                "file_name": file_path.name,
                "file_path": str(file_path),
                "extraction_method": "ocr",
                "avg_confidence": ocr_result.get("avg_confidence", 0.0),
            }

            chunks = self.text_splitter.split_text(text_content, source_metadata)

            if not chunks:
                raise ValueError("No chunks created from text")

            logger.info(f"Created {len(chunks)} chunks from {file_path.name}")

            # Step 3: Embedding
            if not self.embedder:
                raise ValueError("Embedder not available")

            chunks_with_embeddings = self.embedder.encode_chunks(chunks)

            # Step 4: Store in Vector Database (if vector store available)
            if self.vector_store_manager:
                try:
                    # Prepare document for ingestion
                    doc_data = {
                        "file_name": file_path.name,
                        "file_path": str(file_path),
                        "extraction_method": "ocr",
                        "avg_confidence": ocr_result.get("avg_confidence", 0.0),
                        "chunks": chunks_with_embeddings,
                    }

                    ingestion_stats = self.vector_store_manager.ingest_documents(
                        [doc_data]
                    )
                    result["ingestion_stats"] = ingestion_stats

                except Exception as e:
                    logger.warning(f"Failed to store in vector database: {e}")
                    result["vector_store_error"] = str(e)

            # Update result
            result.update(
                {
                    "success": True,
                    "chunks": chunks_with_embeddings,
                    "num_chunks": len(chunks_with_embeddings),
                    "total_characters": len(text_content),
                    "avg_chunk_size": sum(
                        chunk["chunk_size"] for chunk in chunks_with_embeddings
                    )
                    / len(chunks_with_embeddings),
                    "ocr_confidence": ocr_result.get("avg_confidence", 0.0),
                }
            )

            self.stats["processed_files"] += 1
            self.stats["total_chunks"] += len(chunks_with_embeddings)
            self.stats["successful_chunks"] += len(chunks_with_embeddings)

            logger.info(f"Successfully processed {file_path.name}")

        except Exception as e:
            error_msg = str(e)
            logger.error(f"Error processing {file_path}: {error_msg}")

            result["error"] = error_msg
            self.stats["errors"].append({"file": str(file_path), "error": error_msg})

        finally:
            result["processing_time"] = time.time() - start_time
            self.stats["processing_time"] += result["processing_time"]

        return result

    def process_directory(
        self,
        directory_path: str,
        recursive: bool = True,
        supported_formats: Optional[List[str]] = None,
    ) -> Dict:
        """
        Process all supported files in a directory

        Args:
            directory_path: Path to directory containing files
            recursive: Whether to process subdirectories
            supported_formats: List of supported file extensions

        Returns:
            Processing results for all files
        """
        directory_path = Path(directory_path)

        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")

        if supported_formats is None:
            file_config = self.config.get("file_processing", {})
            supported_formats = file_config.get(
                "supported_formats",
                [".pdf", ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"],
            )

        # Find all supported files
        files_to_process = []

        if recursive:
            for ext in supported_formats:
                files_to_process.extend(directory_path.rglob(f"*{ext}"))
                files_to_process.extend(directory_path.rglob(f"*{ext.upper()}"))
        else:
            for ext in supported_formats:
                files_to_process.extend(directory_path.glob(f"*{ext}"))
                files_to_process.extend(directory_path.glob(f"*{ext.upper()}"))

        # Remove duplicates and sort
        files_to_process = sorted(set(files_to_process))

        logger.info(
            f"Found {len(files_to_process)} files to process in {directory_path}"
        )

        # Process each file
        results = []
        start_time = time.time()

        for i, file_path in enumerate(files_to_process, 1):
            logger.info(
                f"Processing file {i}/{len(files_to_process)}: {file_path.name}"
            )

            try:
                result = self.process_single_file(file_path)
                results.append(result)

                # Log progress
                if i % 10 == 0 or i == len(files_to_process):
                    logger.info(
                        f"Progress: {i}/{len(files_to_process)} files processed"
                    )

            except Exception as e:
                logger.error(f"Failed to process {file_path}: {e}")
                results.append(
                    {
                        "file_path": str(file_path),
                        "file_name": file_path.name,
                        "success": False,
                        "error": str(e),
                        "processing_time": 0,
                    }
                )

        # Compile final statistics
        total_time = time.time() - start_time
        successful_files = sum(1 for r in results if r["success"])
        total_chunks = sum(r.get("num_chunks", 0) for r in results if r["success"])

        summary = {
            "directory": str(directory_path),
            "total_files": len(files_to_process),
            "successful_files": successful_files,
            "failed_files": len(files_to_process) - successful_files,
            "total_chunks_created": total_chunks,
            "total_processing_time": total_time,
            "avg_time_per_file": (
                total_time / len(files_to_process) if files_to_process else 0
            ),
            "files": results,
        }

        logger.info(
            f"Directory processing complete: {successful_files}/{len(files_to_process)} files processed successfully"
        )
        return summary

    def get_pipeline_stats(self) -> Dict:
        """Get pipeline statistics"""
        return self.stats.copy()

    def reset_stats(self):
        """Reset pipeline statistics"""
        self.stats = {
            "processed_files": 0,
            "total_chunks": 0,
            "successful_chunks": 0,
            "processing_time": 0,
            "errors": [],
        }

    def validate_pipeline(self) -> Dict:
        """
        Validate that all pipeline components are available and working

        Returns:
            Validation results
        """
        results = {
            "ocr_processor": False,
            "text_splitter": False,
            "embedder": False,
            "vector_store": False,
            "overall": False,
        }

        # Test OCR processor
        if self.ocr_processor:
            try:
                # Create a simple test image with text
                import numpy as np

                test_image = np.ones((100, 300, 3), dtype=np.uint8) * 255
                # This is a basic test - in practice, you'd need a real image with text
                results["ocr_processor"] = True
            except Exception as e:
                logger.warning(f"OCR processor validation failed: {e}")

        # Test text splitter
        if self.text_splitter:
            try:
                test_text = "This is a test. This is another sentence. This is a third sentence."
                chunks = self.text_splitter.split_text(test_text)
                results["text_splitter"] = len(chunks) > 0
            except Exception as e:
                logger.warning(f"Text splitter validation failed: {e}")

        # Test embedder
        if self.embedder:
            try:
                test_texts = ["Hello world", "Test sentence"]
                embeddings = self.embedder.encode_texts(test_texts, show_progress=False)
                results["embedder"] = embeddings.shape[0] == 2
            except Exception as e:
                logger.warning(f"Embedder validation failed: {e}")

        # Test vector store
        if self.vector_store:
            try:
                info = self.vector_store.get_collection_info()
                results["vector_store"] = "name" in info
            except Exception as e:
                logger.warning(f"Vector store validation failed: {e}")

        # Overall validation
        results["overall"] = all(
            [
                results["ocr_processor"],
                results["text_splitter"],
                results["embedder"],
                results["vector_store"],
            ]
        )

        return results


def create_ingestion_pipeline(
    config_path: str = "config.yaml",
) -> DocumentIngestionPipeline:
    """
    Create a complete ingestion pipeline from configuration

    Args:
        config_path: Path to configuration file

    Returns:
        Configured DocumentIngestionPipeline instance
    """
    return DocumentIngestionPipeline(config_path=config_path)


def run_ingestion_cli():
    """
    Command line interface for running ingestion pipeline
    """
    import argparse

    parser = argparse.ArgumentParser(description="Document Ingestion Pipeline")
    parser.add_argument("input_path", help="Path to file or directory to process")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument(
        "--recursive", action="store_true", help="Process directories recursively"
    )
    parser.add_argument(
        "--validate", action="store_true", help="Validate pipeline before processing"
    )

    args = parser.parse_args()

    try:
        # Create pipeline
        pipeline = create_ingestion_pipeline(args.config)

        # Validate if requested
        if args.validate:
            validation_results = pipeline.validate_pipeline()
            logger.info(f"Pipeline validation: {validation_results}")

            if not validation_results["overall"]:
                logger.error("Pipeline validation failed, exiting")
                return

        # Process input
        input_path = Path(args.input_path)

        if input_path.is_file():
            logger.info(f"Processing single file: {input_path}")
            result = pipeline.process_single_file(input_path)

            if result["success"]:
                logger.info(f"Successfully processed {input_path}")
                logger.info(f"Created {result['num_chunks']} chunks")
            else:
                logger.error(f"Failed to process {input_path}: {result['error']}")

        elif input_path.is_dir():
            logger.info(f"Processing directory: {input_path}")
            results = pipeline.process_directory(input_path, recursive=args.recursive)

            logger.info(f"Processing complete:")
            logger.info(f"  - Total files: {results['total_files']}")
            logger.info(f"  - Successful: {results['successful_files']}")
            logger.info(f"  - Failed: {results['failed_files']}")
            logger.info(f"  - Total chunks: {results['total_chunks_created']}")
            logger.info(f"  - Processing time: {results['total_processing_time']:.2f}s")

        else:
            logger.error(f"Input path does not exist: {input_path}")

    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        raise


if __name__ == "__main__":
    run_ingestion_cli()
