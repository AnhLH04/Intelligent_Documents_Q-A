"""
Q&A Pipeline for query processing and answer generation
Handles query embedding, similarity search, reranking, and LLM response
"""

import time
from typing import List, Dict, Optional, Any
import yaml
import os

try:
    from loguru import logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)

# Import local modules
try:
    from ..core.embedder import TextEmbedder
    from ..core.vector_store import QdrantVectorStore
    from ..utils.litellm_client import LiteLLMClient, CrossEncoderReranker
except ImportError:
    # For standalone execution
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    try:
        from core.embedder import TextEmbedder
        from core.vector_store import QdrantVectorStore
        from utils.litellm_client import LiteLLMClient, CrossEncoderReranker
    except ImportError as e:
        logger.error(f"Could not import required modules: {e}")
        TextEmbedder = None
        QdrantVectorStore = None
        LiteLLMClient = None
        CrossEncoderReranker = None


class QAQueryProcessor:
    """
    Q&A pipeline: Query -> Embedding -> Retrieval -> Reranking -> LLM Generation
    """

    def __init__(
        self,
        embedder: Optional[TextEmbedder] = None,
        vector_store: Optional[QdrantVectorStore] = None,
        llm_client: Optional[LiteLLMClient] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        config_path: str = "config.yaml",
    ):
        """
        Initialize Q&A pipeline

        Args:
            embedder: Text embedder for query encoding
            vector_store: Vector store for similarity search
            llm_client: LLM client for answer generation
            reranker: Cross-encoder reranker for improving results
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.config = self._load_config()

        # Initialize components
        self.embedder = embedder or self._create_embedder()
        self.vector_store = vector_store or self._create_vector_store()
        self.llm_client = llm_client or self._create_llm_client()
        self.reranker = reranker or self._create_reranker()

        # Configuration parameters
        retrieval_config = self.config.get("retrieval", {})
        reranking_config = self.config.get("reranking", {})

        self.top_k = retrieval_config.get("top_k", 20)
        self.score_threshold = retrieval_config.get("score_threshold", 0.5)
        self.top_n_rerank = reranking_config.get("top_n", 5)

        # Statistics
        self.stats = {
            "total_queries": 0,
            "successful_queries": 0,
            "avg_retrieval_time": 0,
            "avg_reranking_time": 0,
            "avg_generation_time": 0,
            "avg_total_time": 0,
        }

        logger.info("Q&A query processor initialized")

    def _load_config(self) -> Dict:
        """Load configuration from file"""
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"Could not load config from {self.config_path}: {e}")
            return {}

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

    def _create_llm_client(self) -> Optional[LiteLLMClient]:
        """Create LLM client from config"""
        if not LiteLLMClient:
            logger.warning("LiteLLMClient not available")
            return None

        try:
            llm_config = self.config.get("llm", {})

            api_keys = {
                "gemini": os.getenv("GEMINI_API_KEY"),
                "openai": os.getenv("OPENAI_API_KEY"),
            }

            return LiteLLMClient(
                default_provider=llm_config.get("default_provider", "gemini"),
                temperature=llm_config.get("temperature", 0.7),
                max_tokens=llm_config.get("max_tokens", 1024),
                api_keys=api_keys,
                local_endpoint=os.getenv("LOCAL_LLM_ENDPOINT"),
                local_model=os.getenv("DEFAULT_LOCAL_MODEL"),
            )
        except Exception as e:
            logger.error(f"Failed to create LLM client: {e}")
            return None

    def _create_reranker(self) -> Optional[CrossEncoderReranker]:
        """Create reranker from config"""
        if not CrossEncoderReranker:
            logger.warning("CrossEncoderReranker not available")
            return None

        try:
            rerank_config = self.config.get("reranking", {})
            return CrossEncoderReranker(
                model_name=rerank_config.get(
                    "model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"
                ),
                device=rerank_config.get("device", "cpu"),
            )
        except Exception as e:
            logger.error(f"Failed to create reranker: {e}")
            return None

    def encode_query(self, query: str) -> Optional[Any]:
        """
        Encode query into embedding vector

        Args:
            query: Query text

        Returns:
            Query embedding or None if failed
        """
        if not self.embedder:
            logger.error("Embedder not available")
            return None

        try:
            return self.embedder.encode_query(query)
        except Exception as e:
            logger.error(f"Failed to encode query: {e}")
            return None

    def retrieve_similar_documents(
        self,
        query_embedding: Any,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Retrieve similar documents from vector store

        Args:
            query_embedding: Query embedding vector
            top_k: Number of documents to retrieve
            score_threshold: Minimum similarity score
            filter_conditions: Optional filter conditions

        Returns:
            List of retrieved documents with metadata
        """
        if not self.vector_store:
            logger.error("Vector store not available")
            return []

        try:
            top_k = top_k or self.top_k
            score_threshold = score_threshold or self.score_threshold

            results = self.vector_store.search(
                query_embedding=query_embedding,
                top_k=top_k,
                score_threshold=score_threshold,
                filter_conditions=filter_conditions,
            )

            return results
        except Exception as e:
            logger.error(f"Failed to retrieve documents: {e}")
            return []

    def rerank_documents(self, query: str, documents: List[Dict]) -> List[Dict]:
        """
        Rerank retrieved documents using cross-encoder

        Args:
            query: Original query text
            documents: Retrieved documents

        Returns:
            Reranked documents
        """
        if not self.reranker or not documents:
            # Return original order if reranker not available
            return documents[: self.top_n_rerank]

        try:
            # Extract text content from documents
            doc_texts = []
            for doc in documents:
                # Try to get content from different possible fields
                content = doc.get("payload", {}).get("content", "")
                if not content:
                    content = doc.get("content", "")
                if not content:
                    content = str(doc.get("payload", {}))
                doc_texts.append(content)

            # Rerank using cross-encoder
            reranked = self.reranker.rerank(query, doc_texts, self.top_n_rerank)

            # Map reranked results back to original documents
            reranked_docs = []
            for rerank_result in reranked:
                original_idx = rerank_result["original_rank"]
                if original_idx < len(documents):
                    doc = documents[original_idx].copy()
                    doc["rerank_score"] = rerank_result["score"]
                    doc["rerank_position"] = rerank_result["rank"]
                    reranked_docs.append(doc)

            return reranked_docs

        except Exception as e:
            logger.error(f"Failed to rerank documents: {e}")
            return documents[: self.top_n_rerank]

    def generate_context_from_documents(self, documents: List[Dict]) -> str:
        """
        Generate context string from retrieved documents

        Args:
            documents: List of documents with content

        Returns:
            Combined context string
        """
        context_parts = []

        for i, doc in enumerate(documents, 1):
            # Extract content
            payload = doc.get("payload", {})
            content = payload.get("content", "")

            # Extract metadata for context
            title = payload.get("title", "")
            source_file = payload.get("source_file", "Unknown source")

            # Format document context
            doc_context = f"[Tài liệu {i}]"
            if title:
                doc_context += f" {title}"
            doc_context += f" (Nguồn: {source_file})\\n"
            doc_context += content

            context_parts.append(doc_context)

        return "\\n\\n".join(context_parts)

    def generate_answer(
        self,
        query: str,
        context: str,
        provider: Optional[str] = None,
        language: str = "vietnamese",
    ) -> Dict[str, Any]:
        """
        Generate answer using LLM

        Args:
            query: Original query
            context: Retrieved and processed context
            provider: LLM provider to use
            language: Response language

        Returns:
            Generated answer with metadata
        """
        if not self.llm_client:
            logger.error("LLM client not available")
            return {
                "answer": "Xin lỗi, tôi không thể trả lời câu hỏi này do lỗi hệ thống.",
                "error": "LLM client not available",
            }

        try:
            response = self.llm_client.answer_question(
                question=query, context=context, provider=provider, language=language
            )

            return {
                "answer": response.get("response", "Không thể tạo câu trả lời."),
                "model": response.get("model", "unknown"),
                "provider": response.get("provider", "unknown"),
                "usage": response.get("usage", {}),
                "error": None,
            }

        except Exception as e:
            logger.error(f"Failed to generate answer: {e}")
            return {
                "answer": "Xin lỗi, đã có lỗi xảy ra khi tạo câu trả lời.",
                "error": str(e),
            }

    def process_query(
        self,
        query: str,
        provider: Optional[str] = None,
        language: str = "vietnamese",
        include_sources: bool = True,
        filter_conditions: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Process complete Q&A query through the entire pipeline

        Args:
            query: User question
            provider: LLM provider to use
            language: Response language
            include_sources: Whether to include source information
            filter_conditions: Optional filter for document retrieval

        Returns:
            Complete response with answer and metadata
        """
        start_time = time.time()

        result = {
            "query": query,
            "answer": "",
            "sources": [],
            "metadata": {
                "retrieval_time": 0,
                "reranking_time": 0,
                "generation_time": 0,
                "total_time": 0,
                "documents_retrieved": 0,
                "documents_reranked": 0,
                "model_used": "unknown",
                "provider_used": "unknown",
            },
            "success": False,
            "error": None,
        }

        try:
            # Step 1: Encode query
            logger.info(f"Processing query: {query[:100]}...")

            query_embedding = self.encode_query(query)
            if query_embedding is None:
                raise ValueError("Failed to encode query")

            # Step 2: Retrieve similar documents
            retrieval_start = time.time()

            retrieved_docs = self.retrieve_similar_documents(
                query_embedding=query_embedding, filter_conditions=filter_conditions
            )

            retrieval_time = time.time() - retrieval_start
            result["metadata"]["retrieval_time"] = retrieval_time
            result["metadata"]["documents_retrieved"] = len(retrieved_docs)

            if not retrieved_docs:
                result["answer"] = (
                    "Tôi không tìm thấy thông tin liên quan trong tài liệu để trả lời câu hỏi này."
                )
                result["success"] = True
                return result

            logger.info(f"Retrieved {len(retrieved_docs)} documents")

            # Step 3: Rerank documents
            reranking_start = time.time()

            reranked_docs = self.rerank_documents(query, retrieved_docs)

            reranking_time = time.time() - reranking_start
            result["metadata"]["reranking_time"] = reranking_time
            result["metadata"]["documents_reranked"] = len(reranked_docs)

            logger.info(f"Reranked to {len(reranked_docs)} documents")

            # Step 4: Generate context
            context = self.generate_context_from_documents(reranked_docs)

            if not context.strip():
                result["answer"] = (
                    "Tôi không thể tạo ngữ cảnh phù hợp từ tài liệu để trả lời câu hỏi này."
                )
                result["success"] = True
                return result

            # Step 5: Generate answer
            generation_start = time.time()

            answer_result = self.generate_answer(
                query=query, context=context, provider=provider, language=language
            )

            generation_time = time.time() - generation_start
            result["metadata"]["generation_time"] = generation_time

            # Update result
            result["answer"] = answer_result["answer"]
            result["metadata"]["model_used"] = answer_result.get("model", "unknown")
            result["metadata"]["provider_used"] = answer_result.get(
                "provider", "unknown"
            )

            if answer_result.get("usage"):
                result["metadata"]["token_usage"] = answer_result["usage"]

            if answer_result.get("error"):
                result["error"] = answer_result["error"]

            # Include sources if requested
            if include_sources:
                sources = []
                for doc in reranked_docs:
                    payload = doc.get("payload", {})
                    source_info = {
                        "source_file": payload.get("source_file", "Unknown"),
                        "title": payload.get("title", ""),
                        "similarity_score": doc.get("score", 0),
                        "rerank_score": doc.get("rerank_score", 0),
                        "chunk_id": payload.get("chunk_id", 0),
                    }
                    sources.append(source_info)

                result["sources"] = sources

            result["success"] = True
            logger.info("Query processed successfully")

        except Exception as e:
            error_msg = str(e)
            logger.error(f"Error processing query: {error_msg}")
            result["error"] = error_msg
            result["answer"] = "Xin lỗi, đã có lỗi xảy ra khi xử lý câu hỏi của bạn."

        finally:
            # Update timing
            total_time = time.time() - start_time
            result["metadata"]["total_time"] = total_time

            # Update statistics
            self.stats["total_queries"] += 1
            if result["success"]:
                self.stats["successful_queries"] += 1

            self._update_avg_stats(
                retrieval_time=result["metadata"]["retrieval_time"],
                reranking_time=result["metadata"]["reranking_time"],
                generation_time=result["metadata"]["generation_time"],
                total_time=total_time,
            )

        return result

    def _update_avg_stats(
        self,
        retrieval_time: float,
        reranking_time: float,
        generation_time: float,
        total_time: float,
    ):
        """Update average timing statistics"""
        n = self.stats["total_queries"]

        self.stats["avg_retrieval_time"] = (
            self.stats["avg_retrieval_time"] * (n - 1) + retrieval_time
        ) / n
        self.stats["avg_reranking_time"] = (
            self.stats["avg_reranking_time"] * (n - 1) + reranking_time
        ) / n
        self.stats["avg_generation_time"] = (
            self.stats["avg_generation_time"] * (n - 1) + generation_time
        ) / n
        self.stats["avg_total_time"] = (
            self.stats["avg_total_time"] * (n - 1) + total_time
        ) / n

    def get_stats(self) -> Dict:
        """Get pipeline statistics"""
        return self.stats.copy()

    def reset_stats(self):
        """Reset pipeline statistics"""
        self.stats = {
            "total_queries": 0,
            "successful_queries": 0,
            "avg_retrieval_time": 0,
            "avg_reranking_time": 0,
            "avg_generation_time": 0,
            "avg_total_time": 0,
        }

    def validate_pipeline(self) -> Dict:
        """
        Validate that all pipeline components are working

        Returns:
            Validation results
        """
        results = {
            "embedder": False,
            "vector_store": False,
            "llm_client": False,
            "reranker": False,
            "overall": False,
        }

        # Test embedder
        if self.embedder:
            try:
                test_embedding = self.embedder.encode_query("test query")
                results["embedder"] = test_embedding is not None
            except Exception as e:
                logger.warning(f"Embedder validation failed: {e}")

        # Test vector store
        if self.vector_store:
            try:
                info = self.vector_store.get_collection_info()
                results["vector_store"] = "name" in info
            except Exception as e:
                logger.warning(f"Vector store validation failed: {e}")

        # Test LLM client
        if self.llm_client:
            try:
                test_result = self.llm_client.test_connection()
                results["llm_client"] = test_result.get("status") == "success"
            except Exception as e:
                logger.warning(f"LLM client validation failed: {e}")

        # Test reranker
        if self.reranker:
            try:
                test_docs = ["Document 1", "Document 2"]
                reranked = self.reranker.rerank("test query", test_docs, 2)
                results["reranker"] = len(reranked) > 0
            except Exception as e:
                logger.warning(f"Reranker validation failed: {e}")

        # Overall validation (at least embedder, vector_store, and llm_client should work)
        results["overall"] = all(
            [results["embedder"], results["vector_store"], results["llm_client"]]
        )

        return results


def create_qa_processor(config_path: str = "config.yaml") -> QAQueryProcessor:
    """
    Create a complete Q&A processor from configuration

    Args:
        config_path: Path to configuration file

    Returns:
        Configured QAQueryProcessor instance
    """
    return QAQueryProcessor(config_path=config_path)


def run_qa_cli():
    """
    Command line interface for Q&A processing
    """
    import argparse

    parser = argparse.ArgumentParser(description="Q&A Query Processor")
    parser.add_argument("query", help="Query to process")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--provider", help="LLM provider to use")
    parser.add_argument("--language", default="vietnamese", help="Response language")
    parser.add_argument(
        "--validate", action="store_true", help="Validate pipeline before processing"
    )

    args = parser.parse_args()

    try:
        # Create processor
        processor = create_qa_processor(args.config)

        # Validate if requested
        if args.validate:
            validation_results = processor.validate_pipeline()
            logger.info(f"Pipeline validation: {validation_results}")

            if not validation_results["overall"]:
                logger.error("Pipeline validation failed, exiting")
                return

        # Process query
        logger.info(f"Processing query: {args.query}")
        result = processor.process_query(
            query=args.query, provider=args.provider, language=args.language
        )

        if result["success"]:
            print(f"\\nCâu trả lời: {result['answer']}")

            if result["sources"]:
                print("\\nNguồn tài liệu:")
                for i, source in enumerate(result["sources"], 1):
                    print(f"  {i}. {source['source_file']}")
                    if source["title"]:
                        print(f"     Tiêu đề: {source['title']}")
                    print(f"     Điểm tương đồng: {source['similarity_score']:.3f}")

            print(f"\\nThời gian xử lý: {result['metadata']['total_time']:.2f}s")
            print(f"Model sử dụng: {result['metadata']['model_used']}")
        else:
            print(f"\\nLỗi: {result['error']}")

    except Exception as e:
        logger.error(f"Q&A processing failed: {e}")
        raise


if __name__ == "__main__":
    run_qa_cli()
