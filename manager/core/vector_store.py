"""
Vector Store module for Qdrant integration
Handles document storage, retrieval, and similarity search
"""

import uuid
from typing import List, Dict, Optional
import numpy as np
import yaml

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models
    from qdrant_client.http.models import Distance, VectorParams, PointStruct
except ImportError:
    QdrantClient = None
    models = None
    Distance = None
    VectorParams = None
    PointStruct = None

try:
    from loguru import logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)


class QdrantVectorStore:
    """
    Vector store implementation using Qdrant for document similarity search
    """

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "documents_qa",
        vector_size: int = 384,
        distance: str = "Cosine",
        api_key: Optional[str] = None,
    ):
        """
        Initialize Qdrant vector store

        Args:
            url: Qdrant server URL
            collection_name: Name of the collection to use
            vector_size: Dimension of vectors (must match embedding model)
            distance: Distance metric ("Cosine", "Euclidean", "Dot")
            api_key: Optional API key for Qdrant cloud
        """
        if QdrantClient is None:
            raise ImportError("qdrant-client is required but not installed")

        self.url = url
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.distance = self._get_distance_metric(distance)

        try:
            # Initialize Qdrant client
            if api_key:
                self.client = QdrantClient(url=url, api_key=api_key)
            else:
                self.client = QdrantClient(url=url)

            logger.info(f"Connected to Qdrant at {url}")

            # Check if collection exists, create if not
            self._ensure_collection_exists()

        except Exception as e:
            logger.error(f"Failed to initialize Qdrant client: {e}")
            raise

    def _get_distance_metric(self, distance: str):
        """Convert distance string to Qdrant Distance enum"""
        distance_map = {
            "Cosine": Distance.COSINE,
            "Euclidean": Distance.EUCLID,
            "Dot": Distance.DOT,
        }
        return distance_map.get(distance, Distance.COSINE)

    def _ensure_collection_exists(self):
        """Create collection if it doesn't exist"""
        try:
            # Check if collection exists
            collections = self.client.get_collections().collections
            collection_names = [col.name for col in collections]

            if self.collection_name not in collection_names:
                logger.info(f"Creating collection: {self.collection_name}")

                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size, distance=self.distance
                    ),
                )
                logger.info(f"Collection {self.collection_name} created successfully")
            else:
                logger.info(f"Collection {self.collection_name} already exists")

        except Exception as e:
            logger.error(f"Error ensuring collection exists: {e}")
            raise

    def add_documents(self, chunks: List[Dict]) -> List[str]:
        """
        Add document chunks to the vector store

        Args:
            chunks: List of document chunks with embeddings

        Returns:
            List of point IDs that were added
        """
        if not chunks:
            return []

        points = []
        point_ids = []

        for chunk in chunks:
            if "embedding" not in chunk:
                logger.warning(
                    f"Chunk {chunk.get('chunk_id', 'unknown')} has no embedding, skipping"
                )
                continue

            # Generate unique ID for this chunk
            point_id = str(uuid.uuid4())
            point_ids.append(point_id)

            # Prepare metadata (exclude embedding from payload)
            payload = {k: v for k, v in chunk.items() if k != "embedding"}

            # Convert numpy array to list if needed
            embedding = chunk["embedding"]
            if isinstance(embedding, np.ndarray):
                embedding = embedding.tolist()

            point = PointStruct(id=point_id, vector=embedding, payload=payload)
            points.append(point)

        try:
            # Upload points in batches
            batch_size = 100
            for i in range(0, len(points), batch_size):
                batch = points[i : i + batch_size]
                self.client.upsert(collection_name=self.collection_name, points=batch)

            logger.info(
                f"Added {len(points)} documents to collection {self.collection_name}"
            )
            return point_ids

        except Exception as e:
            logger.error(f"Error adding documents to vector store: {e}")
            raise

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Search for similar documents

        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to return
            score_threshold: Minimum similarity score threshold
            filter_conditions: Optional filter conditions for search

        Returns:
            List of search results with scores and metadata
        """
        try:
            # Convert numpy array to list if needed
            if isinstance(query_embedding, np.ndarray):
                query_vector = query_embedding.tolist()
            else:
                query_vector = query_embedding

            # Prepare filter
            query_filter = None
            if filter_conditions:
                query_filter = models.Filter(**filter_conditions)

            # Perform search
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
                query_filter=query_filter,
                score_threshold=score_threshold,
            )

            # Process results
            results = []
            for result in search_result:
                result_dict = {
                    "id": result.id,
                    "score": result.score,
                    "payload": result.payload,
                }
                results.append(result_dict)

            logger.info(f"Found {len(results)} similar documents")
            return results

        except Exception as e:
            logger.error(f"Error searching vector store: {e}")
            raise

    def get_collection_info(self) -> Dict:
        """
        Get information about the collection

        Returns:
            Collection information dictionary
        """
        try:
            collection_info = self.client.get_collection(self.collection_name)

            return {
                "name": self.collection_name,
                "vectors_count": collection_info.vectors_count,
                "indexed_vectors_count": collection_info.indexed_vectors_count,
                "points_count": collection_info.points_count,
                "status": collection_info.status,
                "optimizer_status": collection_info.optimizer_status,
                "config": {
                    "vector_size": self.vector_size,
                    "distance": str(self.distance),
                },
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {}

    def delete_documents(self, point_ids: List[str]) -> bool:
        """
        Delete documents by their IDs

        Args:
            point_ids: List of point IDs to delete

        Returns:
            True if deletion was successful
        """
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(points=point_ids),
            )
            logger.info(f"Deleted {len(point_ids)} documents from collection")
            return True
        except Exception as e:
            logger.error(f"Error deleting documents: {e}")
            return False

    def clear_collection(self) -> bool:
        """
        Clear all documents from the collection

        Returns:
            True if clearing was successful
        """
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=models.Filter()),
            )
            logger.info(f"Cleared all documents from collection {self.collection_name}")
            return True
        except Exception as e:
            logger.error(f"Error clearing collection: {e}")
            return False

    def recreate_collection(self) -> bool:
        """
        Delete and recreate the collection

        Returns:
            True if recreation was successful
        """
        try:
            # Delete existing collection
            self.client.delete_collection(self.collection_name)
            logger.info(f"Deleted collection {self.collection_name}")

            # Recreate collection
            self._ensure_collection_exists()
            logger.info(f"Recreated collection {self.collection_name}")
            return True
        except Exception as e:
            logger.error(f"Error recreating collection: {e}")
            return False

    def get_document_by_id(self, point_id: str) -> Optional[Dict]:
        """
        Retrieve a document by its ID

        Args:
            point_id: Point ID to retrieve

        Returns:
            Document data or None if not found
        """
        try:
            result = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[point_id],
                with_vectors=True,
                with_payload=True,
            )

            if result:
                point = result[0]
                return {
                    "id": point.id,
                    "vector": point.vector,
                    "payload": point.payload,
                }
            return None
        except Exception as e:
            logger.error(f"Error retrieving document {point_id}: {e}")
            return None

    def update_document(self, point_id: str, new_payload: Dict) -> bool:
        """
        Update document metadata

        Args:
            point_id: Point ID to update
            new_payload: New payload data

        Returns:
            True if update was successful
        """
        try:
            self.client.set_payload(
                collection_name=self.collection_name,
                payload=new_payload,
                points=[point_id],
            )
            logger.info(f"Updated document {point_id}")
            return True
        except Exception as e:
            logger.error(f"Error updating document {point_id}: {e}")
            return False


class VectorStoreManager:
    """
    High-level manager for vector store operations
    """

    def __init__(self, vector_store: QdrantVectorStore):
        """
        Initialize vector store manager

        Args:
            vector_store: QdrantVectorStore instance
        """
        self.vector_store = vector_store

    def ingest_documents(self, processed_documents: List[Dict]) -> Dict:
        """
        Ingest processed documents with embeddings into vector store

        Args:
            processed_documents: List of processed document data

        Returns:
            Ingestion statistics
        """
        total_chunks = 0
        successful_chunks = 0
        failed_documents = []

        for doc_data in processed_documents:
            if "chunks" not in doc_data or not doc_data["chunks"]:
                failed_documents.append(doc_data.get("file_name", "unknown"))
                continue

            try:
                chunks = doc_data["chunks"]
                total_chunks += len(chunks)

                # Add source metadata to each chunk
                for chunk in chunks:
                    chunk["source_file"] = doc_data.get("file_name", "")
                    chunk["source_path"] = doc_data.get("file_path", "")
                    chunk["extraction_method"] = doc_data.get(
                        "extraction_method", "unknown"
                    )
                    chunk["avg_confidence"] = doc_data.get("avg_confidence", 0.0)

                # Add to vector store
                point_ids = self.vector_store.add_documents(chunks)
                successful_chunks += len(point_ids)

            except Exception as e:
                logger.error(
                    f"Failed to ingest document {doc_data.get('file_name', 'unknown')}: {e}"
                )
                failed_documents.append(doc_data.get("file_name", "unknown"))

        stats = {
            "total_documents": len(processed_documents),
            "successful_documents": len(processed_documents) - len(failed_documents),
            "failed_documents": len(failed_documents),
            "failed_document_names": failed_documents,
            "total_chunks": total_chunks,
            "successful_chunks": successful_chunks,
            "collection_info": self.vector_store.get_collection_info(),
        }

        logger.info(f"Ingestion complete: {stats}")
        return stats


def load_config_and_create_vector_store(
    config_path: str = "config.yaml",
) -> QdrantVectorStore:
    """
    Load configuration and create vector store instance

    Args:
        config_path: Path to configuration file

    Returns:
        Configured QdrantVectorStore instance
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        qdrant_config = config.get("qdrant", {})

        return QdrantVectorStore(
            collection_name=qdrant_config.get("collection_name", "documents_qa"),
            vector_size=qdrant_config.get("vector_size", 384),
            distance=qdrant_config.get("distance", "Cosine"),
        )
    except Exception as e:
        logger.warning(f"Could not load config: {e}, using defaults")
        return QdrantVectorStore()
