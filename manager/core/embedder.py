"""
Embedder module for creating vector embeddings from text
Supports various embedding models via sentence-transformers
"""

import numpy as np
from typing import List, Dict, Optional
import yaml

try:
    from sentence_transformers import SentenceTransformer
    import torch
except ImportError:
    SentenceTransformer = None
    torch = None

try:
    from loguru import logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)


class TextEmbedder:
    """
    Text embedder using sentence-transformers for creating vector embeddings
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        cache_folder: Optional[str] = None,
    ):
        """
        Initialize text embedder

        Args:
            model_name: Name of the sentence-transformer model
            device: Device to run on ('cpu' or 'cuda')
            batch_size: Batch size for encoding
            normalize_embeddings: Whether to normalize embeddings
            cache_folder: Optional cache folder for model
        """
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers is required but not installed")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings

        # Check if CUDA is available
        if device == "cuda" and torch and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, falling back to CPU")
            self.device = "cpu"

        try:
            logger.info(f"Loading embedding model: {model_name}")
            self.model = SentenceTransformer(
                model_name, device=self.device, cache_folder=cache_folder
            )

            # Get embedding dimension
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(
                f"Model loaded successfully. Embedding dimension: {self.embedding_dim}"
            )

        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

    def encode_texts(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Encode a list of texts into embeddings

        Args:
            texts: List of texts to encode
            show_progress: Whether to show progress bar

        Returns:
            Array of embeddings with shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.array([])

        try:
            logger.info(
                f"Encoding {len(texts)} texts with batch size {self.batch_size}"
            )

            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
            )

            logger.info(f"Successfully encoded {len(texts)} texts")
            return embeddings

        except Exception as e:
            logger.error(f"Error encoding texts: {e}")
            raise

    def encode_single_text(self, text: str) -> np.ndarray:
        """
        Encode a single text into embedding

        Args:
            text: Text to encode

        Returns:
            Embedding vector
        """
        return self.encode_texts([text], show_progress=False)[0]

    def encode_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """
        Encode text chunks and add embeddings to chunk metadata

        Args:
            chunks: List of text chunks from text splitter

        Returns:
            Chunks with added embeddings
        """
        if not chunks:
            return []

        # Extract texts from chunks
        texts = [chunk["content"] for chunk in chunks]

        # Generate embeddings
        embeddings = self.encode_texts(texts)

        # Add embeddings to chunks
        for i, chunk in enumerate(chunks):
            chunk["embedding"] = embeddings[i]
            chunk["embedding_model"] = self.model_name
            chunk["embedding_dim"] = self.embedding_dim

        logger.info(f"Added embeddings to {len(chunks)} chunks")
        return chunks

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a query for similarity search

        Args:
            query: Query text

        Returns:
            Query embedding vector
        """
        return self.encode_single_text(query)

    def compute_similarity(
        self, query_embedding: np.ndarray, doc_embeddings: np.ndarray
    ) -> np.ndarray:
        """
        Compute cosine similarity between query and document embeddings

        Args:
            query_embedding: Query embedding vector
            doc_embeddings: Document embeddings matrix

        Returns:
            Similarity scores array
        """
        # Normalize vectors if not already normalized
        if not self.normalize_embeddings:
            query_embedding = query_embedding / np.linalg.norm(query_embedding)
            doc_embeddings = doc_embeddings / np.linalg.norm(
                doc_embeddings, axis=1, keepdims=True
            )

        # Compute cosine similarity
        similarities = np.dot(doc_embeddings, query_embedding)
        return similarities

    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model

        Returns:
            Model information dictionary
        """
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dim,
            "device": self.device,
            "batch_size": self.batch_size,
            "normalize_embeddings": self.normalize_embeddings,
            "max_seq_length": getattr(self.model, "max_seq_length", None),
        }

    def save_embeddings(self, embeddings: np.ndarray, file_path: str):
        """
        Save embeddings to file

        Args:
            embeddings: Embeddings array
            file_path: Path to save file
        """
        try:
            np.save(file_path, embeddings)
            logger.info(f"Embeddings saved to {file_path}")
        except Exception as e:
            logger.error(f"Error saving embeddings: {e}")
            raise

    def load_embeddings(self, file_path: str) -> np.ndarray:
        """
        Load embeddings from file

        Args:
            file_path: Path to embeddings file

        Returns:
            Loaded embeddings array
        """
        try:
            embeddings = np.load(file_path)
            logger.info(f"Embeddings loaded from {file_path}")
            return embeddings
        except Exception as e:
            logger.error(f"Error loading embeddings: {e}")
            raise


class MultilingualEmbedder(TextEmbedder):
    """
    Specialized embedder for multilingual content, optimized for Vietnamese
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        **kwargs,
    ):
        """
        Initialize multilingual embedder

        Args:
            model_name: Multilingual model name
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(model_name=model_name, **kwargs)

    def preprocess_vietnamese_text(self, text: str) -> str:
        """
        Preprocess Vietnamese text for better embedding quality

        Args:
            text: Input Vietnamese text

        Returns:
            Preprocessed text
        """
        # Basic Vietnamese text normalization
        # Remove excessive whitespace
        text = " ".join(text.split())

        # Normalize Vietnamese characters (if needed)
        # This is a basic implementation, could be enhanced with proper Vietnamese NLP

        return text

    def encode_texts(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Override to preprocess Vietnamese texts
        """
        # Preprocess Vietnamese texts
        processed_texts = [self.preprocess_vietnamese_text(text) for text in texts]

        return super().encode_texts(processed_texts, show_progress)


def load_config_and_create_embedder(config_path: str = "config.yaml") -> TextEmbedder:
    """
    Load configuration and create embedder instance

    Args:
        config_path: Path to configuration file

    Returns:
        Configured TextEmbedder instance
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        embedding_config = config.get("embedding", {})

        return TextEmbedder(
            model_name=embedding_config.get(
                "model_name", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            device=embedding_config.get("device", "cpu"),
            batch_size=embedding_config.get("batch_size", 32),
        )
    except Exception as e:
        logger.warning(f"Could not load config: {e}, using defaults")
        return TextEmbedder()


def create_multilingual_embedder(
    config_path: str = "config.yaml",
) -> MultilingualEmbedder:
    """
    Create multilingual embedder for Vietnamese content

    Args:
        config_path: Path to configuration file

    Returns:
        Configured MultilingualEmbedder instance
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        embedding_config = config.get("embedding", {})

        return MultilingualEmbedder(
            device=embedding_config.get("device", "cpu"),
            batch_size=embedding_config.get("batch_size", 32),
        )
    except Exception as e:
        logger.warning(f"Could not load config: {e}, using defaults")
        return MultilingualEmbedder()
