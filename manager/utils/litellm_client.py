"""
LiteLLM Client for interacting with various LLM providers
Supports Gemini API, OpenAI, and local models via vLLM/SGLang
"""

import os
from typing import List, Dict, Optional, Any
import yaml

try:
    import litellm
    from litellm import completion, embedding
except ImportError:
    litellm = None
    completion = None
    embedding = None

try:
    from loguru import logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)


class LiteLLMClient:
    """
    Client for interacting with various LLM providers using LiteLLM
    """

    def __init__(
        self,
        default_provider: str = "gemini",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        api_keys: Optional[Dict[str, str]] = None,
        local_endpoint: Optional[str] = None,
        local_model: Optional[str] = None,
    ):
        """
        Initialize LiteLLM client

        Args:
            default_provider: Default LLM provider (gemini, openai, local)
            temperature: Temperature for text generation
            max_tokens: Maximum tokens for response
            api_keys: Dictionary of API keys for different providers
            local_endpoint: Endpoint for local model server
            local_model: Local model name
        """
        if litellm is None:
            raise ImportError("litellm is required but not installed")

        self.default_provider = default_provider
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.local_endpoint = local_endpoint
        self.local_model = local_model

        # Set up API keys
        if api_keys:
            for provider, key in api_keys.items():
                if provider == "gemini" and key:
                    os.environ["GOOGLE_API_KEY"] = key
                elif provider == "openai" and key:
                    os.environ["OPENAI_API_KEY"] = key

        # Configure LiteLLM
        self._configure_litellm()

        logger.info(
            f"LiteLLM client initialized with default provider: {default_provider}"
        )

    def _configure_litellm(self):
        """Configure LiteLLM settings"""
        try:
            # Set logging level for LiteLLM (reduce noise)
            litellm.set_verbose = False

            # Configure local endpoint if provided
            if self.local_endpoint and self.local_model:
                # Add custom model mapping for local endpoint
                litellm.model_cost = litellm.model_cost or {}

            logger.info("LiteLLM configured successfully")

        except Exception as e:
            logger.error(f"Error configuring LiteLLM: {e}")
            raise

    def _get_model_name(self, provider: Optional[str] = None) -> str:
        """
        Get model name based on provider

        Args:
            provider: LLM provider name

        Returns:
            Model name string for the provider
        """
        provider = provider or self.default_provider

        model_map = {
            "gemini": "gemini/gemini-pro",
            "openai": "gpt-3.5-turbo",
            "local": self.local_model or "local-model",
        }

        return model_map.get(provider, model_map["gemini"])

    def generate_response(
        self,
        messages: List[Dict[str, str]],
        provider: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        """
        Generate response from LLM

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            provider: LLM provider to use
            temperature: Temperature override
            max_tokens: Max tokens override
            stream: Whether to stream response

        Returns:
            Response dictionary with generated text and metadata
        """
        try:
            model = self._get_model_name(provider)
            temp = temperature if temperature is not None else self.temperature
            max_tok = max_tokens if max_tokens is not None else self.max_tokens

            # Handle local endpoint
            if (provider or self.default_provider) == "local" and self.local_endpoint:
                # For local models, we might need to adjust the model name
                model = f"openai/{self.local_model}"
                # Set base URL for local endpoint
                litellm.api_base = self.local_endpoint

            logger.info(f"Generating response with model: {model}")

            response = completion(
                model=model,
                messages=messages,
                temperature=temp,
                max_tokens=max_tok,
                stream=stream,
            )

            if stream:
                return {"response": response, "streaming": True}

            # Extract response content
            content = response.choices[0].message.content

            result = {
                "response": content,
                "model": model,
                "provider": provider or self.default_provider,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                },
                "streaming": False,
            }

            logger.info(
                f"Response generated successfully. Tokens used: {result['usage']['total_tokens']}"
            )
            return result

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise

    def answer_question(
        self,
        question: str,
        context: str,
        provider: Optional[str] = None,
        language: str = "vietnamese",
    ) -> Dict[str, Any]:
        """
        Answer a question based on provided context

        Args:
            question: User question
            context: Retrieved context from documents
            provider: LLM provider to use
            language: Response language

        Returns:
            Answer with metadata
        """
        # Create system prompt
        if language.lower() == "vietnamese":
            system_prompt = """Bạn là một trợ lý AI thông minh chuyên trả lời câu hỏi dựa trên tài liệu được cung cấp. 

Quy tắc quan trọng:
1. CHỈ sử dụng thông tin từ văn bản được cung cấp để trả lời
2. Nếu không tìm thấy thông tin liên quan, hãy nói "Tôi không tìm thấy thông tin liên quan trong tài liệu được cung cấp"
3. Trả lời một cách chính xác, súc tích và dễ hiểu
4. Sử dụng tiếng Việt tự nhiên và lịch sự
5. Nếu có thể, trích dẫn phần nào trong tài liệu có thông tin liên quan

Hãy trả lời câu hỏi dựa trên ngữ cảnh được cung cấp."""
        else:
            system_prompt = """You are an intelligent AI assistant that answers questions based on provided documents.

Important rules:
1. ONLY use information from the provided text to answer
2. If no relevant information is found, say "I cannot find relevant information in the provided documents"
3. Answer accurately, concisely, and clearly
4. Use natural and polite language
5. If possible, cite which part of the document contains the relevant information

Please answer the question based on the provided context."""

        # Create messages
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Ngữ cảnh: {context}\\n\\nCâu hỏi: {question}",
            },
        ]

        return self.generate_response(messages, provider)

    def summarize_text(
        self,
        text: str,
        provider: Optional[str] = None,
        language: str = "vietnamese",
        max_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Summarize given text

        Args:
            text: Text to summarize
            provider: LLM provider to use
            language: Summary language
            max_length: Maximum length of summary

        Returns:
            Summary with metadata
        """
        if language.lower() == "vietnamese":
            prompt = (
                f"Hãy tóm tắt văn bản sau một cách súc tích và chính xác:\\n\\n{text}"
            )
            if max_length:
                prompt += f"\\n\\nTóm tắt không quá {max_length} từ."
        else:
            prompt = f"Please summarize the following text concisely and accurately:\\n\\n{text}"
            if max_length:
                prompt += f"\\n\\nSummary should not exceed {max_length} words."

        messages = [{"role": "user", "content": prompt}]

        return self.generate_response(messages, provider)

    def test_connection(self, provider: Optional[str] = None) -> Dict[str, Any]:
        """
        Test connection to LLM provider

        Args:
            provider: Provider to test

        Returns:
            Test result with status and details
        """
        try:
            test_messages = [
                {
                    "role": "user",
                    "content": "Hello, this is a connection test. Please respond with 'Connection successful'.",
                }
            ]

            response = self.generate_response(
                messages=test_messages, provider=provider, max_tokens=50
            )

            return {
                "status": "success",
                "provider": provider or self.default_provider,
                "model": response.get("model", "unknown"),
                "response": response.get("response", ""),
                "tokens_used": response.get("usage", {}).get("total_tokens", 0),
            }

        except Exception as e:
            return {
                "status": "error",
                "provider": provider or self.default_provider,
                "error": str(e),
            }

    def get_available_providers(self) -> List[str]:
        """
        Get list of available providers

        Returns:
            List of provider names
        """
        providers = ["gemini", "openai"]

        if self.local_endpoint and self.local_model:
            providers.append("local")

        return providers

    def switch_provider(self, new_provider: str):
        """
        Switch default provider

        Args:
            new_provider: New provider name
        """
        if new_provider in self.get_available_providers():
            self.default_provider = new_provider
            logger.info(f"Switched to provider: {new_provider}")
        else:
            raise ValueError(f"Provider {new_provider} is not available")


class CrossEncoderReranker:
    """
    Cross-encoder based reranker for improving retrieval results
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
    ):
        """
        Initialize cross-encoder reranker

        Args:
            model_name: Cross-encoder model name
            device: Device to run on
        """
        self.model_name = model_name
        self.device = device

        try:
            from sentence_transformers import CrossEncoder

            logger.info(f"Loading cross-encoder model: {model_name}")
            self.model = CrossEncoder(model_name, device=device)
            logger.info("Cross-encoder model loaded successfully")

        except ImportError:
            logger.error("sentence-transformers is required for reranking")
            self.model = None
        except Exception as e:
            logger.error(f"Error loading cross-encoder model: {e}")
            self.model = None

    def rerank(self, query: str, documents: List[str], top_n: int = 5) -> List[Dict]:
        """
        Rerank documents based on query relevance

        Args:
            query: Query text
            documents: List of document texts
            top_n: Number of top documents to return

        Returns:
            List of reranked documents with scores
        """
        if self.model is None:
            logger.warning(
                "Cross-encoder model not available, returning original order"
            )
            return [
                {"text": doc, "score": 1.0 - i * 0.1, "rank": i}
                for i, doc in enumerate(documents[:top_n])
            ]

        try:
            # Create query-document pairs
            pairs = [(query, doc) for doc in documents]

            # Get relevance scores
            scores = self.model.predict(pairs)

            # Combine documents with scores and sort
            scored_docs = [
                {"text": doc, "score": float(score), "original_rank": i}
                for i, (doc, score) in enumerate(zip(documents, scores))
            ]

            # Sort by score in descending order
            scored_docs.sort(key=lambda x: x["score"], reverse=True)

            # Add reranked position and return top_n
            for i, doc in enumerate(scored_docs[:top_n]):
                doc["rank"] = i

            logger.info(f"Reranked {len(documents)} documents, returning top {top_n}")
            return scored_docs[:top_n]

        except Exception as e:
            logger.error(f"Error during reranking: {e}")
            return [
                {"text": doc, "score": 1.0 - i * 0.1, "rank": i}
                for i, doc in enumerate(documents[:top_n])
            ]


def load_config_and_create_llm_client(
    config_path: str = "config.yaml",
) -> LiteLLMClient:
    """
    Load configuration and create LiteLLM client

    Args:
        config_path: Path to configuration file

    Returns:
        Configured LiteLLMClient instance
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        llm_config = config.get("llm", {})

        # Get API keys from environment
        api_keys = {
            "gemini": os.getenv("GEMINI_API_KEY"),
            "openai": os.getenv("OPENAI_API_KEY"),
        }

        # Get local endpoint configuration
        local_endpoint = os.getenv("LOCAL_LLM_ENDPOINT")
        local_model = os.getenv("DEFAULT_LOCAL_MODEL")

        return LiteLLMClient(
            default_provider=llm_config.get("default_provider", "gemini"),
            temperature=llm_config.get("temperature", 0.7),
            max_tokens=llm_config.get("max_tokens", 1024),
            api_keys=api_keys,
            local_endpoint=local_endpoint,
            local_model=local_model,
        )

    except Exception as e:
        logger.warning(f"Could not load config: {e}, using defaults")

        api_keys = {
            "gemini": os.getenv("GEMINI_API_KEY"),
            "openai": os.getenv("OPENAI_API_KEY"),
        }

        return LiteLLMClient(
            api_keys=api_keys,
            local_endpoint=os.getenv("LOCAL_LLM_ENDPOINT"),
            local_model=os.getenv("DEFAULT_LOCAL_MODEL"),
        )


def create_reranker(config_path: str = "config.yaml") -> CrossEncoderReranker:
    """
    Create cross-encoder reranker from configuration

    Args:
        config_path: Path to configuration file

    Returns:
        Configured CrossEncoderReranker instance
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        rerank_config = config.get("reranking", {})

        return CrossEncoderReranker(
            model_name=rerank_config.get(
                "model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"
            ),
            device=rerank_config.get("device", "cpu"),
        )

    except Exception as e:
        logger.warning(f"Could not load config: {e}, using defaults")
        return CrossEncoderReranker()
