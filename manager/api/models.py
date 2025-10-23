"""
Pydantic models for API requests and responses
"""

from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field


# Request Models
class QueryRequest(BaseModel):
    """Request model for Q&A queries"""

    query: str = Field(..., description="User question", min_length=1, max_length=1000)
    provider: Optional[str] = Field(
        None, description="LLM provider to use (gemini, openai, local)"
    )
    language: str = Field("vietnamese", description="Response language")
    include_sources: bool = Field(
        True, description="Whether to include source information"
    )
    top_k: Optional[int] = Field(
        None, description="Number of documents to retrieve", ge=1, le=50
    )
    top_n: Optional[int] = Field(
        None, description="Number of documents to rerank", ge=1, le=20
    )


class FileUploadResponse(BaseModel):
    """Response model for file upload"""

    success: bool
    message: str
    file_name: str
    processing_id: Optional[str] = None


class IngestionRequest(BaseModel):
    """Request model for document ingestion"""

    directory_path: str = Field(
        ..., description="Path to directory containing documents"
    )
    recursive: bool = Field(True, description="Whether to process subdirectories")
    force_reprocess: bool = Field(
        False, description="Whether to reprocess existing documents"
    )


# Response Models
class SourceInfo(BaseModel):
    """Information about document sources"""

    source_file: str
    title: Optional[str] = None
    similarity_score: float
    rerank_score: Optional[float] = None
    chunk_id: Optional[int] = None


class QueryMetadata(BaseModel):
    """Metadata about query processing"""

    retrieval_time: float
    reranking_time: float
    generation_time: float
    total_time: float
    documents_retrieved: int
    documents_reranked: int
    model_used: str
    provider_used: str
    token_usage: Optional[Dict[str, int]] = None


class QueryResponse(BaseModel):
    """Response model for Q&A queries"""

    query: str
    answer: str
    sources: List[SourceInfo] = []
    metadata: QueryMetadata
    success: bool
    error: Optional[str] = None


class IngestionStats(BaseModel):
    """Statistics from document ingestion"""

    total_documents: int
    successful_documents: int
    failed_documents: int
    failed_document_names: List[str] = []
    total_chunks: int
    successful_chunks: int


class IngestionResponse(BaseModel):
    """Response model for document ingestion"""

    success: bool
    message: str
    stats: Optional[IngestionStats] = None
    processing_time: float
    error: Optional[str] = None


class SystemInfo(BaseModel):
    """System information and status"""

    system_name: str
    version: str
    status: str
    components: Dict[str, bool]
    collection_info: Optional[Dict[str, Any]] = None


class HealthResponse(BaseModel):
    """Health check response"""

    status: str
    timestamp: str
    uptime: float
    system_info: SystemInfo


class PipelineStats(BaseModel):
    """Pipeline statistics"""

    total_queries: int
    successful_queries: int
    avg_retrieval_time: float
    avg_reranking_time: float
    avg_generation_time: float
    avg_total_time: float


class StatsResponse(BaseModel):
    """Statistics response"""

    ingestion_stats: Optional[Dict[str, Any]] = None
    qa_stats: PipelineStats
    collection_info: Optional[Dict[str, Any]] = None


class ErrorResponse(BaseModel):
    """Error response model"""

    error: str
    detail: Optional[str] = None
    timestamp: str


# Configuration Models
class ConfigUpdate(BaseModel):
    """Model for updating configuration"""

    section: str = Field(..., description="Configuration section to update")
    key: str = Field(..., description="Configuration key")
    value: Any = Field(..., description="New value")


class ConfigResponse(BaseModel):
    """Response for configuration operations"""

    success: bool
    message: str
    current_config: Optional[Dict[str, Any]] = None
