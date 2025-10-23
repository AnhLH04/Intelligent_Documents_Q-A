"""
FastAPI server for Intelligent Documents Q&A System
Provides REST API endpoints for document ingestion and question answering
"""

import os
import time
import asyncio
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Any
import yaml
import uvicorn
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, File, UploadFile, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

try:
    from loguru import logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)

# Import local modules
try:
    from .models import (
        QueryRequest,
        QueryResponse,
        IngestionRequest,
        IngestionResponse,
        HealthResponse,
        StatsResponse,
        ErrorResponse,
        FileUploadResponse,
        ConfigUpdate,
        ConfigResponse,
        SystemInfo,
        PipelineStats,
        IngestionStats,
        QueryMetadata,
        SourceInfo,
    )
    from ..pipelines.ingestion import DocumentIngestionPipeline
    from ..pipelines.qa import QAQueryProcessor
except ImportError:
    # For standalone execution
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    try:
        from api.models import *
        from pipelines.ingestion import DocumentIngestionPipeline
        from pipelines.qa import QAQueryProcessor
    except ImportError as e:
        logger.error(f"Could not import required modules: {e}")
        raise


# Global variables for pipeline instances
ingestion_pipeline: Optional[DocumentIngestionPipeline] = None
qa_processor: Optional[QAQueryProcessor] = None
app_start_time = time.time()
config: Dict = {}


def load_config(config_path: str = "config.yaml") -> Dict:
    """Load configuration from file"""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.warning(f"Could not load config: {e}")
        return {}


async def initialize_pipelines():
    """Initialize ingestion and Q&A pipelines"""
    global ingestion_pipeline, qa_processor, config

    try:
        logger.info("Initializing pipelines...")

        # Load configuration
        config = load_config()

        # Initialize ingestion pipeline
        logger.info("Creating ingestion pipeline...")
        ingestion_pipeline = DocumentIngestionPipeline()

        # Initialize Q&A processor
        logger.info("Creating Q&A processor...")
        qa_processor = QAQueryProcessor()

        # Validate pipelines
        if ingestion_pipeline:
            ingestion_validation = ingestion_pipeline.validate_pipeline()
            logger.info(f"Ingestion pipeline validation: {ingestion_validation}")

        if qa_processor:
            qa_validation = qa_processor.validate_pipeline()
            logger.info(f"Q&A pipeline validation: {qa_validation}")

        logger.info("Pipelines initialized successfully")

    except Exception as e:
        logger.error(f"Failed to initialize pipelines: {e}")
        raise


async def cleanup_pipelines():
    """Cleanup resources on shutdown"""
    logger.info("Cleaning up pipelines...")
    # Add any cleanup logic here if needed


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan"""
    # Startup
    await initialize_pipelines()
    yield
    # Shutdown
    await cleanup_pipelines()


# Create FastAPI application
app = FastAPI(
    title="Intelligent Documents Q&A API",
    description="API for document ingestion and intelligent question answering with OCR support",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Dependency to get pipelines
def get_ingestion_pipeline() -> DocumentIngestionPipeline:
    """Get ingestion pipeline instance"""
    if ingestion_pipeline is None:
        raise HTTPException(status_code=503, detail="Ingestion pipeline not available")
    return ingestion_pipeline


def get_qa_processor() -> QAQueryProcessor:
    """Get Q&A processor instance"""
    if qa_processor is None:
        raise HTTPException(status_code=503, detail="Q&A processor not available")
    return qa_processor


# API Endpoints


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Intelligent Documents Q&A API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    current_time = datetime.utcnow().isoformat()
    uptime = time.time() - app_start_time

    # Check component status
    components = {
        "ingestion_pipeline": ingestion_pipeline is not None,
        "qa_processor": qa_processor is not None,
    }

    # Get collection info if available
    collection_info = None
    if qa_processor and qa_processor.vector_store:
        try:
            collection_info = qa_processor.vector_store.get_collection_info()
        except Exception:
            pass

    system_info = SystemInfo(
        system_name="Intelligent Documents Q&A",
        version="1.0.0",
        status="healthy" if all(components.values()) else "degraded",
        components=components,
        collection_info=collection_info,
    )

    return HealthResponse(
        status="healthy" if all(components.values()) else "degraded",
        timestamp=current_time,
        uptime=uptime,
        system_info=system_info,
    )


@app.post("/query", response_model=QueryResponse)
async def process_query(
    request: QueryRequest, processor: QAQueryProcessor = Depends(get_qa_processor)
):
    """Process Q&A query"""
    try:
        logger.info(f"Processing query: {request.query[:100]}...")

        # Process the query
        result = processor.process_query(
            query=request.query,
            provider=request.provider,
            language=request.language,
            include_sources=request.include_sources,
        )

        # Convert to response model
        sources = []
        if result.get("sources"):
            sources = [SourceInfo(**source) for source in result["sources"]]

        metadata = QueryMetadata(**result["metadata"])

        return QueryResponse(
            query=result["query"],
            answer=result["answer"],
            sources=sources,
            metadata=metadata,
            success=result["success"],
            error=result.get("error"),
        )

    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestionResponse)
async def ingest_documents(
    request: IngestionRequest,
    background_tasks: BackgroundTasks,
    pipeline: DocumentIngestionPipeline = Depends(get_ingestion_pipeline),
):
    """Ingest documents from directory"""
    try:
        directory_path = Path(request.directory_path)

        if not directory_path.exists():
            raise HTTPException(
                status_code=404, detail=f"Directory not found: {directory_path}"
            )

        logger.info(f"Starting ingestion for directory: {directory_path}")

        start_time = time.time()

        # Process directory
        results = pipeline.process_directory(
            directory_path=directory_path, recursive=request.recursive
        )

        processing_time = time.time() - start_time

        # Create stats object
        stats = IngestionStats(
            total_documents=results["total_files"],
            successful_documents=results["successful_files"],
            failed_documents=results["failed_files"],
            failed_document_names=[
                f["file_name"] for f in results["files"] if not f.get("success", False)
            ],
            total_chunks=results["total_chunks_created"],
            successful_chunks=results[
                "total_chunks_created"
            ],  # Assuming all created chunks are successful
        )

        return IngestionResponse(
            success=results["successful_files"] > 0,
            message=f"Processed {results['successful_files']}/{results['total_files']} files successfully",
            stats=stats,
            processing_time=processing_time,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during ingestion: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload", response_model=FileUploadResponse)
async def upload_file(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
    pipeline: DocumentIngestionPipeline = Depends(get_ingestion_pipeline),
):
    """Upload and process a single file"""
    try:
        # Check file type
        file_config = config.get("file_processing", {})
        supported_formats = file_config.get(
            "supported_formats",
            [".pdf", ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"],
        )

        file_extension = Path(file.filename).suffix.lower()
        if file_extension not in supported_formats:
            raise HTTPException(
                status_code=400, detail=f"Unsupported file format: {file_extension}"
            )

        # Check file size
        max_size = file_config.get("max_file_size", 10485760)  # 10MB default
        if file.size and file.size > max_size:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Max size: {max_size / 1024 / 1024:.1f}MB",
            )

        # Save uploaded file temporarily
        upload_dir = Path("data/raw")
        upload_dir.mkdir(parents=True, exist_ok=True)

        file_path = upload_dir / file.filename

        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        # Process the file
        result = pipeline.process_single_file(file_path)

        # Clean up temporary file (optional)
        # file_path.unlink()

        return FileUploadResponse(
            success=result["success"],
            message=(
                f"File processed successfully"
                if result["success"]
                else f"Processing failed: {result.get('error', 'Unknown error')}"
            ),
            file_name=file.filename,
            processing_id=None,  # Could implement processing tracking
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading file: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", response_model=StatsResponse)
async def get_statistics(
    pipeline: DocumentIngestionPipeline = Depends(get_ingestion_pipeline),
    processor: QAQueryProcessor = Depends(get_qa_processor),
):
    """Get system statistics"""
    try:
        # Get Q&A stats
        qa_stats_data = processor.get_stats()
        qa_stats = PipelineStats(**qa_stats_data)

        # Get collection info
        collection_info = None
        if processor.vector_store:
            try:
                collection_info = processor.vector_store.get_collection_info()
            except Exception as e:
                logger.warning(f"Could not get collection info: {e}")

        return StatsResponse(
            ingestion_stats=pipeline.get_pipeline_stats(),
            qa_stats=qa_stats,
            collection_info=collection_info,
        )

    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reset-stats")
async def reset_statistics(
    pipeline: DocumentIngestionPipeline = Depends(get_ingestion_pipeline),
    processor: QAQueryProcessor = Depends(get_qa_processor),
):
    """Reset pipeline statistics"""
    try:
        pipeline.reset_stats()
        processor.reset_stats()
        return {"message": "Statistics reset successfully"}
    except Exception as e:
        logger.error(f"Error resetting statistics: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/config")
async def get_config():
    """Get current configuration"""
    return {"config": config}


@app.post("/config", response_model=ConfigResponse)
async def update_config(update: ConfigUpdate):
    """Update configuration (runtime only, not persisted)"""
    try:
        global config

        if update.section not in config:
            config[update.section] = {}

        config[update.section][update.key] = update.value

        return ConfigResponse(
            success=True,
            message=f"Configuration updated: {update.section}.{update.key}",
            current_config=config,
        )

    except Exception as e:
        logger.error(f"Error updating configuration: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/collection")
async def clear_collection(processor: QAQueryProcessor = Depends(get_qa_processor)):
    """Clear all documents from vector collection"""
    try:
        if not processor.vector_store:
            raise HTTPException(status_code=503, detail="Vector store not available")

        success = processor.vector_store.clear_collection()

        if success:
            return {"message": "Collection cleared successfully"}
        else:
            raise HTTPException(status_code=500, detail="Failed to clear collection")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error clearing collection: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/providers")
async def get_available_providers(
    processor: QAQueryProcessor = Depends(get_qa_processor),
):
    """Get list of available LLM providers"""
    try:
        if not processor.llm_client:
            raise HTTPException(status_code=503, detail="LLM client not available")

        providers = processor.llm_client.get_available_providers()
        return {"providers": providers}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting providers: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content=ErrorResponse(
            error="Not Found",
            detail=str(exc.detail) if hasattr(exc, "detail") else "Resource not found",
            timestamp=datetime.utcnow().isoformat(),
        ).dict(),
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal Server Error",
            detail="An unexpected error occurred",
            timestamp=datetime.utcnow().isoformat(),
        ).dict(),
    )


# Run server
def main():
    """Main function to run the server"""
    import argparse

    parser = argparse.ArgumentParser(description="Intelligent Documents Q&A API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")

    args = parser.parse_args()

    # Load configuration for server settings
    try:
        with open(args.config, "r", encoding="utf-8") as f:
            server_config = yaml.safe_load(f).get("api", {})
    except Exception:
        server_config = {}

    # Use config values or command line arguments
    host = server_config.get("host", args.host)
    port = server_config.get("port", args.port)
    reload = server_config.get("reload", args.reload)

    logger.info(f"Starting Intelligent Documents Q&A API server on {host}:{port}")

    uvicorn.run("main:app" if reload else app, host=host, port=port, reload=reload)


if __name__ == "__main__":
    main()
