#!/bin/bash

# Intelligent Documents Q&A System - Management Script
# Script to manage various tasks: install, ingest, api, ui

set -e  # Exit on any error

# Colors for output
RED='\\033[0;31m'
GREEN='\\033[0;32m'
YELLOW='\\033[1;33m'
BLUE='\\033[0;34m'
NC='\\033[0m' # No Color

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$PROJECT_ROOT/venv"
CONFIG_FILE="$PROJECT_ROOT/config.yaml"
ENV_FILE="$PROJECT_ROOT/.env"

# Functions
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

check_python() {
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_CMD="python3"
    elif command -v python >/dev/null 2>&1; then
        PYTHON_CMD="python"
    else
        print_error "Python not found. Please install Python 3.9 or higher."
        exit 1
    fi
    
    print_info "Using Python: $($PYTHON_CMD --version)"
}

check_requirements() {
    if [ ! -f "$PROJECT_ROOT/requirements.txt" ]; then
        print_error "requirements.txt not found in $PROJECT_ROOT"
        exit 1
    fi
}

create_env_file() {
    if [ ! -f "$ENV_FILE" ]; then
        if [ -f "$PROJECT_ROOT/.env.example" ]; then
            print_info "Creating .env file from .env.example"
            cp "$PROJECT_ROOT/.env.example" "$ENV_FILE"
            print_warning "Please edit .env file and add your API keys and configuration"
        else
            print_error ".env.example file not found"
            exit 1
        fi
    else
        print_info ".env file already exists"
    fi
}

activate_venv() {
    if [ -f "$VENV_DIR/bin/activate" ]; then
        source "$VENV_DIR/bin/activate"
        print_info "Activated virtual environment"
    elif [ -f "$VENV_DIR/Scripts/activate" ]; then
        source "$VENV_DIR/Scripts/activate"
        print_info "Activated virtual environment (Windows)"
    else
        print_warning "Virtual environment not found, using system Python"
    fi
}

# Command functions
cmd_install() {
    print_info "Installing Intelligent Documents Q&A System..."
    
    check_python
    check_requirements
    
    # Create virtual environment if it doesn't exist
    if [ ! -d "$VENV_DIR" ]; then
        print_info "Creating virtual environment..."
        $PYTHON_CMD -m venv "$VENV_DIR"
        print_success "Virtual environment created"
    else
        print_info "Virtual environment already exists"
    fi
    
    # Activate virtual environment
    activate_venv
    
    # Upgrade pip
    print_info "Upgrading pip..."
    python -m pip install --upgrade pip
    
    # Install requirements
    print_info "Installing Python packages..."
    pip install -r "$PROJECT_ROOT/requirements.txt"
    
    # Create .env file
    create_env_file
    
    # Create data directories
    mkdir -p "$PROJECT_ROOT/data/raw"
    mkdir -p "$PROJECT_ROOT/data/processed"
    
    print_success "Installation completed!"
    print_info "Next steps:"
    echo "  1. Edit .env file and add your API keys"
    echo "  2. Start Qdrant: docker run -p 6333:6333 -p 6334:6334 -v \$(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant"
    echo "  3. Add documents to data/raw/ directory"
    echo "  4. Run ingestion: ./scripts/run.sh ingest"
    echo "  5. Start API server: ./scripts/run.sh api"
}

cmd_ingest() {
    print_info "Starting document ingestion..."
    
    activate_venv
    
    # Check if data/raw exists and has files
    if [ ! -d "$PROJECT_ROOT/data/raw" ]; then
        print_error "data/raw directory not found. Please create it and add your documents."
        exit 1
    fi
    
    # Count files in data/raw
    file_count=$(find "$PROJECT_ROOT/data/raw" -type f \\( -name "*.pdf" -o -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" -o -name "*.bmp" -o -name "*.tiff" -o -name "*.webp" \\) | wc -l)
    
    if [ "$file_count" -eq 0 ]; then
        print_error "No supported files found in data/raw directory."
        print_info "Supported formats: PDF, JPG, JPEG, PNG, BMP, TIFF, WEBP"
        exit 1
    fi
    
    print_info "Found $file_count files to process"
    
    # Check if .env file exists
    if [ ! -f "$ENV_FILE" ]; then
        print_error ".env file not found. Please run './scripts/run.sh install' first."
        exit 1
    fi
    
    # Run ingestion
    cd "$PROJECT_ROOT"
    python -m manager.pipelines.ingestion "$PROJECT_ROOT/data/raw" --config="$CONFIG_FILE" --recursive --validate
    
    print_success "Document ingestion completed!"
}

cmd_api() {
    print_info "Starting API server..."
    
    activate_venv
    
    # Check if .env file exists
    if [ ! -f "$ENV_FILE" ]; then
        print_error ".env file not found. Please run './scripts/run.sh install' first."
        exit 1
    fi
    
    # Start API server
    cd "$PROJECT_ROOT"
    python -m manager.api.main --config="$CONFIG_FILE"
}

cmd_ui() {
    print_info "Starting Streamlit UI..."
    
    activate_venv
    
    # Check if streamlit app exists
    if [ ! -f "$PROJECT_ROOT/ui/app.py" ]; then
        print_warning "Streamlit UI not implemented yet."
        print_info "You can access the API documentation at: http://localhost:8000/docs"
        exit 1
    fi
    
    # Start Streamlit app
    cd "$PROJECT_ROOT"
    streamlit run ui/app.py
}

cmd_test() {
    print_info "Running tests..."
    
    activate_venv
    
    # Check if tests directory exists
    if [ ! -d "$PROJECT_ROOT/tests" ]; then
        print_warning "Tests directory not found. Creating basic test..."
        
        # Create a basic test
        mkdir -p "$PROJECT_ROOT/tests"
        cat > "$PROJECT_ROOT/tests/test_basic.py" << EOF
#!/usr/bin/env python3
"""Basic tests for the system"""

def test_imports():
    """Test that all modules can be imported"""
    try:
        from manager.core.ocr_processor import OCRProcessor
        from manager.core.text_splitter import SmartTextSplitter
        from manager.core.embedder import TextEmbedder
        from manager.core.vector_store import QdrantVectorStore
        from manager.utils.litellm_client import LiteLLMClient
        print("All imports successful")
        return True
    except ImportError as e:
        print(f"Import error: {e}")
        return False

if __name__ == "__main__":
    success = test_imports()
    exit(0 if success else 1)
EOF
    fi
    
    # Run tests
    cd "$PROJECT_ROOT"
    python -m pytest tests/ -v
}

cmd_clean() {
    print_info "Cleaning up..."
    
    # Remove __pycache__ directories
    find "$PROJECT_ROOT" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    
    # Remove .pyc files
    find "$PROJECT_ROOT" -name "*.pyc" -delete 2>/dev/null || true
    
    # Remove .env file (ask for confirmation)
    if [ -f "$ENV_FILE" ]; then
        read -p "Remove .env file? (y/N): " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            rm "$ENV_FILE"
            print_info "Removed .env file"
        fi
    fi
    
    print_success "Cleanup completed!"
}

cmd_status() {
    print_info "System Status Check"
    echo "===================="
    
    # Check Python
    check_python
    echo "Python: $($PYTHON_CMD --version)"
    
    # Check virtual environment
    if [ -d "$VENV_DIR" ]; then
        echo "Virtual Environment: ✓ Found"
    else
        echo "Virtual Environment: ✗ Not found"
    fi
    
    # Check .env file
    if [ -f "$ENV_FILE" ]; then
        echo "Environment file: ✓ Found"
    else
        echo "Environment file: ✗ Not found"
    fi
    
    # Check config file
    if [ -f "$CONFIG_FILE" ]; then
        echo "Config file: ✓ Found"
    else
        echo "Config file: ✗ Not found"
    fi
    
    # Check data directory
    if [ -d "$PROJECT_ROOT/data/raw" ]; then
        file_count=$(find "$PROJECT_ROOT/data/raw" -type f \\( -name "*.pdf" -o -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" -o -name "*.bmp" -o -name "*.tiff" -o -name "*.webp" \\) | wc -l)
        echo "Documents in data/raw: $file_count files"
    else
        echo "Data directory: ✗ Not found"
    fi
    
    # Check if Qdrant is running
    if curl -s http://localhost:6333/collections >/dev/null 2>&1; then
        echo "Qdrant server: ✓ Running on port 6333"
    else
        echo "Qdrant server: ✗ Not accessible on port 6333"
    fi
    
    # Check API server
    if curl -s http://localhost:8000/health >/dev/null 2>&1; then
        echo "API server: ✓ Running on port 8000"
    else
        echo "API server: ✗ Not accessible on port 8000"
    fi
}

cmd_help() {
    cat << EOF
Intelligent Documents Q&A - Management Script

Usage: $0 <command> [options]

Commands:
  install     Install dependencies and set up the system
  ingest      Process documents and ingest them into the vector database
  api         Start the FastAPI server
  ui          Start the Streamlit UI (if available)
  test        Run tests
  clean       Clean up temporary files and caches
  status      Check system status
  help        Show this help message

Examples:
  $0 install                    # Install the system
  $0 ingest                     # Process documents in data/raw/
  $0 api                        # Start API server on http://localhost:8000
  $0 status                     # Check system status

Prerequisites:
  - Python 3.9 or higher
  - Docker (for Qdrant)
  - Internet connection (for downloading models)

For more information, see README.md
EOF
}

# Main script logic
main() {
    if [ $# -eq 0 ]; then
        print_error "No command provided"
        cmd_help
        exit 1
    fi
    
    case "$1" in
        install)
            cmd_install
            ;;
        ingest)
            cmd_ingest
            ;;
        api)
            cmd_api
            ;;
        ui)
            cmd_ui
            ;;
        test)
            cmd_test
            ;;
        clean)
            cmd_clean
            ;;
        status)
            cmd_status
            ;;
        help|--help|-h)
            cmd_help
            ;;
        *)
            print_error "Unknown command: $1"
            cmd_help
            exit 1
            ;;
    esac
}

# Run main function with all arguments
main "$@"