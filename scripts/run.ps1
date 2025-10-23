# Intelligent Documents Q&A System - Windows PowerShell Script
# Script to manage various tasks: install, ingest, api, ui

param(
    [Parameter(Mandatory=$true)]
    [ValidateSet("install", "ingest", "api", "ui", "test", "clean", "status", "help")]
    [string]$Command,
    
    [string]$Config = "config.yaml"
)

# Configuration
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$VenvDir = Join-Path $ProjectRoot "venv"
$ConfigFile = Join-Path $ProjectRoot $Config
$EnvFile = Join-Path $ProjectRoot ".env"

# Functions
function Write-Info {
    param($Message)
    Write-Host "[INFO] $Message" -ForegroundColor Blue
}

function Write-Success {
    param($Message)
    Write-Host "[SUCCESS] $Message" -ForegroundColor Green
}

function Write-Warning {
    param($Message)
    Write-Host "[WARNING] $Message" -ForegroundColor Yellow
}

function Write-Error {
    param($Message)
    Write-Host "[ERROR] $Message" -ForegroundColor Red
}

function Test-Python {
    $pythonCommands = @("python", "python3", "py")
    
    foreach ($cmd in $pythonCommands) {
        try {
            $version = & $cmd --version 2>$null
            if ($LASTEXITCODE -eq 0) {
                Write-Info "Using Python: $version"
                return $cmd
            }
        }
        catch {
            continue
        }
    }
    
    Write-Error "Python not found. Please install Python 3.9 or higher."
    exit 1
}

function Test-Requirements {
    $requirementsPath = Join-Path $ProjectRoot "requirements.txt"
    if (-not (Test-Path $requirementsPath)) {
        Write-Error "requirements.txt not found in $ProjectRoot"
        exit 1
    }
}

function New-EnvFile {
    if (-not (Test-Path $EnvFile)) {
        $envExamplePath = Join-Path $ProjectRoot ".env.example"
        if (Test-Path $envExamplePath) {
            Write-Info "Creating .env file from .env.example"
            Copy-Item $envExamplePath $EnvFile
            Write-Warning "Please edit .env file and add your API keys and configuration"
        }
        else {
            Write-Error ".env.example file not found"
            exit 1
        }
    }
    else {
        Write-Info ".env file already exists"
    }
}

function Enable-VirtualEnv {
    $activateScript = Join-Path $VenvDir "Scripts\\Activate.ps1"
    if (Test-Path $activateScript) {
        & $activateScript
        Write-Info "Activated virtual environment"
    }
    else {
        Write-Warning "Virtual environment not found, using system Python"
    }
}

# Command functions
function Install-System {
    Write-Info "Installing Intelligent Documents Q&A System..."
    
    $pythonCmd = Test-Python
    Test-Requirements
    
    # Create virtual environment if it doesn't exist
    if (-not (Test-Path $VenvDir)) {
        Write-Info "Creating virtual environment..."
        & $pythonCmd -m venv $VenvDir
        Write-Success "Virtual environment created"
    }
    else {
        Write-Info "Virtual environment already exists"
    }
    
    # Activate virtual environment
    Enable-VirtualEnv
    
    # Upgrade pip
    Write-Info "Upgrading pip..."
    python -m pip install --upgrade pip
    
    # Install requirements
    Write-Info "Installing Python packages..."
    $requirementsPath = Join-Path $ProjectRoot "requirements.txt"
    pip install -r $requirementsPath
    
    # Create .env file
    New-EnvFile
    
    # Create data directories
    $dataRawDir = Join-Path $ProjectRoot "data\\raw"
    $dataProcessedDir = Join-Path $ProjectRoot "data\\processed"
    New-Item -ItemType Directory -Force -Path $dataRawDir | Out-Null
    New-Item -ItemType Directory -Force -Path $dataProcessedDir | Out-Null
    
    Write-Success "Installation completed!"
    Write-Info "Next steps:"
    Write-Host "  1. Edit .env file and add your API keys"
    Write-Host "  2. Start Qdrant: docker run -p 6333:6333 -p 6334:6334 -v `$(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant"
    Write-Host "  3. Add documents to data/raw/ directory"
    Write-Host "  4. Run ingestion: .\\scripts\\run.ps1 ingest"
    Write-Host "  5. Start API server: .\\scripts\\run.ps1 api"
}

function Start-Ingestion {
    Write-Info "Starting document ingestion..."
    
    Enable-VirtualEnv
    
    # Check if data/raw exists and has files
    $dataRawDir = Join-Path $ProjectRoot "data\\raw"
    if (-not (Test-Path $dataRawDir)) {
        Write-Error "data/raw directory not found. Please create it and add your documents."
        exit 1
    }
    
    # Count files in data/raw
    $supportedExtensions = @("*.pdf", "*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp")
    $files = Get-ChildItem -Path $dataRawDir -Include $supportedExtensions -Recurse
    $fileCount = $files.Count
    
    if ($fileCount -eq 0) {
        Write-Error "No supported files found in data/raw directory."
        Write-Info "Supported formats: PDF, JPG, JPEG, PNG, BMP, TIFF, WEBP"
        exit 1
    }
    
    Write-Info "Found $fileCount files to process"
    
    # Check if .env file exists
    if (-not (Test-Path $EnvFile)) {
        Write-Error ".env file not found. Please run '.\\scripts\\run.ps1 install' first."
        exit 1
    }
    
    # Run ingestion
    Set-Location $ProjectRoot
    python -m manager.pipelines.ingestion $dataRawDir --config=$ConfigFile --recursive --validate
    
    Write-Success "Document ingestion completed!"
}

function Start-API {
    Write-Info "Starting API server..."
    
    Enable-VirtualEnv
    
    # Check if .env file exists
    if (-not (Test-Path $EnvFile)) {
        Write-Error ".env file not found. Please run '.\\scripts\\run.ps1 install' first."
        exit 1
    }
    
    # Start API server
    Set-Location $ProjectRoot
    python -m manager.api.main --config=$ConfigFile
}

function Start-UI {
    Write-Info "Starting Streamlit UI..."
    
    Enable-VirtualEnv
    
    # Check if streamlit app exists
    $uiAppPath = Join-Path $ProjectRoot "ui\\app.py"
    if (-not (Test-Path $uiAppPath)) {
        Write-Warning "Streamlit UI not implemented yet."
        Write-Info "You can access the API documentation at: http://localhost:8000/docs"
        exit 1
    }
    
    # Start Streamlit app
    Set-Location $ProjectRoot
    streamlit run ui\\app.py
}

function Start-Tests {
    Write-Info "Running tests..."
    
    Enable-VirtualEnv
    
    # Check if tests directory exists
    $testsDir = Join-Path $ProjectRoot "tests"
    if (-not (Test-Path $testsDir)) {
        Write-Warning "Tests directory not found. Creating basic test..."
        
        # Create a basic test
        New-Item -ItemType Directory -Force -Path $testsDir | Out-Null
        
        $testContent = @"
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
"@
        
        $testBasicPath = Join-Path $testsDir "test_basic.py"
        Set-Content -Path $testBasicPath -Value $testContent
    }
    
    # Run tests
    Set-Location $ProjectRoot
    python -m pytest tests\\ -v
}

function Clear-System {
    Write-Info "Cleaning up..."
    
    # Remove __pycache__ directories
    Get-ChildItem -Path $ProjectRoot -Recurse -Directory -Name "__pycache__" | ForEach-Object {
        $fullPath = Join-Path $ProjectRoot $_
        Remove-Item -Path $fullPath -Recurse -Force -ErrorAction SilentlyContinue
    }
    
    # Remove .pyc files
    Get-ChildItem -Path $ProjectRoot -Recurse -File -Name "*.pyc" | ForEach-Object {
        $fullPath = Join-Path $ProjectRoot $_
        Remove-Item -Path $fullPath -Force -ErrorAction SilentlyContinue
    }
    
    # Remove .env file (ask for confirmation)
    if (Test-Path $EnvFile) {
        $response = Read-Host "Remove .env file? (y/N)"
        if ($response -eq "y" -or $response -eq "Y") {
            Remove-Item $EnvFile
            Write-Info "Removed .env file"
        }
    }
    
    Write-Success "Cleanup completed!"
}

function Get-SystemStatus {
    Write-Info "System Status Check"
    Write-Host "===================="
    
    # Check Python
    try {
        $pythonCmd = Test-Python
        $version = & $pythonCmd --version
        Write-Host "Python: $version" -ForegroundColor Green
    }
    catch {
        Write-Host "Python: ✗ Not found" -ForegroundColor Red
    }
    
    # Check virtual environment
    if (Test-Path $VenvDir) {
        Write-Host "Virtual Environment: ✓ Found" -ForegroundColor Green
    }
    else {
        Write-Host "Virtual Environment: ✗ Not found" -ForegroundColor Red
    }
    
    # Check .env file
    if (Test-Path $EnvFile) {
        Write-Host "Environment file: ✓ Found" -ForegroundColor Green
    }
    else {
        Write-Host "Environment file: ✗ Not found" -ForegroundColor Red
    }
    
    # Check config file
    if (Test-Path $ConfigFile) {
        Write-Host "Config file: ✓ Found" -ForegroundColor Green
    }
    else {
        Write-Host "Config file: ✗ Not found" -ForegroundColor Red
    }
    
    # Check data directory
    $dataRawDir = Join-Path $ProjectRoot "data\\raw"
    if (Test-Path $dataRawDir) {
        $supportedExtensions = @("*.pdf", "*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp")
        $files = Get-ChildItem -Path $dataRawDir -Include $supportedExtensions -Recurse
        $fileCount = $files.Count
        Write-Host "Documents in data/raw: $fileCount files" -ForegroundColor Green
    }
    else {
        Write-Host "Data directory: ✗ Not found" -ForegroundColor Red
    }
    
    # Check if Qdrant is running
    try {
        $response = Invoke-WebRequest -Uri "http://localhost:6333/collections" -UseBasicParsing -TimeoutSec 5
        Write-Host "Qdrant server: ✓ Running on port 6333" -ForegroundColor Green
    }
    catch {
        Write-Host "Qdrant server: ✗ Not accessible on port 6333" -ForegroundColor Red
    }
    
    # Check API server
    try {
        $response = Invoke-WebRequest -Uri "http://localhost:8000/health" -UseBasicParsing -TimeoutSec 5
        Write-Host "API server: ✓ Running on port 8000" -ForegroundColor Green
    }
    catch {
        Write-Host "API server: ✗ Not accessible on port 8000" -ForegroundColor Red
    }
}

function Show-Help {
    $helpText = @"
Intelligent Documents Q&A - Windows PowerShell Script

Usage: .\\scripts\\run.ps1 -Command <command> [options]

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
  .\\scripts\\run.ps1 -Command install        # Install the system
  .\\scripts\\run.ps1 -Command ingest         # Process documents in data/raw/
  .\\scripts\\run.ps1 -Command api            # Start API server on http://localhost:8000
  .\\scripts\\run.ps1 -Command status         # Check system status

Prerequisites:
  - Python 3.9 or higher
  - Docker Desktop (for Qdrant)
  - Internet connection (for downloading models)

For more information, see README.md
"@
    Write-Host $helpText
}

# Main script logic
switch ($Command) {
    "install" { Install-System }
    "ingest" { Start-Ingestion }
    "api" { Start-API }
    "ui" { Start-UI }
    "test" { Start-Tests }
    "clean" { Clear-System }
    "status" { Get-SystemStatus }
    "help" { Show-Help }
    default { 
        Write-Error "Unknown command: $Command"
        Show-Help
        exit 1
    }
}