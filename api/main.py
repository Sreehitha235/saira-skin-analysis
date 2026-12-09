"""
SAIRA — FastAPI Backend
=======================
Exposes the SAIRA pipeline as a RESTful API.
Accepts image uploads and user profiles, returning structured JSON 
with the model's analysis, safety warnings, and the AM/PM routine.

Part of the SAIRA system (Phase 8).
"""

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Any

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import sys
# Add project root to path so we can import src modules
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.pipeline import SAIRAPipeline

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="SAIRA API",
    description="Skin Analysis & Intelligent Recommendation Agent API",
    version="1.0.0"
)

# Allow CORS for the Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify the Streamlit app URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance (loaded on startup)
pipeline: SAIRAPipeline = None

@app.on_event("startup")
async def startup_event():
    """Load the heavy SAIRA pipeline when the server starts."""
    global pipeline
    logger.info("Starting SAIRA API server...")
    try:
        pipeline = SAIRAPipeline()
        logger.info("SAIRA Pipeline successfully loaded into memory.")
    except Exception as e:
        logger.error(f"Failed to load SAIRA Pipeline: {e}")
        # In a real scenario we might sys.exit(1), but for dev we let it run
        # so we can see the errors when hitting the endpoint

@app.get("/")
async def root():
    return {"message": "Welcome to the SAIRA API. Endpoint is /analyze."}

@app.get("/health")
async def health_check():
    status = "healthy" if pipeline is not None else "degraded (pipeline not loaded)"
    return {"status": status, "model_loaded": pipeline is not None}

def cleanup_temp_file(path: Path):
    """Background task to remove temporary image files after processing."""
    try:
        if path.exists():
            path.unlink()
    except Exception as e:
        logger.error(f"Failed to delete temp file {path}: {e}")

@app.post("/analyze")
async def analyze_skin(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    skin_type: str = Form("normal")
) -> Dict[str, Any]:
    """
    Main endpoint for skin analysis.
    
    Args:
        image: The user's uploaded selfie (jpg/png).
        skin_type: The user's self-reported skin type (e.g. 'oily', 'sensitive').
        
    Returns:
        JSON response containing the skin profile, warnings, and recommended routines.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="SAIRA Pipeline is currently unavailable or loading.")
        
    # Validate image format
    if not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    # Save uploaded file temporarily
    try:
        # Create a temp file with the correct extension
        suffix = Path(image.filename).suffix
        if not suffix:
            suffix = ".jpg"
            
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_path = Path(temp_file.name)
        
        with temp_file as buffer:
            shutil.copyfileobj(image.file, buffer)
            
    except Exception as e:
        logger.error(f"Error saving uploaded file: {e}")
        raise HTTPException(status_code=500, detail="Failed to process uploaded image.")
        
    # Schedule cleanup
    background_tasks.add_task(cleanup_temp_file, temp_path)

    # Run the pipeline
    try:
        logger.info(f"Processing analysis request for skin_type={skin_type}")
        result = pipeline.run(temp_path, skin_type)
        
        if result["status"] == "error":
            raise HTTPException(status_code=400, detail=result["message"])
            
        return result
        
    except Exception as e:
        logger.error(f"Pipeline execution error: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred during analysis: {str(e)}")

# ─── Entry Point for running via Python ───
if __name__ == "__main__":
    import uvicorn
    # If run directly, start the uvicorn server
    # Run with: python api/main.py
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
