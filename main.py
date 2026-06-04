import os
import threading
import logging
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn
from dotenv import load_dotenv

# Import database and search libraries
import db_manager

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Vector Image Chat API")

# Mount static folder for serving HTML/CSS/JS frontend
# We will create the static directory next
app.mount("/static", StaticFiles(directory="static"), name="static")

# Thread-safe global status for indexing progress
indexing_status = {
    "status": "idle",  # "idle", "running", "completed", "failed"
    "progress": 0.0,
    "message": "No active task.",
    "processed_count": 0,
    "error": None
}
status_lock = threading.Lock()
search_engine = None

def get_search_engine():
    global search_engine
    if search_engine is None:
        try:
            from search import PhotoSearchEngine
            search_engine = PhotoSearchEngine()
        except Exception as e:
            logger.error(f"Failed to load search engine: {e}")
            raise e
    return search_engine

# Request payload models
class IndexRequest(BaseModel):
    folder_path: str

class SearchRequest(BaseModel):
    query_text: str
    limit: int = 4

@app.get("/")
def read_root():
    # Redirect root to our index.html
    return FileResponse("static/index.html")

@app.post("/api/select-folder")
def select_folder():
    """
    Triggers Tkinter filedialog to pick folder and returns directory path.
    """
    import tkinter as tk
    from tkinter import filedialog
    
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        folder_path = filedialog.askdirectory(master=root)
        root.destroy()
        return {"folder_path": folder_path if folder_path else None}
    except Exception as e:
        logger.error(f"Folder selection error: {e}")
        return {"error": str(e)}

def bg_indexing_worker(folder_path: str):
    """
    Background worker running the indexing pipeline with progress tracking.
    """
    global indexing_status, search_engine
    
    def progress_cb(val, text):
        with status_lock:
            indexing_status["progress"] = val
            indexing_status["message"] = text

    try:
        import ingest
        import importlib
        importlib.reload(ingest) # Ensure fresh load from disk
        
        logger.info(f"Starting background indexing for: {folder_path}")
        processed = ingest.run_ingestion(
            custom_library_paths=[folder_path],
            progress_callback=progress_cb
        )
        
        # Reset Search Engine to load updated SQLite records
        if search_engine:
            search_engine.close()
        search_engine = None
        get_search_engine()
        
        with status_lock:
            indexing_status["status"] = "completed"
            indexing_status["progress"] = 1.0
            indexing_status["message"] = f"Finished! {processed} photos indexed successfully."
            indexing_status["processed_count"] = processed
            
    except Exception as e:
        logger.error(f"Background indexing task failed: {e}")
        with status_lock:
            indexing_status["status"] = "failed"
            indexing_status["progress"] = 0.0
            indexing_status["message"] = f"Indexing failed: {str(e)}"
            indexing_status["error"] = str(e)

@app.post("/api/index")
def index_folder(req: IndexRequest, background_tasks: BackgroundTasks):
    """
    Spawns background task to index the specified folder.
    """
    global indexing_status
    
    if not os.path.exists(req.folder_path):
        raise HTTPException(status_code=400, detail="Folder directory does not exist on your computer.")
        
    with status_lock:
        if indexing_status["status"] == "running":
            return {"status": "running", "message": "An indexing task is already running."}
            
        indexing_status["status"] = "running"
        indexing_status["progress"] = 0.0
        indexing_status["message"] = "Initializing ingestion pipeline..."
        indexing_status["processed_count"] = 0
        indexing_status["error"] = None

    background_tasks.add_task(bg_indexing_worker, req.folder_path)
    return {"status": "started", "message": "Background indexing task started."}

@app.get("/api/index-status")
def get_index_status():
    """
    Polls the current indexing worker progress.
    """
    with status_lock:
        return indexing_status

@app.post("/api/search")
def search_photos(req: SearchRequest):
    """
    Queries CLIP text vectors in ChromaDB, returning similar photos.
    """
    try:
        engine = get_search_engine()
        results = engine.search(req.query_text, limit=req.limit)
        return {"results": results}
    except Exception as e:
        logger.error(f"Search API error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/status")
def get_db_status():
    """
    Returns general stats of the index library.
    """
    load_dotenv()
    db_path = os.getenv("DB_PATH", "photo_cache.db")
    total_photos = 0
    total_embeddings = 0
    
    if os.path.exists(db_path):
        try:
            conn = db_manager.get_db_connection(db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM photos")
            total_photos = cursor.fetchone()[0]
            cursor.execute("SELECT COUNT(*) FROM photos WHERE embedding_cached = 1")
            total_embeddings = cursor.fetchone()[0]
            conn.close()
        except Exception:
            pass
            
    # List collections dynamically from SQLite folders
    collections = []
    if os.path.exists(db_path):
        try:
            conn = db_manager.get_db_connection(db_path)
            cursor = conn.cursor()
            # Group by folder path to list active directories
            cursor.execute("SELECT file_path FROM photos")
            paths = [row[0] for row in cursor.fetchall()]
            conn.close()
            
            # Group paths by parent directory
            parents = set()
            for p in paths:
                parents.add(os.path.dirname(p))
                
            for idx, parent in enumerate(parents):
                count = sum(1 for p in paths if os.path.dirname(p) == parent)
                collections.append({
                    "name": os.path.basename(parent) or parent,
                    "path": parent,
                    "count": count
                })
        except Exception:
            pass
            
    return {
        "total_photos": total_photos,
        "total_embeddings": total_embeddings,
        "collections": collections
    }

@app.get("/api/image")
def stream_image(path: str, download: bool = False):
    """
    Securely streams local photo files to bypass browser sandbox restrictions.
    """
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Photo file not found.")
    if download:
        import os
        filename = os.path.basename(path)
        return FileResponse(path, filename=filename)
    return FileResponse(path)

if __name__ == "__main__":
    # Start web server at http://localhost:8000
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
