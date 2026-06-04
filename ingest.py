import os
import hashlib
import sqlite3
import pickle
import logging
import torch
import open_clip
from PIL import Image
from pillow_heif import register_heif_opener
from tqdm import tqdm
from dotenv import load_dotenv
from transformers import BlipProcessor, BlipForConditionalGeneration
import chromadb

# Register HEIC opener for PIL
register_heif_opener()

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Import DB functions
import db_manager

# Supported extensions
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic"}

def load_config():
    """
    Loads config from environment variables.
    """
    load_dotenv()
    db_path = os.getenv("DB_PATH", "photo_cache.db")
    chroma_dir = os.getenv("CHROMA_DB_DIR", "chroma_db")
    library_paths_str = os.getenv("PHOTO_LIBRARY_PATHS", "./photos")
    library_paths = [p.strip() for p in library_paths_str.split(",") if p.strip()]
    return db_path, library_paths, chroma_dir

def compute_md5(file_path):
    """
    Computes MD5 hash of the file content in chunks.
    """
    hasher = hashlib.md5()
    try:
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    except Exception as e:
        logger.error(f"Error computing MD5 for {file_path}: {e}")
        return None

def scan_directories(library_paths):
    discovered_files = []
    for root_path in library_paths:
        logger.info(f"Scanning directory: {root_path}")
        if not os.path.exists(root_path):
            logger.warning(f"Path does not exist: {root_path}")
            continue
            
        for root, dirs, files in os.walk(root_path):
            for file in files:
                _, ext = os.path.splitext(file)
                if ext.lower() in SUPPORTED_EXTENSIONS:
                    full_path = os.path.abspath(os.path.join(root, file))
                    discovered_files.append(full_path)
                    
    logger.info(f"Discovered {len(discovered_files)} images total.")
    return discovered_files

def run_ingestion(custom_library_paths=None, progress_callback=None):
    """
    Runs the ingestion pipeline:
    1. Scan directories.
    2. Check for new/modified images.
    3. Generate descriptions using local BLIP model.
    4. Generate vector embeddings of description using OpenCLIP.
    5. Save metadata in SQLite and indexes in ChromaDB.
    """
    import importlib
    importlib.reload(db_manager)
    
    db_path, env_paths, chroma_dir = load_config()
    library_paths = custom_library_paths if custom_library_paths else env_paths
    
    # Initialize Databases
    db_manager.initialize_db(db_path)
    chroma_client = chromadb.PersistentClient(path=chroma_dir)
    # Cosine distance is used as the distance metric (1 - cosine_similarity)
    # ChromaDB default metric is l2, but cosine is optimal for text embeddings
    collection = chroma_client.get_or_create_collection(
        name="photo_scenes", 
        metadata={"hnsw:space": "cosine"}
    )
    
    # 1. Scan Directories
    discovered_files = scan_directories(library_paths)
    if not discovered_files:
        logger.info("No files found.")
        if progress_callback:
            progress_callback(1.0, "No files found to process.")
        return 0

    # 2. Check for changes
    to_process = []
    for file_path in discovered_files:
        try:
            stat_info = os.stat(file_path)
            file_size = stat_info.st_size
            mtime = stat_info.st_mtime
            file_name = os.path.basename(file_path)
        except Exception as e:
            logger.warning(f"Skipping inaccessible file {file_path}: {e}")
            continue

        db_photo = db_manager.get_photo_by_path(db_path, file_path)
        
        needs_processing = True
        photo_id = None
        if db_photo:
            photo_id = db_photo["id"]
            if (db_photo["file_size"] == file_size and 
                abs(db_photo["modified_time"] - mtime) < 0.01 and
                db_photo["embedding_cached"] == 1 and
                db_photo["caption"]):
                needs_processing = False
        
        if needs_processing:
            to_process.append({
                "path": file_path,
                "name": file_name,
                "size": file_size,
                "mtime": mtime,
                "id": photo_id
            })

    total_need_processing = len(to_process)
    logger.info(f"{len(discovered_files) - total_need_processing} photos already indexed.")
    logger.info(f"{total_need_processing} photos need captioning & embedding.")
    
    if not to_process:
        logger.info("Ingestion completed: library is up to date.")
        if progress_callback:
            progress_callback(1.0, "Library is already up to date.")
        return 0

    # 3. Load Models
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    if progress_callback:
        progress_callback(0.05, "Loading local BLIP captioning model (Salesforce)...")
        
    logger.info("Loading Salesforce/blip-image-captioning-base...")
    blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
    
    if progress_callback:
        progress_callback(0.15, "Loading local OpenCLIP embedding model (ViT-B-32)...")
        
    logger.info("Loading CLIP model (openai/clip-vit-b-32)...")
    clip_model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
    clip_model = clip_model.to(device)
    clip_model.eval()

    logger.info("Starting ingestion processing...")
    for idx, item in enumerate(to_process):
        file_path = item["path"]
        file_name = item["name"]
        
        if progress_callback:
            progress_val = 0.20 + (idx / total_need_processing) * 0.80
            progress_callback(progress_val, f"Processing {idx+1}/{total_need_processing}: {file_name}")
            
        # Compute photo content MD5 hash if not already resolved
        photo_id = item["id"]
        if not photo_id:
            photo_id = compute_md5(file_path)
            if not photo_id:
                continue
                
        # 3.1 Generate Caption using BLIP model
        caption = ""
        try:
            img = Image.open(file_path).convert("RGB")
            inputs = blip_processor(img, return_tensors="pt").to(device)
            with torch.no_grad():
                out = blip_model.generate(**inputs)
            caption = blip_processor.decode(out[0], skip_special_tokens=True)
            logger.info(f"  File: {file_name} -> Caption: '{caption}'")
        except Exception as e:
            logger.error(f"Failed to generate caption for {file_path}: {e}")
            continue

        # 3.2 Update base SQLite metadata
        db_manager.add_or_update_photo(
            db_path=db_path,
            photo_id=photo_id,
            file_path=file_path,
            file_name=file_name,
            caption=caption,
            file_size=item["size"],
            modified_time=item["mtime"],
            embedding_cached=0
        )
        
        # 3.3 Vectorize caption text using CLIP and add to ChromaDB
        try:
            tokens = open_clip.tokenize([caption]).to(device)
            with torch.no_grad():
                text_features = clip_model.encode_text(tokens)
                text_features /= text_features.norm(dim=-1, keepdim=True)
                embedding_list = text_features.cpu().numpy()[0].tolist()
            
            # Upsert into ChromaDB HNSW space
            collection.upsert(
                ids=[photo_id],
                embeddings=[embedding_list],
                metadatas=[{
                    "path": file_path,
                    "caption": caption,
                    "file_name": file_name
                }]
            )
            
            # Mark cached
            db_manager.mark_embedding_cached(db_path, photo_id, True)
        except Exception as e:
            logger.error(f"Failed to generate embedding / sync ChromaDB for {file_path}: {e}")
            db_manager.mark_embedding_cached(db_path, photo_id, False)

    if progress_callback:
        progress_callback(1.0, f"Indexing complete! Processed {total_need_processing} photos.")
        
    logger.info("Ingestion complete.")
    return total_need_processing

if __name__ == "__main__":
    run_ingestion()
