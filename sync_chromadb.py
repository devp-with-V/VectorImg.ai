import os
import pickle
import logging
import chromadb
from dotenv import load_dotenv
import db_manager
from ingest import EmbeddingCache, load_config

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def sync_db():
    load_dotenv()
    db_path, _ = load_config()
    chroma_dir = os.getenv("CHROMA_DB_DIR", "./chroma_db")
    
    # Initialize SQLite connections
    if not os.path.exists(db_path):
        logger.error(f"SQLite database not found at {db_path}. Please run ingestion first.")
        return
        
    conn = db_manager.get_db_connection(db_path)
    embed_cache = EmbeddingCache(conn)
    
    # Retrieve all photos from SQLite
    photos = db_manager.get_all_photos(db_path)
    if not photos:
        logger.info("No photos found in SQLite cache to synchronize.")
        conn.close()
        return
        
    logger.info(f"Connecting to ChromaDB at '{chroma_dir}'...")
    chroma_client = chromadb.PersistentClient(path=chroma_dir)
    collection = chroma_client.get_or_create_collection(name="photo_scenes")
    
    # Batch lists for upserting
    ids = []
    embeddings = []
    metadatas = []
    
    logger.info("Fetching embeddings and preparing metadata for ChromaDB...")
    for p in photos:
        photo_id = p["id"]
        embedding = embed_cache.get_embedding(photo_id)
        
        if not embedding:
            logger.warning(f"Embedding not found in cache for photo: {p['file_name']} (ID: {photo_id}). Skipping.")
            continue
            
        # Parse year and month for temporal range queries
        year = None
        month = None
        if p["date_taken"]:
            try:
                # Expecting 'YYYY-MM-DD HH:MM:SS' or similar
                dt_str = p["date_taken"].split(" ")[0]
                parts = dt_str.split("-")
                if len(parts) >= 1 and parts[0].isdigit():
                    year = int(parts[0])
                if len(parts) >= 2 and parts[1].isdigit():
                    month = int(parts[1])
            except Exception:
                pass
                
        # Build ChromaDB metadata dictionary
        # Values must be strings, integers, floats, or booleans
        meta = {
            "path": p["file_path"] or "",
            "date": p["date_taken"] or "",
            "faces": p["faces"] or "",
            "mood": p["mood"] or "neutral",
            "event_tag": p["event_tag"] or ""
        }
        
        if year is not None:
            meta["year"] = year
        if month is not None:
            meta["month"] = month
            
        ids.append(photo_id)
        embeddings.append(embedding)
        metadatas.append(meta)
        
    if not ids:
        logger.info("No new embeddings to synchronize to ChromaDB.")
        conn.close()
        return
        
    # ChromaDB add/upsert in batches
    batch_size = 200
    total = len(ids)
    logger.info(f"Upserting {total} records into ChromaDB 'photo_scenes' collection...")
    
    for i in range(0, total, batch_size):
        b_ids = ids[i:i+batch_size]
        b_embeddings = embeddings[i:i+batch_size]
        b_metadatas = metadatas[i:i+batch_size]
        
        collection.upsert(
            ids=b_ids,
            embeddings=b_embeddings,
            metadatas=b_metadatas
        )
        logger.info(f"  Synchronized batch {i // batch_size + 1}/{(total - 1) // batch_size + 1} ({len(b_ids)} items)")
        
    conn.close()
    logger.info("ChromaDB synchronization complete.")

if __name__ == "__main__":
    sync_db()
