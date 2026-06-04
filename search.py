import os
import sqlite3
import logging
import numpy as np
import torch
import open_clip
import chromadb
from dotenv import load_dotenv

import db_manager
from ingest import load_config

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class PhotoSearchEngine:
    def __init__(self):
        load_dotenv()
        self.db_path, _, self.chroma_dir = load_config()
        
        # 1. Connect to SQLite
        import importlib
        importlib.reload(db_manager)
        self.conn = db_manager.get_db_connection(self.db_path)
        
        # 2. Connect to ChromaDB
        logger.info(f"Connecting to ChromaDB at '{self.chroma_dir}'...")
        self.chroma_client = chromadb.PersistentClient(path=self.chroma_dir)
        self.collection = self.chroma_client.get_or_create_collection(
            name="photo_scenes", 
            metadata={"hnsw:space": "cosine"}
        )
        
        # 3. Load OpenCLIP model
        logger.info("Loading CLIP model for text encoding...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
        self.model = self.model.to(self.device)
        self.model.eval()
        logger.info("CLIP text encoder loaded.")

    def embed_text(self, text):
        """
        Generates a normalized 512-dimensional CLIP text embedding.
        """
        tokens = open_clip.tokenize([text]).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            return text_features.cpu().numpy()[0].tolist()

    def search(self, query_text, limit=3):
        """
        Queries ChromaDB using local CLIP query embeddings and returns
        ranked image matches, distances, and similarity percentages.
        """
        if not query_text:
            return []
            
        logger.info(f"Performing CLIP vector search for: '{query_text}'...")
        query_vector = self.embed_text(query_text)
        
        # Query ChromaDB HNSW space
        chroma_results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=limit
        )
        
        if not chroma_results or not chroma_results["ids"] or not chroma_results["ids"][0]:
            logger.info("No matching photos found in ChromaDB.")
            return []
            
        results = []
        for i in range(len(chroma_results["ids"][0])):
            photo_id = chroma_results["ids"][0][i]
            meta = chroma_results["metadatas"][0][i]
            distance = chroma_results["distances"][0][i]
            
            # Distance in Cosine Space is 1 - Cosine Similarity
            # We map this to a human-readable similarity percentage
            similarity_pct = max(0.0, min(100.0, (1.0 - distance) * 100.0))
            
            results.append({
                "id": photo_id,
                "file_path": meta["path"],
                "file_name": os.path.basename(meta["path"]),
                "caption": meta["caption"],
                "distance": distance,
                "similarity_pct": similarity_pct,
                "available": os.path.exists(meta["path"])
            })
            
        return results

    def close(self):
        self.conn.close()
