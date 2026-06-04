import os
import shutil
import db_manager
from test_pipeline import create_test_image

def run_test():
    test_dir = "./test_photos_p3"
    os.makedirs(test_dir, exist_ok=True)
    
    # 1. Create a group of images to form an event cluster
    # 3 photos taken within minutes of each other (same event)
    create_test_image(
        os.path.join(test_dir, "fest1.jpg"), 
        color=(200, 100, 50),
        exif_date="2023:10:14 10:00:00"
    )
    create_test_image(
        os.path.join(test_dir, "fest2.jpg"), 
        color=(205, 105, 55),
        exif_date="2023:10:14 10:05:00"
    )
    create_test_image(
        os.path.join(test_dir, "fest3.jpg"), 
        color=(198, 98, 48),
        exif_date="2023:10:14 10:10:00"
    )
    
    # A single isolated photo taken months later (separate event)
    create_test_image(
        os.path.join(test_dir, "office.jpg"), 
        color=(100, 100, 100),
        exif_date="2024:02:15 14:00:00"
    )
    
    # Set environment configs for test
    os.environ["DB_PATH"] = "test_search_cache.db"
    os.environ["PHOTO_LIBRARY_PATHS"] = test_dir
    os.environ["CHROMA_DB_DIR"] = "./test_chroma_db"
    
    # Cleanup previous runs
    if os.path.exists("test_search_cache.db"):
        os.remove("test_search_cache.db")
    if os.path.exists("./test_chroma_db"):
        shutil.rmtree("./test_chroma_db")
        
    print("\n--- Step 1: Running Ingestion (Ingest + SQLite Cache) ---\n")
    import ingest
    ingest.run_ingestion()
    
    print("\n--- Step 2: Synchronizing ChromaDB ---\n")
    import sync_chromadb
    sync_chromadb.sync_db()
    
    print("\n--- Step 3: Instantiating Search Engine & Running Queries ---\n")
    from search import PhotoSearchEngine
    engine = PhotoSearchEngine()
    
    # Query 1: Semantic Search for "festive orange crowd celebration"
    print("\nSemantic Query: 'orange festive'")
    results = engine.search(query_text="orange festive", limit=5)
    print(f"Returned {len(results)} results:")
    for r in results:
        print(f"  File: {r['file_name']} (Distance: {r['distance']:.4f})")
        
    # Query 2: Pure Metadata Search (No text query) for dates
    print("\nMetadata Query: photos after 2024-01-01")
    results = engine.search(date_from="2024-01-01 00:00:00", limit=5)
    print(f"Returned {len(results)} results:")
    for r in results:
        print(f"  File: {r['file_name']} (Date: {r['date_taken']})")
        
    # Query 3: Running Chronological Event Clustering
    print("\n--- Step 4: Testing Event Clustering ---\n")
    engine.run_event_clustering(time_threshold_hours=1, similarity_threshold=0.8)
    
    # Close connection
    engine.close()
    
    # Re-sync to ChromaDB to verify metadata (event_tag) updates are synced
    print("\nRe-syncing ChromaDB with updated event tags...")
    sync_chromadb.sync_db()
    
    # Verify events in SQLite
    print("\nChecking event tags in SQLite:")
    conn = db_manager.get_db_connection("test_search_cache.db")
    cursor = conn.cursor()
    cursor.execute("SELECT file_name, event_tag FROM photos ORDER BY date_taken ASC")
    for row in cursor.fetchall():
        print(f"  File: {row[0]} -> Tag: '{row[1]}'")
    conn.close()
    
    # Clean up test directories
    try:
        shutil.rmtree(test_dir)
    except Exception as e:
        print(f"Cleanup warning: could not remove {test_dir}: {e}")
        
    if os.path.exists("test_search_cache.db"):
        try:
            os.remove("test_search_cache.db")
        except Exception as e:
            print(f"Cleanup warning: could not remove test_search_cache.db: {e}")
            
    if os.path.exists("./test_chroma_db"):
        try:
            shutil.rmtree("./test_chroma_db")
        except Exception as e:
            print(f"Cleanup warning: could not remove test_chroma_db: {e}")
            
    print("\nPhase 3 Verification Complete. Cleanup completed.")

if __name__ == "__main__":
    run_test()
