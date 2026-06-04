import os
import shutil
import db_manager
from test_pipeline import create_test_image

def run_test():
    test_dir = "./test_photos_caption"
    os.makedirs(test_dir, exist_ok=True)
    
    # 1. Create a couple of colored mock photos
    # Let's make one red, one blue
    create_test_image(
        os.path.join(test_dir, "red_ball.jpg"), 
        color=(255, 0, 0),
        exif_date="2023:10:14 10:00:00"
    )
    create_test_image(
        os.path.join(test_dir, "blue_water.jpg"), 
        color=(0, 0, 255),
        exif_date="2024:02:15 14:00:00"
    )
    
    # Set configs for test
    os.environ["DB_PATH"] = "test_caption_cache.db"
    os.environ["PHOTO_LIBRARY_PATHS"] = test_dir
    os.environ["CHROMA_DB_DIR"] = "./test_caption_chroma"
    
    # Clean up previous runs
    if os.path.exists("test_caption_cache.db"):
        os.remove("test_caption_cache.db")
    if os.path.exists("./test_caption_chroma"):
        shutil.rmtree("./test_caption_chroma", ignore_errors=True)
        
    print("\n--- Step 1: Running Ingestion (BLIP Captioning + CLIP Embeddings) ---\n")
    import ingest
    ingest.run_ingestion()
    
    print("\n--- Step 2: Instantiating Search Engine & Testing Queries ---\n")
    from search import PhotoSearchEngine
    engine = PhotoSearchEngine()
    
    # Query 1: Search for red photo
    print("\nQuery: 'something red'")
    results = engine.search("something red", limit=2)
    print(f"Returned {len(results)} results:")
    for r in results:
        print(f"  File: {r['file_name']}")
        print(f"    AI Caption: '{r['caption']}'")
        print(f"    Similarity: {r['similarity_pct']:.2f}%")
        print(f"    Distance: {r['distance']:.4f}")
        
    # Query 2: Search for blue photo
    print("\nQuery: 'blue backdrop'")
    results = engine.search("blue backdrop", limit=2)
    print(f"Returned {len(results)} results:")
    for r in results:
        print(f"  File: {r['file_name']}")
        print(f"    AI Caption: '{r['caption']}'")
        print(f"    Similarity: {r['similarity_pct']:.2f}%")
        print(f"    Distance: {r['distance']:.4f}")
        
    # Close connections
    engine.close()
    
    # Clean up test directories
    try:
        shutil.rmtree(test_dir)
    except Exception as e:
        print(f"Cleanup warning: could not remove {test_dir}: {e}")
        
    if os.path.exists("test_caption_cache.db"):
        try:
            os.remove("test_caption_cache.db")
        except Exception as e:
            print(f"Cleanup warning: could not remove test_caption_cache.db: {e}")
            
    if os.path.exists("./test_caption_chroma"):
        try:
            shutil.rmtree("./test_caption_chroma")
        except Exception as e:
            print(f"Cleanup warning: could not remove test_caption_chroma: {e}")
            
    print("\nVerification Complete.")

if __name__ == "__main__":
    run_test()
