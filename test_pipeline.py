import os
import sqlite3
import shutil
import numpy as np
from PIL import Image
import piexif
from pillow_heif import register_heif_opener
import db_manager

register_heif_opener()

def create_test_image(file_path, color=(255, 0, 0), exif_date=None, gps_coords=None):
    """
    Creates a simple image file with optional EXIF data.
    """
    # Create a simple solid color image
    img = Image.new("RGB", (224, 224), color=color)
    
    exif_bytes = None
    if exif_date or gps_coords:
        zeroth_ifd = {}
        exif_ifd = {}
        gps_ifd = {}
        
        if exif_date:
            # Exif date format is YYYY:MM:DD HH:MM:SS
            exif_ifd[piexif.ExifIFD.DateTimeOriginal] = exif_date.encode('utf-8')
            zeroth_ifd[piexif.ImageIFD.DateTime] = exif_date.encode('utf-8')
            
        if gps_coords:
            lat, lon = gps_coords
            
            # Decimal to DMS rational
            def to_dms(val):
                abs_val = abs(val)
                d = int(abs_val)
                m = int((abs_val - d) * 60)
                s = int(((abs_val - d) * 60 - m) * 60 * 100)
                return ((d, 1), (m, 1), (s, 100))
                
            gps_ifd[piexif.GPSIFD.GPSLatitudeRef] = b'N' if lat >= 0 else b'S'
            gps_ifd[piexif.GPSIFD.GPSLatitude] = to_dms(lat)
            gps_ifd[piexif.GPSIFD.GPSLongitudeRef] = b'E' if lon >= 0 else b'W'
            gps_ifd[piexif.GPSIFD.GPSLongitude] = to_dms(lon)
            
        exif_dict = {"0th": zeroth_ifd, "Exif": exif_ifd, "GPS": gps_ifd}
        exif_bytes = piexif.dump(exif_dict)
        
    img.save(file_path, "JPEG", exif=exif_bytes)
    print(f"Created test image: {file_path}")

def run_test():
    test_dir = "./test_photos"
    os.makedirs(test_dir, exist_ok=True)
    
    # 1. Create a couple of test images with explicit EXIF data
    create_test_image(
        os.path.join(test_dir, "red_beach.jpg"), 
        color=(255, 0, 0),
        exif_date="2023:10:14 15:30:00",
        gps_coords=(12.9716, 77.5946) # Bangalore GPS
    )
    create_test_image(
        os.path.join(test_dir, "blue_sky.jpg"), 
        color=(0, 0, 255),
        exif_date="2024:05:01 12:00:00"
    )
    
    # Set environment variables for test execution
    os.environ["DB_PATH"] = "test_photo_cache.db"
    os.environ["PHOTO_LIBRARY_PATHS"] = test_dir
    
    # Delete old test DB if exists
    if os.path.exists("test_photo_cache.db"):
        os.remove("test_photo_cache.db")
        
    # 2. Run ingestion
    print("\n--- Running Ingestion ---\n")
    import ingest
    ingest.run_ingestion()
    
    # 3. Verify SQLite DB Contents
    print("\n--- Verifying SQLite DB Contents ---\n")
    conn = db_manager.get_db_connection("test_photo_cache.db")
    cursor = conn.cursor()
    
    cursor.execute("SELECT * FROM photos")
    photos = cursor.fetchall()
    
    print(f"Total photos in DB: {len(photos)}")
    for photo in photos:
        p = dict(photo)
        print(f"\nFile: {p['file_name']}")
        print(f"  Path: {p['file_path']}")
        print(f"  ID (MD5): {p['id']}")
        print(f"  Date Taken: {p['date_taken']} (source: {p['date_source']})")
        print(f"  GPS: Lat={p['latitude']}, Lon={p['longitude']}")
        print(f"  Embedding Cached: {p['embedding_cached']}")
        
    cursor.execute("SELECT photo_id, length(clip_embedding) FROM embeddings")
    embeddings = cursor.fetchall()
    print(f"\nTotal embeddings stored: {len(embeddings)}")
    for emb in embeddings:
        print(f"  Photo ID: {emb[0]}, Embedding blob length: {emb[1]} bytes")
        
    conn.close()
    
    # Clean up test files
    shutil.rmtree(test_dir)
    if os.path.exists("test_photo_cache.db"):
        os.remove("test_photo_cache.db")
    print("\nCleanup completed.")

if __name__ == "__main__":
    run_test()
