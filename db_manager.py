import sqlite3
import os
import logging

logger = logging.getLogger(__name__)

def get_db_connection(db_path):
    """
    Returns a connection to the SQLite database.
    Ensures directory existence.
    """
    db_dir = os.path.dirname(db_path)
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)
    
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def initialize_db(db_path):
    """
    Initializes the database schema for the simplified caption search.
    Drops existing photos table if the schema is outdated (missing 'caption' column).
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    
    # Check if table exists and matches simplified schema
    try:
        cursor.execute("SELECT caption FROM photos LIMIT 1")
    except sqlite3.OperationalError:
        # Table doesn't exist, or doesn't contain 'caption' column (outdated schema)
        logger.info("Outdated or missing photos schema detected. Dropping old tables to rebuild clean...")
        cursor.execute("DROP TABLE IF EXISTS photos")
        cursor.execute("DROP TABLE IF EXISTS embeddings")
    
    # Create photos table with simplified layout
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS photos (
            id TEXT PRIMARY KEY,
            file_path TEXT UNIQUE,
            file_name TEXT NOT NULL,
            caption TEXT,
            file_size INTEGER NOT NULL,
            modified_time REAL NOT NULL,
            embedding_cached INTEGER DEFAULT 0
        )
    """)
    
    # Indexes for performance
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_photos_file_path ON photos(file_path)")
    
    conn.commit()
    conn.close()
    logger.info(f"Simplified database initialized at {db_path}")

def add_or_update_photo(db_path, photo_id, file_path, file_name, caption, file_size, modified_time, embedding_cached=0):
    """
    Upserts a photo record.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT OR REPLACE INTO photos (
                id, file_path, file_name, caption, file_size, modified_time, embedding_cached
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (photo_id, file_path, file_name, caption, file_size, modified_time, embedding_cached))
        conn.commit()
    except Exception as e:
        logger.error(f"Error adding/updating photo {file_path}: {e}")
        conn.rollback()
        raise e
    finally:
        conn.close()

def get_photo_by_id(db_path, photo_id):
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM photos WHERE id = ?", (photo_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def get_photo_by_path(db_path, file_path):
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM photos WHERE file_path = ?", (file_path,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def mark_embedding_cached(db_path, photo_id, state=True):
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("UPDATE photos SET embedding_cached = ? WHERE id = ?", (1 if state else 0, photo_id))
        conn.commit()
    except Exception as e:
        logger.error(f"Error marking embedding cached for {photo_id}: {e}")
        conn.rollback()
    finally:
        conn.close()

def get_all_photos(db_path):
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM photos")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def remove_photo(db_path, photo_id):
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("DELETE FROM photos WHERE id = ?", (photo_id,))
        conn.commit()
    except Exception as e:
        logger.error(f"Error removing photo {photo_id}: {e}")
        conn.rollback()
    finally:
        conn.close()
