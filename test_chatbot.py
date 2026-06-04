import os
import db_manager
from chatbot import PhotoChatbot

def run_test():
    print("Testing PhotoChatbot initialization...")
    
    # Set environment configs for test
    os.environ["DB_PATH"] = "test_chatbot_cache.db"
    os.environ["PHOTO_LIBRARY_PATHS"] = "."
    os.environ["CHROMA_DB_DIR"] = "./test_chatbot_chroma"
    
    # Initialize SQLite database for Search Engine dependency
    db_manager.initialize_db("test_chatbot_cache.db")
    
    # Initialize Chatbot (will print warning about missing API key if not set)
    bot = PhotoChatbot()
    
    print("\nTesting fallback parser when no API key is configured:")
    user_msg = "Photos of Priya and me at the beach laughing"
    reply, results = bot.handle_message(user_msg)
    
    print(f"\nUser Message: '{user_msg}'")
    print(f"Chatbot reply: '{reply}'")
    print(f"Current search state after query: {bot.current_search_state}")
    
    # Clean up
    bot.close()
    if os.path.exists("test_chatbot_cache.db"):
        os.remove("test_chatbot_cache.db")
    import shutil
    if os.path.exists("./test_chatbot_chroma"):
        shutil.rmtree("./test_chatbot_chroma", ignore_errors=True)
        
    print("\nChatbot basic verification complete.")

if __name__ == "__main__":
    run_test()
