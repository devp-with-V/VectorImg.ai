import os
import streamlit as st
from PIL import Image
from dotenv import load_dotenv
import tkinter as tk
from tkinter import filedialog

import db_manager
from search import PhotoSearchEngine

# Configure Page
st.set_page_config(
    page_title="Personal Photo Search Bot",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Slate Theme Styles
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global Styles */
    .stApp {
        background-color: #0f172a; /* Slate 900 */
        font-family: 'Inter', sans-serif;
        color: #f8fafc; /* Slate 50 */
    }
    
    /* Title Panel */
    .app-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 0.2rem;
    }
    .app-subtitle {
        font-size: 0.95rem;
        color: #94a3b8; /* Slate 400 */
        margin-bottom: 1.5rem;
    }
    
    /* Sidebar Styles */
    section[data-testid="stSidebar"] {
        background-color: #1e293b; /* Slate 800 */
        border-right: 1px solid #334155; /* Slate 700 */
    }
    
    /* ChatGPT-style Chat Bubbles */
    .chat-bubble {
        padding: 1.2rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        font-size: 1rem;
        line-height: 1.6;
        max-width: 85%;
    }
    .user-bubble {
        background-color: #334155; /* Slate 700 */
        border-bottom-right-radius: 2px;
        margin-left: auto;
        border: 1px solid #475569;
    }
    .bot-bubble {
        background-color: #1e293b; /* Slate 800 */
        border-bottom-left-radius: 2px;
        margin-right: auto;
        border: 1px solid #334155;
    }
    .bot-name {
        color: #38bdf8; /* Sky 400 */
        font-weight: 600;
        font-size: 0.85rem;
        margin-bottom: 0.4rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .user-name {
        color: #cbd5e1; /* Slate 300 */
        font-weight: 600;
        font-size: 0.85rem;
        margin-bottom: 0.4rem;
        text-align: right;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Recommendation Card Styling */
    .reco-card {
        background-color: #1e293b; /* Slate 800 */
        border: 1px solid #334155; /* Slate 700 */
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1.5rem;
    }
    .reco-badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.8rem;
    }
    .badge-primary {
        background-color: #0369a1; /* Sky 700 */
        color: #e0f2fe;
    }
    .badge-warn {
        background-color: #b45309; /* Amber 700 */
        color: #fef3c7;
    }
    .caption-box {
        background-color: #0f172a; /* Slate 900 */
        border-left: 3px solid #38bdf8;
        padding: 0.6rem 0.8rem;
        font-style: italic;
        color: #cbd5e1;
        margin-top: 0.8rem;
        border-radius: 0 4px 4px 0;
        font-size: 0.9rem;
    }
    
    /* Disconnected Storage Warning Card */
    .drive-missing-box {
        background: repeating-linear-gradient(
          45deg,
          #2e1f20,
          #2e1f20 10px,
          #3b2527 10px,
          #3b2527 20px
        );
        color: #fca5a5; /* Red 300 */
        border: 1px dashed #ef4444; /* Red 500 */
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
        margin: 0.8rem 0;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# Load configuration
load_dotenv()
db_path = os.getenv("DB_PATH", "photo_cache.db")

if "search_engine" not in st.session_state:
    try:
        st.session_state.search_engine = PhotoSearchEngine()
    except Exception as e:
        st.error(f"Failed to initialize local models: {e}")
        st.session_state.search_engine = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "selected_folder" not in st.session_state:
    st.session_state.selected_folder = None

# Fetch status counts
def get_db_status():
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
    return total_photos, total_embeddings

total_ph, total_em = get_db_status()

# Sidebar Layout
st.sidebar.markdown("<h3 style='color:#f8fafc; font-weight:600;'>📸 Photo Indexer</h3>", unsafe_allow_html=True)

# Trigger Tkinter folder picker dialog box
if st.sidebar.button("📁 Select Photo Folder"):
    root = tk.Tk()
    root.withdraw()
    # Bring the picker to the front of the browser window
    root.attributes('-topmost', True)
    folder_path = filedialog.askdirectory(master=root)
    root.destroy()
    
    if folder_path:
        st.session_state.selected_folder = folder_path
        st.rerun()

# Display selected folder and indexing option
if st.session_state.selected_folder:
    st.sidebar.markdown(f"**Selected Folder:**\n`{st.session_state.selected_folder}`")
    
    if st.sidebar.button("🚀 Index Folder"):
        progress_bar = st.sidebar.progress(0)
        status_text = st.sidebar.empty()
        
        def update_progress(val, text):
            progress_bar.progress(int(val * 100))
            status_text.text(text)
            
        try:
            import ingest
            import importlib
            importlib.reload(ingest)
            processed = ingest.run_ingestion(
                custom_library_paths=[st.session_state.selected_folder],
                progress_callback=update_progress
            )
            
            # Reconnect search engine to load new SQLite records
            if st.session_state.search_engine:
                st.session_state.search_engine.close()
            st.session_state.search_engine = PhotoSearchEngine()
            
            st.sidebar.success(f"Successfully processed {processed} photos!")
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"Indexing failed: {e}")

st.sidebar.markdown("---")
st.sidebar.markdown("<h4 style='color:#94a3b8; font-weight:500;'>Database Stats</h4>", unsafe_allow_html=True)
st.sidebar.write(f"📂 **Indexed Photos:** `{total_ph}`")
st.sidebar.write(f"🧠 **ChromaDB Vectors:** `{total_em}/{total_ph}`")

# Main Page Header
st.markdown('<div class="app-title">📸 Photo Search Bot</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">ChatGPT-style conversational assistant matching natural language queries to photos using HNSW vector distance metrics</div>', unsafe_allow_html=True)

# Main Chat Pane
chat_feed = st.container(height=500)
with chat_feed:
    if not st.session_state.chat_history:
        st.markdown(
            '<div class="chat-bubble bot-bubble">'
            '<div class="bot-name">Memory Bot</div>'
            'Hello! I am your local photo memory assistant. Select a folder to index in the sidebar, '
            'then ask for a photo (e.g. "sunset at the beach") and I will show you the matching recommendations.'
            '</div>', 
            unsafe_allow_html=True
        )
        
    for msg in st.session_state.chat_history:
        role = "User" if msg["role"] == "user" else "Memory Bot"
        css_class = "user-bubble" if msg["role"] == "user" else "bot-bubble"
        name_class = "user-name" if msg["role"] == "user" else "bot-name"
        
        # Render text bubble
        st.markdown(f'<div class="chat-bubble {css_class}"><div class="{name_class}">{role}</div>{msg["content"]}</div>', unsafe_allow_html=True)
        
        # Render associated image recommendations for bot answers
        if msg["role"] == "assistant" and "results" in msg:
            results = msg["results"]
            if not results:
                continue
                
            # Render list of photo recommendations
            for idx, r in enumerate(results):
                rank_str = ["1st Recommendation", "2nd Recommendation", "3rd Recommendation", "4th Recommendation", "5th Recommendation"][min(idx, 4)]
                badge_class = "badge-primary" if idx == 0 else "badge-warn"
                
                path_exists = os.path.exists(r["file_path"])
                
                with st.container():
                    st.markdown(f"""
                    <div class="reco-card">
                        <span class="reco-badge {badge_class}">{rank_str} (Similarity: {r['similarity_pct']:.1f}%)</span>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if not path_exists:
                        st.markdown(f"""
                        <div class="drive-missing-box">
                            <b>⚠️ Storage disconnected</b><br>
                            The photo file <b>{r['file_name']}</b> is stored on a disconnected drive.<br>
                            Please insert the device containing: <i>{r['file_path']}</i>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        try:
                            img = Image.open(r["file_path"])
                            st.image(img, use_container_width=True)
                        except Exception as err:
                            st.error(f"Error loading image: {err}")
                            
                    st.markdown(f'<div class="caption-box"><b>AI Caption:</b> "{r["caption"]}"</div>', unsafe_allow_html=True)
                    st.caption(f"📂 **Path:** `{r['file_path']}`")
                    st.markdown("</div>", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)

# User Query input box
user_query = st.chat_input("Ask for a photo...")

if user_query:
    # Append user question to history
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    
    # Run query
    if st.session_state.search_engine:
        results = st.session_state.search_engine.search(user_query, limit=3)
        
        if not results:
            bot_reply = f"I couldn't find any photos in your library. Please make sure you have indexed your photos."
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": bot_reply,
                "results": []
            })
        else:
            best_match_sim = results[0]["similarity_pct"]
            if best_match_sim > 45.0:
                bot_reply = f"Here are the best matching photos from your library for **'{user_query}'**:"
            else:
                bot_reply = f"I couldn't find a high-confidence match for **'{user_query}'**. Here are the closest recommendations:"
                
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": bot_reply,
                "results": results
            })
    else:
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": "Search engine is offline. Please verify that your local databases are initialized."
        })
    st.rerun()

# Clear session triggers
if st.button("Clear Chat"):
    st.session_state.chat_history = []
    st.rerun()
