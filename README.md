# 📸 Vector Image Chat — Offline Semantic Photo Search

**Vector Image Chat** is a local-first, privacy-respecting AI desktop application that allows you to search and chat with your local photo library using natural language. 

Unlike traditional folder search tools that rely on manual tagging or filename matching, Vector Image Chat uses offline computer vision models to understand the *visual content* of your images, creating a searchable semantic vector space.

---

## ✨ Key Features

* 🔒 **100% Offline & Private**: No API keys, cloud subscriptions, or external tracking. Your photos never leave your machine.
* 🧠 **Offline AI Pipeline**: 
  * Uses Salesforce **BLIP-image-captioning-base** to automatically generate descriptive text captions for your photos.
  * Uses **OpenCLIP (ViT-B-32)** to translate captions into 512-dimensional vector embeddings.
* ⚡ **Hybrid Local Database**:
  * **SQLite** caches file paths, modification dates, and generated text captions.
  * **ChromaDB (HNSW Cosine Distance)** indexes the vector embeddings for sub-millisecond semantic search retrieval.
* 📂 **Native Folder Selection**: A single click launches the native Windows folder picker dialog (using Tkinter) to easily index any directory.
* 💬 **Premium Slate Chat UI**: A Gemini/ChatGPT-style single-page web app built with vanilla HTML, CSS, and JavaScript served by a local **FastAPI** server.
* 🔍 **Interactive Lightbox & Downloads**: Click search results to view them in a high-resolution lightbox overlay, with a button to download the photo instantly.

---

## 🛠️ Technical Architecture

```
                    ┌────────────────────────┐
                    │    BROWSER FRONTEND    │
                    │   (HTML / CSS / JS)    │
                    └───────────┬────────────┘
                                │
        ┌───────────────────────┼────────────────────────┐
        │ POST /api/search      │ POST /api/select-dir   │ GET /api/image?path=...
        ▼                       ▼                        ▼
┌───────────────┐       ┌───────────────┐       ┌───────────────┐
│   search.py   │       │  Tkinter Pop  │       │  Local File   │
│  CLIP Vector  │       │ Folder Picker │       │ Bytes Stream  │
│  Similarity   │       └───────────────┘       └───────────────┘
└───────┬───────┘
        ▼
┌───────────────┐
│   ChromaDB    │ <── HNSW Cosine Similarity Space
└───────────────┘
        │
        ▼
┌───────────────┐
│  SQLite DB    │ <── Cached absolute paths, hashes, and captions
└───────────────┘
```

---

## 🚀 Getting Started

### 📋 Prerequisites
* Python 3.10 or higher
* Windows (supports native dialogs out-of-the-box)

### ⚙️ Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/vector-image-chat.git
   cd vector-image-chat
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### 💻 Running the App
1. Start the backend server:
   ```bash
   python main.py
   ```
2. Open your web browser and navigate to:
   **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

3. Select your photo folder, click **Index Folder** (runs in a background thread with live progress tracking), and start chatting!

---

## 📂 Project Structure

```
├── main.py                 # FastAPI backend server & route handlers
├── ingest.py               # Ingestion pipeline (BLIP captioner & CLIP embeddings)
├── search.py               # Semantic query encoder & ChromaDB search engine
├── db_manager.py           # SQLite database schema initialization & management
├── requirements.txt        # Package dependencies
├── static/                 # Single Page Application frontend
│   ├── index.html          # Chat interface structure & layouts
│   ├── style.css           # Premium slate styling & animations
│   └── app.js              # State logic, API calls, and lightbox actions
└── README.md               # You are here!
```

---

## 🛡️ License
This project is open-source and available under the [MIT License](LICENSE).
