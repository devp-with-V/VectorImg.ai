# 📸 Personal Photo Memory Bot
### A Multimodal AI Photo Assistant using Face Recognition, CLIP Embeddings & Vector Search

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Core Problem Statement](#2-core-problem-statement)
3. [Theoretical Foundation](#3-theoretical-foundation)
   - 3.1 [What are Embeddings?](#31-what-are-embeddings)
   - 3.2 [CLIP — Scene & Context Understanding](#32-clip--scene--context-understanding)
   - 3.3 [Face Recognition & Face Embeddings](#33-face-recognition--face-embeddings)
   - 3.4 [Vector Databases](#34-vector-databases)
   - 3.5 [Retrieval-Augmented Generation (RAG)](#35-retrieval-augmented-generation-rag)
4. [System Architecture](#4-system-architecture)
5. [Feature Set](#5-feature-set)
6. [Tech Stack](#6-tech-stack)
7. [Phased Implementation Plan](#7-phased-implementation-plan)
   - Phase 1: Foundation & Ingestion Pipeline
   - Phase 2: Face Recognition & Identity Mapping
   - Phase 3: Vector Store & Semantic Search
   - Phase 4: Chatbot Interface & LLM Integration
   - Phase 5: UI, Deployment & Polish
8. [Data Flow Diagram](#8-data-flow-diagram)
9. [Database Schema Design](#9-database-schema-design)
10. [Query Examples](#10-query-examples)
11. [Challenges & Solutions](#11-challenges--solutions)
12. [Resume Summary](#12-resume-summary)

---

## 1. Project Overview

**Photo Memory Bot** is a personal AI assistant that lets you have a conversation with your own photo library. Instead of manually scrolling through thousands of images, you describe what you're looking for in plain language — and the bot finds and fetches the relevant photos for you.

> "Show me photos of me and Priya at college fest last year when we were having fun."

The system understands people (who is in the photo), context (what event or place), mood (emotions detected), and time (when it was taken) — and uses all of this to retrieve the most relevant images.

This is not a cloud service. Everything runs locally. Your photos never leave your machine.

---

## 2. Core Problem Statement

Modern personal photo libraries are large, unstructured, and hard to search. Existing solutions like Google Photos rely on cloud uploads and closed AI systems. There is no open-source, privacy-first, conversational photo retrieval system that combines:

- Face-based identity recognition (who is in the photo)
- Scene and event understanding (what is happening)
- Mood and emotion detection (how people look/feel)
- Temporal grouping (when it was taken)
- Natural language querying (how you ask for it)

This project builds exactly that.

---

## 3. Theoretical Foundation

### 3.1 What are Embeddings?

An **embedding** is a numerical representation of data — whether text, image, or audio — as a high-dimensional vector (a list of numbers). The key property of embeddings is that **semantically similar things have vectors that are close together in space**.

For example:
- A photo of a birthday cake and the text "birthday celebration" will have similar vectors under a CLIP model.
- A photo of you and the photo of your face crop will be close in face embedding space.

Similarity between two vectors is measured using **cosine similarity** or **Euclidean distance**. This is the mathematical core of the entire search system.

```
similarity(A, B) = (A · B) / (||A|| × ||B||)
```

Values near 1.0 = very similar. Values near 0.0 = very different.

---

### 3.2 CLIP — Scene & Context Understanding

**CLIP (Contrastive Language-Image Pretraining)** is a model developed by OpenAI that learns to map both images and text into the **same shared embedding space**. It is trained on hundreds of millions of image-caption pairs from the internet.

**Why CLIP matters for this project:**

- You can embed a text query like *"friends laughing at a party"* and it will be numerically close to photos that match that scene — even if you never labeled those photos.
- It understands abstract concepts: seasons, moods, types of events (graduation, festival, road trip).
- It requires **zero manual tagging** — the model generalizes from its training.

**How CLIP is used here:**

Every photo in your library is passed through CLIP's image encoder, producing a 512-dimensional vector. This vector captures the scene, objects, setting, and visual mood of the image. When you type a query, it is passed through CLIP's text encoder, producing a vector in the same space. The system then finds the photos whose vectors are closest to your query vector.

**Model choice:** `openai/clip-vit-b-32` via the `open_clip` Python library (open-source, runs locally).

---

### 3.3 Face Recognition & Face Embeddings

Face recognition is a separate pipeline from scene understanding. It answers the question: **"Who is in this photo?"**

The pipeline has four stages:

**Stage 1 — Face Detection**
Locate all faces in an image as bounding boxes. Uses a detection model (RetinaFace in InsightFace).

**Stage 2 — Face Alignment**
Crop and align each face to a standard orientation using facial landmarks (eyes, nose, mouth corners). This improves recognition accuracy significantly.

**Stage 3 — Face Embedding**
Pass the aligned face crop through a deep neural network (ArcFace) to produce a 512-dimensional face embedding vector that uniquely represents that person's facial geometry.

**Stage 4 — Identity Matching**
Compare the face embedding against a known set of identity embeddings (your "contacts database") using cosine similarity. If the distance is below a threshold, it's a match.

**ArcFace Loss** is the key innovation — it trains the model by enforcing an angular margin between identities in the embedding space, making face embeddings extremely discriminative even for similar-looking people.

**Identity Registration:**
Before searching, you manually register each person you care about:
1. Provide 3–5 reference photos of each person.
2. The system computes their average face embedding (called an "identity prototype").
3. These prototypes are stored with a label (e.g., "Priya", "Rahul", "Me").

**Model choice:** `InsightFace` with the `buffalo_l` model bundle (Apache 2.0 license, runs locally).

---

### 3.4 Vector Databases

A **vector database** is a specialized database designed to store and efficiently query high-dimensional embedding vectors. Unlike SQL databases that match exact values, vector databases find the **nearest neighbors** — the most similar vectors to a given query.

**Why not just use NumPy arrays?**
For small libraries (< 1,000 photos) you could. But for 10,000+ photos, brute-force cosine similarity across all vectors becomes slow. Vector databases use indexing structures (HNSW, IVF) to make this fast.

**ChromaDB** is used in this project because:
- Fully open-source and runs entirely locally (no cloud)
- Supports metadata filtering alongside vector search (e.g., filter by date, person name)
- Has a Python-native API that is easy to work with
- Supports persistent storage — your index survives restarts

Each photo in ChromaDB is stored as:
- A CLIP embedding vector (for scene/context search)
- Metadata: file path, date taken, detected face identities, detected mood, detected event tag

---

### 3.5 Retrieval-Augmented Generation (RAG)

**RAG** is an architecture pattern where an LLM (large language model) is given access to a retrieval system. Instead of relying purely on its training data, the model can query an external knowledge store and use the retrieved results to answer questions.

In this project, the RAG pattern works as follows:

1. User sends a natural language query to the chatbot.
2. The LLM (Claude/GPT) **parses the query** to extract structured search intent: who (faces), what (scene), when (time range), mood.
3. The extracted intent is used to **query ChromaDB** — combining vector similarity (CLIP) with metadata filters (faces, date).
4. The top-K matching image paths are **returned to the LLM**.
5. The LLM **composes a response** and presents the images to the user.

This gives you the best of both worlds: the flexibility of natural language understanding (LLM) and the precision of structured retrieval (vector + metadata filters).

---

## 4. System Architecture

```
┌─────────────────────────────────────────────────────┐
│                   USER INTERFACE                     │
│              (Streamlit Chat Window)                 │
└────────────────────────┬────────────────────────────┘
                         │ Natural Language Query
                         ▼
┌─────────────────────────────────────────────────────┐
│                  LLM QUERY PARSER                    │
│         (Claude API / GPT-4o mini)                   │
│  Extracts: people, event, mood, date range, scene   │
└──────┬──────────────────────────────┬───────────────┘
       │ Structured Intent             │ Fallback
       ▼                               ▼
┌─────────────────┐         ┌──────────────────────┐
│  METADATA FILTER│         │  CLIP TEXT EMBEDDING │
│  (face labels,  │         │  (scene/context query│
│   date, event)  │         │   as vector)         │
└────────┬────────┘         └──────────┬───────────┘
         │                             │
         └──────────┬──────────────────┘
                    ▼
         ┌──────────────────────┐
         │     CHROMADB         │
         │  Vector + Metadata   │
         │  Similarity Search   │
         └──────────┬───────────┘
                    │ Top-K image paths
                    ▼
         ┌──────────────────────┐
         │   RESPONSE BUILDER   │
         │  (LLM composes reply │
         │   + returns images)  │
         └──────────────────────┘


── INGESTION PIPELINE (runs once, offline) ──────────

  Your Photos
      │
      ├─► CLIP Image Encoder ──────► Scene Embedding
      │
      ├─► InsightFace Detector ─────► Face Crops
      │       │
      │       └─► ArcFace Embedder ─► Identity Match ─► Labels
      │
      ├─► EXIF Reader ─────────────► Date / Location
      │
      └─► All above ───────────────► ChromaDB Storage
```

---

## 5. Feature Set

### Core Features

| Feature | Description |
|---|---|
| Natural language search | Ask for photos in plain English or Hindi |
| Face-based filtering | Search by who appears in the photo |
| Multi-person queries | "Me AND Priya" or "Rahul WITHOUT me" |
| Scene understanding | "At a beach", "in a classroom", "night out" |
| Mood/emotion detection | "When we were laughing", "serious photos" |
| Event clustering | Auto-tags events: fest, birthday, trip, graduation |
| Time-based queries | "Last monsoon", "2022 photos", "this year" |
| Conversational memory | Follow-up queries like "now show only the ones at night" |

### Advanced Features (Phase 5)

| Feature | Description |
|---|---|
| Album auto-generation | "Create an album of my college fest memories" |
| Story generation | LLM writes a caption or short story for a set of photos |
| Duplicate detection | Find near-duplicate photos using embedding similarity |
| Unknown face clustering | Groups unregistered faces for you to label later |

---

## 6. Tech Stack

```
Language:         Python 3.10+

Face Recognition:
  insightface     Face detection, alignment, ArcFace embeddings
  opencv-python   Image preprocessing

Scene Embeddings:
  open_clip       CLIP ViT-B/32 image and text encoders

Vector Database:
  chromadb        Local persistent vector store with metadata

Image Metadata:
  Pillow          Image loading and processing
  piexif          EXIF date/location extraction

LLM Integration:
  anthropic       Claude API for query parsing and response
  (or openai)     GPT-4o mini as alternative

UI:
  streamlit       Chat interface + image gallery display

Utilities:
  tqdm            Progress bars during ingestion
  numpy           Vector math
  python-dotenv   API key management
```

---

## 7. Phased Implementation Plan

---

### Phase 1 — Foundation & Ingestion Pipeline
**Goal:** Build the photo ingestion system that processes raw images and prepares them for storage.
**Timeline:** Week 1–2

**Tasks:**

1. Set up the project structure and virtual environment.
2. Write an image loader that recursively scans a folder and returns all `.jpg`, `.png`, `.heic` paths.
3. Integrate `piexif` / `Pillow` to extract EXIF metadata: date taken, GPS coordinates (if available).
4. Integrate `open_clip` to generate CLIP embeddings for every image.
5. Write a basic metadata dictionary per image:
   ```python
   {
     "path": "/photos/2023/fest_day1.jpg",
     "date": "2023-10-14",
     "clip_embedding": [...],  # 512-d vector
     "faces": [],              # filled in Phase 2
     "mood": "",               # filled in Phase 2
     "event_tag": ""           # filled in Phase 3
   }
   ```
6. Implement batched processing with a progress bar for large libraries.
7. Save raw embeddings to a local JSON/pickle cache so re-indexing isn't needed if you re-run.

**Deliverable:** A script `ingest.py` that processes a photo folder and outputs a cache of embeddings + metadata.

---

### Phase 2 — Face Recognition & Identity Mapping
**Goal:** Detect faces in every photo, match them to registered identities, and store labels.
**Timeline:** Week 3–4

**Tasks:**

1. Install and configure `InsightFace` with the `buffalo_l` model bundle.
2. Build an **identity registration flow**:
   - User provides a folder with reference photos per person (e.g., `/identities/Priya/`, `/identities/Me/`).
   - For each person, detect the face, compute ArcFace embedding for each reference photo.
   - Average the embeddings to create one "identity prototype" per person.
   - Store all prototypes in a file `identities.pkl`.
3. Build the **face matching pipeline**:
   - For each photo, detect all faces.
   - For each detected face, compare its embedding to all stored identity prototypes.
   - If cosine similarity > 0.45 (tunable threshold), label the face with that identity.
   - Store all matched identities as a list in the metadata.
4. Integrate **emotion detection** from InsightFace attributes (happy, neutral, surprised, etc.) and store the dominant emotion per photo.
5. Handle edge cases: no face detected, multiple instances of same person, low-quality crops.

**Deliverable:** Updated `ingest.py` that adds `faces: ["Me", "Priya"]` and `mood: "happy"` to each photo's metadata.

---

### Phase 3 — Vector Store & Semantic Search
**Goal:** Store all embeddings and metadata in ChromaDB and implement the search engine.
**Timeline:** Week 5–6

**Tasks:**

1. Set up ChromaDB with a persistent local storage path.
2. Create two collections:
   - `photo_scenes`: stores CLIP embeddings + full metadata for scene/context search.
   - (Optional) `photo_faces`: stores per-face embeddings for direct face similarity queries.
3. Write the **indexing script** that upserts all processed photos into ChromaDB:
   ```python
   collection.add(
     ids=[photo_id],
     embeddings=[clip_embedding],
     metadatas=[{
       "path": "...",
       "date": "...",
       "faces": "Me,Priya",   # stored as comma-joined string
       "mood": "happy",
       "event_tag": "college_fest"
     }]
   )
   ```
4. Build the **search engine** (`search.py`):
   - Text-to-image search: embed the query with CLIP text encoder → query ChromaDB → return top-K results.
   - Metadata filtering: allow filtering by face names, date range, mood alongside vector search.
   - Hybrid search function: combine CLIP similarity with metadata filters.
5. Write an **event tagger** that clusters photos by date proximity and scene similarity to auto-label events (e.g., a cluster of 40 photos from the same day with similar backgrounds gets tagged "college_fest_oct2023").
6. Test search quality manually with 20–30 sample queries.

**Deliverable:** `search.py` with a `query(text, faces=None, date_from=None, date_to=None, mood=None)` function that returns a list of matching image paths.

---

### Phase 4 — Chatbot Interface & LLM Integration
**Goal:** Wrap the search engine with a conversational LLM that understands natural language queries.
**Timeline:** Week 7–8

**Tasks:**

1. Set up the Claude API (or OpenAI API) with a system prompt that defines the bot's role.
2. Build a **query parser** — a structured LLM call that converts a natural language query into search parameters:
   ```
   Input:  "Show me photos of me and Rahul at the college fest when we were laughing"
   Output: {
     "faces": ["Me", "Rahul"],
     "event_tag": "college_fest",
     "mood": "happy",
     "scene_query": "friends laughing at a college festival",
     "date_range": null
   }
   ```
3. Build the **conversation loop**:
   - Maintain conversation history so follow-up queries like "now show only the nighttime ones" work.
   - Pass prior search context to the LLM so it understands what "those" refers to.
4. Build a **response formatter** that takes retrieved image paths and constructs a friendly natural language response:
   > "Found 8 photos of you and Rahul at what looks like a college fest. Most of them are from October 2023. Here they are!"
5. Handle edge cases: no results found, ambiguous queries, unknown person names.
6. Add a fallback: if the LLM parse fails, fall back to pure CLIP text search.

**Deliverable:** `chatbot.py` — a command-line chat loop that accepts queries and returns image paths + natural language responses.

---

### Phase 5 — UI, Deployment & Polish
**Goal:** Build a usable interface and finalize the project for demonstration and portfolio use.
**Timeline:** Week 9–10

**Tasks:**

1. Build a **Streamlit UI** with:
   - A chat input box at the bottom.
   - Chat history display with bot responses and image thumbnails inline.
   - A sidebar showing registered identities and total photo count.
   - A "Re-index Photos" button to process new additions to the library.
2. Add an **identity registration UI** in the sidebar — upload reference photos and label them.
3. Add a **gallery view** — clicking any returned image shows it full-size with metadata (date, people detected, event tag, mood).
4. Write a `README.md` with:
   - Project description and architecture diagram.
   - Setup and installation steps.
   - Demo GIF or screenshot.
5. Add a **config file** (`config.yaml`) for tunable settings: similarity threshold, number of results, model choice, storage path.
6. Write unit tests for the search engine and face matcher.
7. Record a short demo video for the portfolio/resume.

**Deliverable:** A fully working local web app accessible at `localhost:8501` that is demo-ready.

---

## 8. Data Flow Diagram

### Ingestion Flow (runs once per new batch of photos)

```
Raw Photo Files
      │
      ▼
┌─────────────┐
│ Image Loader│  ──► file path, filename, file size
└──────┬──────┘
       │
       ├──────────────────────────────────────┐
       │                                      │
       ▼                                      ▼
┌─────────────────┐                ┌──────────────────┐
│  EXIF Extractor │                │  CLIP Encoder    │
│  date, GPS      │                │  512-d vector    │
└────────┬────────┘                └────────┬─────────┘
         │                                  │
         │        ┌─────────────────┐       │
         │        │ InsightFace     │       │
         └──────► │ Face Detect     │       │
                  │ + ArcFace Embed │       │
                  │ + Emotion Detect│       │
                  └────────┬────────┘       │
                           │ face labels    │
                           │ emotion        │
                           └────────┬───────┘
                                    │
                                    ▼
                          ┌──────────────────┐
                          │  ChromaDB Upsert │
                          │  vectors +       │
                          │  metadata        │
                          └──────────────────┘
```

### Query Flow (runs on every user message)

```
User Message
     │
     ▼
┌──────────────────────────┐
│  LLM Query Parser        │
│  Extracts structured     │
│  intent from free text   │
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│  CLIP Text Encoder       │
│  scene_query → vector    │
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│  ChromaDB Query          │
│  vector search +         │
│  metadata filters        │
│  (faces, date, mood)     │
└────────┬─────────────────┘
         │ Top-K results (paths + metadata)
         ▼
┌──────────────────────────┐
│  LLM Response Builder    │
│  Composes natural        │
│  language reply          │
└────────┬─────────────────┘
         │
         ▼
  Chat UI + Image Thumbnails
```

---

## 9. Database Schema Design

### ChromaDB Collection: `photo_scenes`

| Field | Type | Description |
|---|---|---|
| `id` | string | MD5 hash of file path (unique ID) |
| `embedding` | float[512] | CLIP ViT-B/32 image embedding |
| `path` | string | Absolute path to the image file |
| `date` | string | ISO date string from EXIF (e.g., "2023-10-14") |
| `year` | integer | Year for range filtering |
| `month` | integer | Month (1–12) for seasonal queries |
| `faces` | string | Comma-separated identity labels (e.g., "Me,Priya,Rahul") |
| `face_count` | integer | Number of faces detected |
| `mood` | string | Dominant emotion detected (e.g., "happy", "neutral") |
| `event_tag` | string | Auto-assigned event cluster label |
| `location` | string | GPS reverse-geocoded city/region (if available) |

### Identity Store: `identities.pkl`

```python
{
  "Me": {
    "prototype": np.array([...]),   # 512-d average face embedding
    "reference_paths": ["..."],
    "registered_on": "2024-01-01"
  },
  "Priya": {
    "prototype": np.array([...]),
    "reference_paths": ["..."],
    "registered_on": "2024-01-01"
  }
}
```

---

## 10. Query Examples

| User Query | Parsed Intent | Search Method |
|---|---|---|
| "Photos of me with Priya" | faces=["Me","Priya"] | Metadata filter |
| "Show birthday photos" | scene="birthday cake celebration" | CLIP vector search |
| "College fest last year" | event_tag="college_fest", year=2024 | Metadata + CLIP |
| "When we were laughing at the beach" | mood="happy", scene="beach laughing" | CLIP + mood filter |
| "Me alone in serious photos" | faces=["Me"], face_count=1, mood="neutral" | Metadata filter |
| "Old photos from 2020" | year=2020 | Metadata filter |
| "Rahul and Ankit without me" | faces=["Rahul","Ankit"], exclude=["Me"] | Metadata logic |
| "Night photos at a party" | scene="night party dark lights" | CLIP vector search |

---

## 11. Challenges & Solutions

### Challenge 1: Face Recognition Accuracy
**Problem:** InsightFace may fail on low-light, profile, or occluded faces. False positives are especially bad — labeling the wrong person.

**Solution:** Set a conservative similarity threshold (0.45). Any face below the threshold is labeled "Unknown" instead of guessing. Use 5+ diverse reference photos per identity (different lighting, angles, expressions).

---

### Challenge 2: EXIF Data Missing
**Problem:** Screenshots, WhatsApp-shared photos, and downloaded images often have no EXIF date.

**Solution:** Fall back to file creation/modification date. Allow manual date tagging via UI. Store `"date_unknown"` explicitly as a metadata value.

---

### Challenge 3: CLIP Semantic Gaps
**Problem:** CLIP works well for common scenes but may miss culturally specific events (e.g., Ganesh Chaturthi, college cultural fests specific to India).

**Solution:** Generate AI captions for each photo using a vision LLM (LLaVA or Claude Vision) and store those captions as searchable text in ChromaDB alongside the CLIP embedding. This hybrid approach dramatically improves retrieval for culturally specific scenes.

---

### Challenge 4: Large Libraries (10,000+ photos)
**Problem:** Ingestion can take hours. CLIP encoding on CPU is slow.

**Solution:** Batch-process images in groups of 32. Cache embeddings to disk — already-processed photos are skipped on re-runs. Use GPU acceleration (CUDA) if available. Add a progress bar so users can see progress.

---

### Challenge 5: Query Ambiguity
**Problem:** "Show me the fun ones" — the LLM doesn't know what "the ones" refers to without prior context.

**Solution:** Maintain a conversation state dictionary that stores the last retrieved set of image IDs. Follow-up queries are applied as filters on this set, not a fresh search of the full library.

---

## 12. Resume Summary

### Project Title
**Personal Photo Memory Bot** — Multimodal AI Photo Retrieval System

### One-line Description
A privacy-first, locally-running conversational AI assistant that retrieves personal photos using natural language, face recognition, CLIP embeddings, and a vector database.

### Key Technical Contributions
- Built a multimodal ingestion pipeline combining CLIP scene embeddings and ArcFace face embeddings for dual-vector indexing of personal photos.
- Designed a RAG architecture using ChromaDB for hybrid vector + metadata search with sub-second query response times.
- Implemented face identity registration and matching using InsightFace with a configurable cosine similarity threshold.
- Integrated an LLM (Claude API) as a query parser to convert free-text user queries into structured search parameters across 4 metadata dimensions (identity, scene, mood, time).
- Built a Streamlit-based conversational UI with inline image retrieval, conversation memory, and a one-click re-indexing flow.

### Tech Keywords (for ATS/recruiters)
`Python` `Computer Vision` `CLIP` `InsightFace` `ArcFace` `ChromaDB` `Vector Database` `RAG` `Multimodal AI` `Face Recognition` `Streamlit` `LLM Integration` `Claude API` `Semantic Search` `FAISS` `Embeddings`

### What It Demonstrates
- Deep understanding of multimodal AI (vision + language)
- Ability to design and build a full end-to-end AI system from ingestion to UI
- Practical knowledge of vector databases and similarity search
- Experience integrating multiple AI models into a coherent product
- Privacy-conscious engineering (fully local, no cloud uploads)

---

*Document version: 1.0 | Project status: Design Phase*
