import os
import argparse
import pickle
import cv2
import numpy as np
import torch
from datetime import datetime
from insightface.app import FaceAnalysis

def register_person(name, image_dir):
    """
    Scans a directory of photos of a single person, extracts their face embeddings,
    averages them to build a prototype embedding, and saves it to identities.pkl.
    """
    print(f"Initializing face analysis model 'buffalo_l'...")
    # Select GPU (ctx_id=0) if available, otherwise CPU (ctx_id=-1)
    ctx_id = 0 if torch.cuda.is_available() else -1
    print(f"Using InsightFace context ID: {ctx_id} ({'GPU' if ctx_id == 0 else 'CPU'})")
    
    # Initialize InsightFace FaceAnalysis app
    # buffalo_l bundle includes face detection, alignment, and ArcFace embedding
    app = FaceAnalysis(name='buffalo_l')
    app.prepare(ctx_id=ctx_id, det_size=(640, 640))
    
    if not os.path.exists(image_dir):
        print(f"Error: Directory '{image_dir}' does not exist.")
        return
        
    supported_exts = {'.jpg', '.jpeg', '.png'}
    image_paths = []
    for root, _, files in os.walk(image_dir):
        for f in files:
            _, ext = os.path.splitext(f)
            if ext.lower() in supported_exts:
                image_paths.append(os.path.join(root, f))
                
    if not image_paths:
        print(f"Error: No JPEG/PNG images found in '{image_dir}'.")
        return
        
    print(f"Found {len(image_paths)} reference images. Extracting embeddings...")
    
    embeddings = []
    valid_paths = []
    
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            print(f"  Skipping unreadable image: {path}")
            continue
            
        faces = app.get(img)
        if not faces:
            print(f"  Warning: No face detected in {path}")
            continue
            
        # If multiple faces detected, pick the largest one (by bounding box area)
        if len(faces) > 1:
            print(f"  Warning: Multiple faces ({len(faces)}) detected in {path}. Picking the largest face.")
            faces = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)
            
        face = faces[0]
        # InsightFace embedding is a 512-d float32 array
        # Some versions provide normed_embedding, otherwise normalize it manually
        emb = face.embedding
        if hasattr(face, 'normed_embedding') and face.normed_embedding is not None:
            emb = face.normed_embedding
        else:
            emb = emb / np.linalg.norm(emb)
            
        embeddings.append(emb)
        valid_paths.append(path)
        print(f"  Successfully extracted face embedding from {os.path.basename(path)}")
        
    if not embeddings:
        print("Error: Could not extract any valid face embeddings from the reference images.")
        return
        
    # Calculate average embedding
    avg_embedding = np.mean(embeddings, axis=0)
    # Ensure the final prototype is normalized
    avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
    
    # Load existing identities database
    identities_file = "identities.pkl"
    if os.path.exists(identities_file):
        try:
            with open(identities_file, "rb") as f:
                identities = pickle.load(f)
        except Exception as e:
            print(f"Warning: Failed to load existing {identities_file}. Starting fresh. Error: {e}")
            identities = {}
    else:
        identities = {}
        
    # Save the profile
    identities[name] = {
        "prototype": avg_embedding,
        "reference_paths": [os.path.abspath(p) for p in valid_paths],
        "registered_on": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open(identities_file, "wb") as f:
        pickle.dump(identities, f)
        
    print(f"\nSuccessfully registered '{name}' with {len(embeddings)} reference photos!")
    print(f"Identity profiles saved in '{os.path.abspath(identities_file)}'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Register a person's identity using reference photos.")
    parser.add_argument("--name", type=str, required=True, help="Name of the person (e.g. Priya, Rahul)")
    parser.add_argument("--dir", type=str, required=True, help="Directory containing photos of the person")
    args = parser.parse_args()
    
    register_person(args.name, args.dir)
