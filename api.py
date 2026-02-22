import base64
import io
import numpy as np
import pandas as pd
import faiss
import torch
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
from transformers import CLIPProcessor, CLIPModel
from huggingface_hub import hf_hub_download
import os
from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id="yassminebenalaya/runwayMindData",
    filename="runway_index.faiss",
    repo_type="dataset",
    local_dir="/app",
    token=os.environ.get("HF_TOKEN")
)
hf_hub_download(
    repo_id="yassminebenalaya/runwayMindData",
    filename="runway_filtered.parquet",
    repo_type="dataset",
    local_dir="/app",
    token=os.environ.get("HF_TOKEN")
)


print("Loading FAISS index...")
index = faiss.read_index("runway_index.faiss")

print("Loading metadata...")
df = pd.read_parquet("runway_filtered.parquet")

print("Loading CLIP model...")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model.eval()

print(f"Ready — {index.ntotal} looks indexed.")

app = FastAPI(title="RunwayMind API")

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def encode_text(query: str) -> np.ndarray:
    inputs = processor(text=[query], return_tensors="pt", padding=True)
    with torch.no_grad():
        output = model.get_text_features(**inputs)
        # extract tensor from the BaseModelOutputWithPooling
        if hasattr(output, "pooler_output"):
            features = output.pooler_output
        else:
            features = output  # already a tensor
        vec = features.cpu().numpy().astype("float32")
        vec = vec.reshape(1, -1)  # 2D for FAISS
    return vec

def encode_image(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        features = model.get_image_features(**inputs)
    vec = features.cpu().numpy().astype("float32")
    faiss.normalize_L2(vec)
    return vec

def run_search(query_vec: np.ndarray, top_k: int):
    scores, indices = index.search(query_vec, top_k)
    rows = df.iloc[indices[0]]
    results = []
    for i, (_, row) in enumerate(rows.iterrows()):
        results.append({
            "designer": str(row.get("designer", "")),
            "season": str(row.get("season", "")),
            "year": int(row.get("year", 0)),
            "category": str(row.get("category", "")),
            "city": str(row.get("city", "")),
            "similarity_score": float(scores[0][i]),
            "url": str(row.get("url", "")),
            "tags": str(row.get("tags", "")),
            "aesthetic": float(row.get("aesthetic", 0) or 0),
        })
    return results

# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
class SearchRequest(BaseModel):
    query: Optional[str] = None
    image: Optional[str] = None
    top_k: int = 15

@app.get("/")
def serve_frontend():
    return FileResponse("Runwaymind.html")

@app.post("/search")
def search(req: SearchRequest):
    if not req.query and not req.image:
        raise HTTPException(400, "Provide either text or image")

    if req.image:
        image_bytes = base64.b64decode(req.image)
        vec = encode_image(image_bytes)
    else:
        vec = encode_text(req.query)

    return run_search(vec, min(req.top_k, 50))