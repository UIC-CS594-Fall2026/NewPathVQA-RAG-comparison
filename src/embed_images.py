"""Embed every image in data/images with PLIP and save the vectors.

Output:
  data/image_embeddings.npy   float32 array, one L2-normalised row per image
  data/image_ids.json         image ids in the same order as the rows
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

DATA_DIR = Path("data")
IMAGES_DIR = DATA_DIR / "images"
QA_FILE = DATA_DIR / "qa.jsonl"
EMB_FILE = DATA_DIR / "image_embeddings.npy"
IDS_FILE = DATA_DIR / "image_ids.json"
MODEL_NAME = "vinid/plip"
BATCH_SIZE = 64 # Batch size to match my 2070 GPU with 8GB GPU RAM


def load_image_ids():
    # Read the QA file and return a sorted list of unique image IDs for repreducibility.
    image_ids = set()
    with QA_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            image_ids.add(record["image_id"])
    return sorted(image_ids)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load PLIP using CLIP since PLIP is built on top of CLIP
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    image_ids = load_image_ids()
    print(f"{len(image_ids)} images, device = {device}")

    batches = []
    for start in range(0, len(image_ids), BATCH_SIZE):
        batch_ids = image_ids[start:start + BATCH_SIZE]

        # open each image of this batch as RGB.
        images = [Image.open(IMAGES_DIR / f"{image_id}.jpg").convert("RGB") for image_id in batch_ids]

        # The processor resizes, crops and normalises the images into one tensor.
        inputs = processor(images=images, return_tensors="pt").to(device)

        with torch.no_grad():  # no gradients needed, saves memory
            # Get the image features and take the pooler output.
            features = model.get_image_features(**inputs).pooler_output.cpu().numpy()

        batches.append(features)
        print(f"{start + len(batch_ids)}/{len(image_ids)}", end="\r")

    embeddings = np.concatenate(batches).astype(np.float32)

    # L2 normalize
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    # Save embedding
    np.save(EMB_FILE, embeddings)
    IDS_FILE.write_text(json.dumps(image_ids))
    print(f"\nsaved {embeddings.shape} to {EMB_FILE}")


if __name__ == "__main__":
    main()
