"""Embed the TRAIN captions with PLIP for image-to-text retrieval.

PLIP's text encoder reads at most 77 tokens, so each caption is split at line breaks into
chunks that fit, every chunk is embedded, and a caption's chunk vectors are averaged.

Output:
  data/caption_embeddings.npy   float32, one L2-normalised row per train caption
  data/caption_ids.json         image ids in the same order as the rows
"""
import json
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

DATA_DIR = Path("data")
CAPTIONS_FILE = DATA_DIR / "captions.jsonl"
EMB_FILE = DATA_DIR / "caption_embeddings.npy"
IDS_FILE = DATA_DIR / "caption_ids.json"
MODEL_NAME = "vinid/plip"
MAX_TOKENS = 77
BATCH_SIZE = 64 # to fit into 8GB GPU RAM


def load_train_captions():
    # Read caption file and return in sorted order for reproducibility.
    captions = []
    with CAPTIONS_FILE.open() as f:
        for line in f:
            record = json.loads(line)
            if record["split"] == "train":
                captions.append((record["image_id"], record["caption"]))
    return sorted(captions, key=lambda item: item[0])


def split_into_chunks(caption, tokenizer):
    """Pack whole lines into chunks of at most MAX_TOKENS tokens (start/end tokens included)."""
    chunks = []
    current = []  # lines in the chunk being built
    for line in caption.split("\n"):
        candidate = "\n".join(current + [line])
        n_tokens = len(tokenizer(candidate)["input_ids"])  # includes the start and end tokens
        # if fit into 77 tokens, add to current. Else, start a new chunk.
        if n_tokens <= MAX_TOKENS:
            current.append(line)
        else:
            chunks.append("\n".join(current))
            current = [line]
        
    # Add the last chunk
    chunks.append("\n".join(current))
    return chunks


def l2_normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    tokenizer = processor.tokenizer

    train_captions = load_train_captions()

    # Flatten: all chunks of all captions in one list, and remember which caption each came from.
    all_chunks, owner = [], []
    for i, (image_id, caption) in enumerate(train_captions):
        for chunk in split_into_chunks(caption, tokenizer):
            all_chunks.append(chunk)
            owner.append(i)
    owner = np.array(owner)
    print(f"{len(train_captions)} train captions -> {len(all_chunks)} chunks")

    # Embed the chunks in batches. Similar to images
    batches = []
    for start in range(0, len(all_chunks), BATCH_SIZE):
        batch = all_chunks[start:start + BATCH_SIZE]
        # padding=True pads every chunk in the batch to the same length.
        inputs = tokenizer(batch, padding=True, return_tensors="pt", truncation=True, max_length=MAX_TOKENS).to(device)
        with torch.no_grad():
            features = model.get_text_features(**inputs).pooler_output.cpu().numpy()
        batches.append(features)
    chunk_emb = l2_normalize(np.concatenate(batches).astype(np.float32))

    # average the chunk vectors of each caption, then L2-normalise again.
    caption_emb = np.zeros((len(train_captions), chunk_emb.shape[1]), np.float32)
    np.add.at(caption_emb, owner, chunk_emb)
    caption_emb = l2_normalize(caption_emb)

    # Save embeddings
    np.save(EMB_FILE, caption_emb)
    IDS_FILE.write_text(json.dumps([image_id for image_id, _ in train_captions]))
    print(f"saved {caption_emb.shape} to {EMB_FILE}")


if __name__ == "__main__":
    main()
