"""Stage 2, step 3: embed the augmented and shuffled train captions with PLIP (for i2t).

Same method as embed_captions.py, and the rows are in the same order as data/caption_ids.json,
so the Retriever's train_ids line up with these vectors too.

Two differences from embed_captions.py, because generated sentences can be long:
  - empty chunks are dropped (happens if a single line is longer than 77 tokens)
  - the tokenizer truncates at 77 tokens instead of failing on a too-long line

Output: data/caption_embeddings_augmented.npy, data/caption_embeddings_shuffled.npy

Run from the repo root: python src/embed_caption_sets.py
"""
import json
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from embed_captions import BATCH_SIZE, MAX_TOKENS, MODEL_NAME, l2_normalize, split_into_chunks

DATA_DIR = Path("data")
CAPTION_IDS_FILE = DATA_DIR / "caption_ids.json"
SETS = ["augmented", "shuffled"]


def embed_captions(captions, model, tokenizer, device):
    """One L2-normalised vector per caption: the normalised sum of its chunk vectors."""
    all_chunks, owner = [], []
    for i, caption in enumerate(captions):
        for chunk in split_into_chunks(caption, tokenizer):
            if chunk:
                all_chunks.append(chunk)
                owner.append(i)
    print(f"  {len(captions)} captions -> {len(all_chunks)} chunks")

    batches = []
    for start in range(0, len(all_chunks), BATCH_SIZE):
        batch = all_chunks[start:start + BATCH_SIZE]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=MAX_TOKENS,
                           return_tensors="pt").to(device)
        with torch.no_grad():
            batches.append(model.get_text_features(**inputs).pooler_output.cpu().numpy())
    chunk_emb = l2_normalize(np.concatenate(batches).astype(np.float32))

    caption_emb = np.zeros((len(captions), chunk_emb.shape[1]), np.float32)
    np.add.at(caption_emb, np.array(owner), chunk_emb)
    return l2_normalize(caption_emb)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    tokenizer = CLIPProcessor.from_pretrained(MODEL_NAME).tokenizer
    train_ids = json.loads(CAPTION_IDS_FILE.read_text())

    for set_name in SETS:
        captions = {}
        with (DATA_DIR / f"captions_{set_name}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                captions[record["image_id"]] = record["caption"]

        print(set_name)
        emb = embed_captions([captions[image_id] for image_id in train_ids], model, tokenizer, device)
        out_file = DATA_DIR / f"caption_embeddings_{set_name}.npy"
        np.save(out_file, emb)
        print(f"  saved {emb.shape} to {out_file}")


if __name__ == "__main__":
    main()
