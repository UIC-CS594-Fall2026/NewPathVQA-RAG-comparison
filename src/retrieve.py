"""Retrieve the captions of the k nearest train images for a query image, with FAISS.

Two modes:
  i2t  query image vector vs train CAPTION vectors
  i2i  query image vector vs train IMAGE vectors (the captions are only what is returned)

Running this file prints a few validation examples for both modes.
"""
import json
from pathlib import Path

import faiss
import numpy as np

DATA_DIR = Path("data")
CAPTIONS_FILE = DATA_DIR / "captions.jsonl"
IMAGE_EMB_FILE = DATA_DIR / "image_embeddings.npy"
IMAGE_IDS_FILE = DATA_DIR / "image_ids.json"
CAPTION_EMB_FILE = DATA_DIR / "caption_embeddings.npy"
CAPTION_IDS_FILE = DATA_DIR / "caption_ids.json"


def build_index(vectors):
    # Build indexing for the given vectors.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors.astype(np.float32))
    return index


class Retriever:
    def __init__(self, captions_file=CAPTIONS_FILE, caption_emb_file=CAPTION_EMB_FILE):
        """Stage 2 passes the augmented/shuffled caption files; the defaults are the originals.
        Stage 2 here are augmented/shuffled caption where caption are updated using medgemma:4b and shuffle additional caption.
        """
        image_emb = np.load(IMAGE_EMB_FILE)
        image_ids = json.loads(IMAGE_IDS_FILE.read_text())
        self.row_of_image = {image_id: row for row, image_id in enumerate(image_ids)}
        self.image_emb = image_emb

        # Both indexes cover the same train images, in the same order (caption_ids.json).
        self.train_ids = json.loads(CAPTION_IDS_FILE.read_text())
        self.captions = {}
        with Path(captions_file).open(encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                self.captions[record["image_id"]] = record["caption"]

        # build indexes
        self.indexes = {
            "i2t": build_index(np.load(caption_emb_file)),
            "i2i": build_index(self.image_emb[[self.row_of_image[i] for i in self.train_ids]]),
        }

    def retrieve(self, query_image_id, k=5, mode="i2t"):
        """Return a list of (train_image_id, score), best first."""
        query = self.image_emb[[self.row_of_image[query_image_id]]]  # shape (1, 512)
        # Search the indices based on the mode i2i or i2t
        scores, indices = self.indexes[mode].search(query, k)
        top1_score_indices = list(zip(scores[0], indices[0]))
        return [(self.train_ids[i], float(score)) for score, i in top1_score_indices]


def first_lines(text, n=3):
    return " | ".join(text.split("\n")[:n])


def main():
    retriever = Retriever()

    # Run a few validation images as queries.
    val_ids = []
    with CAPTIONS_FILE.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["split"] == "validation":
                val_ids.append(record["image_id"])

    for query_id in val_ids[:3]:
        print("=" * 100)
        print("QUERY:", first_lines(retriever.captions[query_id]))
        for mode in ["i2t", "i2i"]:
            print(f"--- {mode}")
            for train_id, score in retriever.retrieve(query_id, k=3, mode=mode):
                print(f"  {score:.3f}  {first_lines(retriever.captions[train_id])}")


if __name__ == "__main__":
    main()
