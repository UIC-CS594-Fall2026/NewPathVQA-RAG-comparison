"""Save PathVQA locally: one file per unique image and one JSON line per QA pair.
Validation/test QA pairs whose image is also in train are dropped.

Output qa.jsonl that where each line is a JSON object representing a QA pair.
Example: 
{
    "qa_id": 0, 
    "image_id": "2244e6f61d2c8e21b2ae6f5222f32f6f", 
    "split": "train", 
    "question": "where are liver stem cells (oval cells) located?", 
    "answer": "in the canals of hering", 
    "qtype": "open"
}
"""
import hashlib
import json
from pathlib import Path

import datasets
import dotenv

dotenv.load_dotenv()

# Paths
DATA_DIR = Path("data")
IMAGES_DIR = DATA_DIR / "images"
QA_FILE = DATA_DIR / "qa.jsonl"
SPLITS = ["train", "validation", "test"]
YES_NO = ["yes", "no"]


def hash_image(image_bytes):
    return hashlib.md5(image_bytes).hexdigest()


def main():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    data = datasets.load_dataset("flaviagiammarino/path-vqa")

    records = []
    for split in SPLITS:
        split_data = data[split].cast_column("image", datasets.Image(decode=False))

        # Iterating a Dataset gives one row (a dict) at a time.
        for row in split_data:
            image_bytes = row["image"]["bytes"]

            # Hash the images
            image_id = hash_image(image_bytes)

            # build the path of this image inside IMAGES_DIR (e.g. "<image_id>.jpg"),
            image_path = IMAGES_DIR / f"{image_id}.jpg"
            if not image_path.exists():
                image_path.write_bytes(image_bytes)

            # Add info of an image
            records.append({
                "qa_id": len(records),
                "image_id": image_id,
                "split": split,
                "question": row["question"],
                "answer": row["answer"],
                "qtype": "yesno" if row["answer"].lower() in YES_NO else "open"
            })
            
            

    # train image IDs
    train_ids = {record["image_id"] for record in records if record["split"] == "train"}

    # keep train records, and validation/test records if it does not exist in train records
    kept = [record for record in records if record["split"] == "train" or record["image_id"] not in train_ids]
    print(f"Dropped {len(records) - len(kept)} records.")

    # Save records for late processing
    with QA_FILE.open("w", encoding="utf-8") as f:
        for record in kept:
            f.write(json.dumps(record) + "\n")

    # Print the number of QA records from each set.
    for split in SPLITS:
        split_records = [record for record in kept if record["split"] == split]
        unique_images = {record["image_id"] for record in split_records}
        print(f"{split}: {len(split_records)} QA pairs, {len(unique_images)} unique images")

if __name__ == "__main__":
    main()
