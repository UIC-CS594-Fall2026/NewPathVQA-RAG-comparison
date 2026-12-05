"""Build one proxy caption per image by joining its QA pairs into text.

Output: data/captions.jsonl, one line per image: {"image_id", "split", "caption"}
"""
import json
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path("data")
QA_FILE = DATA_DIR / "qa.jsonl"
CAPTIONS_FILE = DATA_DIR / "captions.jsonl"


def qa_to_sentence(question, answer):
    # Convert QA to caption. Add question mark if needed.
    return f"{question if question.endswith('?') else question + '?'} {answer}"


def main():
    # Read QA pairs and group them by image_id.
    qa_by_image = defaultdict(list)
    with QA_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            qa_by_image[record["image_id"]].append(record)

    captions = []
    for image_id, records in qa_by_image.items():
        # Remove duplciate caption and join the remaining QA pairs into one caption.
        # Split the caption into lines.
        unique_records = list(dict.fromkeys((record["question"], record["answer"]) for record in records))
        caption = "\n".join(qa_to_sentence(question, answer) for question, answer in unique_records)
        captions.append({"image_id": image_id, "split": records[0]["split"], "caption": caption})

    # Save captions to file. Each image will get one caption.
    with CAPTIONS_FILE.open("w", encoding="utf-8") as f:
        for caption in captions:
            f.write(json.dumps(caption) + "\n")

    # the min, median, max caption length. Just for stats
    caption_lengths = [len(caption["caption"].split()) for caption in captions]
    caption_lengths.sort()
    middle = len(caption_lengths) // 2
    if len(caption_lengths) % 2:
        median = caption_lengths[middle]
    else:
        median = (caption_lengths[middle - 1] + caption_lengths[middle]) / 2
    print(f"{len(captions)} captions, min={min(caption_lengths)}, median={median}, max={max(caption_lengths)}")
    print(f"Example caption: {captions[0]['caption']}")

if __name__ == "__main__":
    main()
