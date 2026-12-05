"""Ask MedGemma every validation question under each context condition and save the answers.
This is for stage 1: directly ask medgemma to answer questions based on PathVQA without any modification.

Conditions for RAG:
  none     just the reference image and QA for medgemma to answer.
  rag_i2i  captions of the K train images whose IMAGE is closest to the query image.
  rag_i2t  the K train captions closest to the query image.
  oracle   the query image's own caption (upper bound). Basically give medgemma the answer already.

Output: data/predictions.jsonl, one line per (condition, qa_id).
Lines already in the file are skipped, so a stopped run continues where it left off.

Run from the repo root: python src/run_eval.py
"""
import json
import time
from pathlib import Path

from ask_medgemma import IMAGES_DIR, MAX_TOKENS, ask, build_prompt
from retrieve import Retriever

DATA_DIR = Path("data")
QA_FILE = DATA_DIR / "qa.jsonl"
PRED_FILE = DATA_DIR / "predictions.jsonl"
SPLIT = "validation"
CONDITIONS = ["none", "rag_i2i", "rag_i2t", "oracle"]
K = 3
LIMIT = None  # questions per condition for a quick try; set to None for the whole split


def load_questions():
    with QA_FILE.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if json.loads(line)["split"] == SPLIT]
    return records[:LIMIT]


def load_done():
    """The (condition, qa_id) pairs that are already in PRED_FILE."""
    done = set()
    if PRED_FILE.exists():
        # read PRED_FILE line by line and add (record["condition"], record["qa_id"]) to done.
        with PRED_FILE.open("r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                done.add((record["condition"], record["qa_id"]))
    return done


def get_contexts(retriever, record, condition):
    """The list of reference captions to put in the prompt for this condition."""
    # Load the appropriate contexts based on the conditions
    if condition == "none":
        return []
    elif condition == "oracle":
        return [retriever.captions[record["image_id"]]]
    else:
        mode = condition.split("_")[1]
        retrieved_ids = [train_image_id for train_image_id, _ in retriever.retrieve(record["image_id"], k=K, mode=mode)]
        return [retriever.captions[train_image_id] for train_image_id in retrieved_ids]


def main():
    # Load index and questions
    retriever = Retriever()
    questions = load_questions()
    done = load_done()
    print(f"{len(questions)} {SPLIT} questions x {len(CONDITIONS)} conditions, {len(done)} already done")

    # "a" = append: new lines go after the ones from earlier runs.
    with PRED_FILE.open("a", encoding="utf-8") as f:
        for condition in CONDITIONS:
            start = time.perf_counter()
            for i, record in enumerate(questions, start=1):
                # Skip if have already done. Allow resume if fail.
                if (condition, record["qa_id"]) in done:
                    continue

                # get context, build prompt and ask questions
                contexts = get_contexts(retriever, record, condition)
                prompt = build_prompt(record["question"], record["qtype"], contexts)
                answer = ask(IMAGES_DIR / f"{record['image_id']}.jpg", prompt, MAX_TOKENS[record["qtype"]])

                # Write result to predictions.jsonl
                output_record = {
                    "qa_id": record["qa_id"],
                    "condition": condition,
                    "qtype": record["qtype"],
                    "question": record["question"],
                    "answer": record["answer"],
                    "prediction": answer,
                }
                f.write(json.dumps(output_record) + "\n")
                f.flush()

                if i % 100 == 0:
                    print(f"  {condition}: {i}/{len(questions)}", end="\r")
            print(f"{condition}: finished in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
