"""Stage 2, step 4: answer the validation questions with RAG over the new caption sets.

Conditions (named rag_<mode>_<set>):
  rag_i2i_augmented, rag_i2i_shuffled, rag_i2t_augmented, rag_i2t_shuffled

'none' and 'oracle' are not rerun: the questions and the prompt are the same as in Stage 1,
so the Stage 1 answers for them are reused when scoring.
The i2i conditions run first, because i2i is the stronger retrieval mode.

Output: data/predictions_stage2.jsonl (same line format as predictions.jsonl). Resumable.

Run from the repo root: python src/run_eval_stage2.py
"""
import json
import time
from pathlib import Path

from ask_medgemma import IMAGES_DIR, MAX_TOKENS, ask, build_prompt
from retrieve import Retriever
from run_eval import QA_FILE, SPLIT, get_contexts

DATA_DIR = Path("data")
PRED_FILE = DATA_DIR / "predictions_stage2.jsonl"
# 4 experiments in total: i2i and i2t, each with augmented and shuffled captions
MODES = ["i2i", "i2t"]
SETS = ["augmented", "shuffled"]
LIMIT = None  # questions per condition; None = the whole split


def load_questions():
    questions = []
    with QA_FILE.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["split"] == SPLIT:
                questions.append(record)
    return questions[:LIMIT]


def load_done():
    done = set()
    if PRED_FILE.exists():
        with PRED_FILE.open(encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                done.add((record["condition"], record["qa_id"]))
    return done


def main():
    retrievers = {
        set_name: Retriever(DATA_DIR / f"captions_{set_name}.jsonl",
                            DATA_DIR / f"caption_embeddings_{set_name}.npy")
        for set_name in SETS
    }
    questions = load_questions()
    done = load_done()
    conditions = [(mode, set_name) for mode in MODES for set_name in SETS]
    print(f"{len(questions)} {SPLIT} questions x {len(conditions)} conditions, {len(done)} already done")

    with PRED_FILE.open("a", encoding="utf-8") as f:
        for mode, set_name in conditions:
            condition = f"rag_{mode}_{set_name}"
            start = time.perf_counter()
            for i, record in enumerate(questions, start=1):
                if (condition, record["qa_id"]) in done:
                    continue

                # get_contexts reads the mode from the second part of the name ("i2i" / "i2t").
                contexts = get_contexts(retrievers[set_name], record, condition)
                prompt = build_prompt(record["question"], record["qtype"], contexts)
                answer = ask(IMAGES_DIR / f"{record['image_id']}.jpg", prompt, MAX_TOKENS[record["qtype"]])

                f.write(json.dumps({
                    "qa_id": record["qa_id"],
                    "condition": condition,
                    "qtype": record["qtype"],
                    "question": record["question"],
                    "answer": record["answer"],
                    "prediction": answer,
                }) + "\n")
                f.flush()

                if i % 100 == 0:
                    print(f"  {condition}: {i}/{len(questions)}", end="\r")
            print(f"{condition}: finished in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
