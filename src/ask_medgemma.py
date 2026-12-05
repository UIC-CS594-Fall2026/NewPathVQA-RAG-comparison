"""The prompt template and the MedGemma call used by every other script.

Running this file directly asks 5 validation questions with no reference context, as a quick test.
Run from the repo root: python src/ask_medgemma.py
"""
import io
import json
import time
from pathlib import Path

import ollama
from PIL import Image

DATA_DIR = Path("data")
QA_FILE = DATA_DIR / "qa.jsonl"
IMAGES_DIR = DATA_DIR / "images"
MODEL = "medgemma:4b"

# Prompt to medgemma 
HEADER = "Reference descriptions of similar images (may or may not apply):"
INSTRUCTIONS = {
    "yesno": "Answer with exactly one word: yes or no.",
    "open": "Answer with a short phrase. Do not explain.",
}
MAX_TOKENS = {"yesno": 8, "open": 32}


def build_prompt(question, qtype, contexts):
    """Reference block (only if there are contexts), then the question, then the answer format."""
    parts = []
    if contexts:
        blocks = [f"Reference {n}:\n{caption}" for n, caption in enumerate(contexts, start=1)]
        parts.append(HEADER + "\n\n" + "\n\n".join(blocks))
    parts.append(f"Question: {question}")
    parts.append(INSTRUCTIONS[qtype])
    return "\n\n".join(parts)


def as_png_bytes(image_path):
    """The image decoded by PIL and saved again as PNG, in memory (PNG is lossless).
    PNG is better for medgemma. Not sure why but jpeg sometimes cause error in medgemma."""
    buffer = io.BytesIO()
    Image.open(image_path).convert("RGB").save(buffer, "PNG")
    return buffer.getvalue()


def ask(image_path, prompt, max_tokens):
    """Send one image and one prompt to MedGemma and return its answer text."""
    messages = [{"role": "user", "content": prompt, "images": [str(image_path)]}]
    # temperature 0: always pick the most likely token, so the same input gives the same answer.
    options = {"temperature": 0, "num_predict": max_tokens, "num_ctx": 8192}
    try:
        response = ollama.chat(MODEL, messages=messages, options=options)
    except ollama.ResponseError as error:
        # Ollama's image decoder cannot read some of the PathVQA JPEGs and answers 400.
        # PIL can, so send the same pixels re-encoded as PNG instead. Images that Ollama
        # reads fine never get here, so they are sent exactly as before.
        if error.status_code != 400:
            raise
        print(f"\n  re-encoded {Path(image_path).name} as PNG (Ollama could not decode it)")
        messages[0]["images"] = [as_png_bytes(image_path)]
        response = ollama.chat(MODEL, messages=messages, options=options)
    return response["message"]["content"].strip()


def main():
    # Load QA file for validation QAs and ask medgemma.
    with QA_FILE.open("r", encoding="utf-8") as f:
        qa_records = [json.loads(line) for line in f]
    val_records = [record for record in qa_records if record["split"] == "validation"]
    test_records = val_records[:5]

    for record in test_records:
        image_path = IMAGES_DIR / f"{record['image_id']}.jpg"
        prompt = build_prompt(record["question"], record["qtype"], [])

        start = time.perf_counter()
        answer = ask(image_path, prompt, MAX_TOKENS[record["qtype"]])
        seconds = time.perf_counter() - start

        print(f"Q: {record['question']}")
        print(f"  gold: {record['answer']}  |  pred: {answer}  ({seconds:.1f}s)")


if __name__ == "__main__":
    main()
