"""Evaluate based on the predictions from the jsonl files"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path("data")
QA_FILE = DATA_DIR / "qa.jsonl"
PRED_FILES = [DATA_DIR / "predictions.jsonl", DATA_DIR / "predictions_stage2.jsonl"]
OUT_FILE = Path("results") / "scores.md"
SPLIT = "validation"

# Display order.
CONDITIONS = [
    "none", "rag_i2i", "rag_i2t", "oracle",
    "rag_i2i_augmented", "rag_i2i_shuffled", "rag_i2t_augmented", "rag_i2t_shuffled",
]


def clean_text(text):
    """Convert all non-character characters to spaces and join"""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def load_questions():
    """Load validation questions"""
    with QA_FILE.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    return [record for record in records if record["split"] == SPLIT]


def load_predictions(question_ids):
    """{condition: {qa_id: prediction text}} for the conditions that answered every question."""
    by_condition = defaultdict(dict)
    for pred_file in PRED_FILES:
        if not pred_file.exists():
            continue
        with pred_file.open(encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                by_condition[record["condition"]][record["qa_id"]] = record["prediction"]

    complete = {}
    for condition, predictions in by_condition.items():
        n_done = sum(qa_id in predictions for qa_id in question_ids)
        if n_done == len(question_ids):
            complete[condition] = predictions
        else:
            print(f"skipping {condition}: only {n_done}/{len(question_ids)} questions answered")
    return complete


def yesno_scores(questions, predictions):
    """Accuracy, precision and recall with "yes" as the positive class.

    Only the first word of each prediction is considered.
    """
    correct = predicted_yes = gold_yes = true_yes = 0
    for q in questions:
        words = clean_text(predictions[q["qa_id"]]).split()
        first_word = words[0] if words else ""
        target = clean_text(q["answer"])
        correct += first_word == target # TP + TN: answer correctly
        predicted_yes += first_word == "yes" # TP + FP: answer positive
        gold_yes += target == "yes" # TP + FN: target positive
        true_yes += first_word == "yes" and target == "yes" # TP: correctly predicted as positive
    return {
        "accuracy": correct / len(questions), # TP + TN / all question asked
        "precision": true_yes / predicted_yes if predicted_yes else 0.0,
        "recall": true_yes / gold_yes if gold_yes else 0.0,
    }


def open_scores(questions, predictions):
    """Exact-match accuracy, and word-overlap precision and recall averaged over questions."""
    correct = precision_sum = recall_sum = 0.0
    for q in questions:
        pred = clean_text(predictions[q["qa_id"]]).split()
        target = clean_text(q["answer"]).split()
        correct += pred == target # TP + TN: answer correctly
        
        # Count the number of common words between prediction and target
        n_common = sum((Counter(pred) & Counter(target)).values())
        
        # Calculate precision and recall based on the overlapping number of words
        precision_sum += n_common / len(pred) if pred else 0.0
        recall_sum += n_common / len(target) if target else 0.0
    n = len(questions)
    return {"accuracy": correct / n, "precision": precision_sum / n, "recall": recall_sum / n}


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows] + [""]


def main():
    # Load questions and predictions
    questions = load_questions()
    predictions = load_predictions([q["qa_id"] for q in questions])
    
    # Split questions by type
    yesno = [q for q in questions if q["qtype"] == "yesno"]
    open_ = [q for q in questions if q["qtype"] == "open"]

    out = [f"# Scores ({SPLIT})", "",
           f"{len(questions)} questions: {len(yesno)} yes/no, {len(open_)} open. All numbers in %.", ""]
    for title, subset, score in [("Yes/no questions (positive class: yes)", yesno, yesno_scores),
                                 ("Open questions (precision/recall: word overlap)", open_, open_scores)]:
        rows = []
        for condition in CONDITIONS:
            if condition in predictions:
                s = score(subset, predictions[condition])
                rows.append([condition] + [f"{100 * s[k]:.1f}" for k in ["accuracy", "precision", "recall"]])
        out += [f"## {title}", ""] + table(["Condition", "Accuracy", "Precision", "Recall"], rows)

    text = "\n".join(out)
    print(text)
    OUT_FILE.parent.mkdir(exist_ok=True)
    OUT_FILE.write_text(text, encoding="utf-8")
    print(f"saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
