"""Program to peek at the PathVQA release on Hugging Face: split sizes, question types,
unique images per split, and images shared between splits."""
import hashlib

import datasets
import dotenv

dotenv.load_dotenv()  # puts HF_TOKEN from .env into the environment to load models

YES_NO = ["yes", "no"]


def hash_image(image_bytes):
    """Hash the raw bytes of an image for grouping"""
    return hashlib.md5(image_bytes).hexdigest()


data = datasets.load_dataset("flaviagiammarino/path-vqa")
print("Columns:", data["train"].column_names)

hashes = {}  # split name -> set of image hashes
for split in ["train", "validation", "test"]:
    # Keep images as raw bytes instead of decoding every one into a PIL image.
    split_data = data[split].cast_column("image", datasets.Image(decode=False))

    # Split yes/no questions from open-ended questions.
    n_yes_no = len(split_data.filter(lambda answer: answer in YES_NO, input_columns=["answer"]))
    print(f"\n{split}: {len(split_data)} QA pairs, {n_yes_no} yes/no, {len(split_data) - n_yes_no} open")

    # Each value of the image column is a dict {"bytes": ..., "path": ...}.
    split_data = split_data.map(lambda image: {"image_hash": hash_image(image["bytes"])},
                                input_columns=["image"])
    hashes[split] = set(split_data["image_hash"])
    print(f"{split}: {len(hashes[split])} unique images")

    if split == "train":
        first = split_data[0]
        print("First train example:", first["question"], "->", first["answer"])

# An image in two splits would let the retriever find the query image itself in the train index.
print("\nImages shared by train and validation:", len(hashes["train"] & hashes["validation"]))
print("Images shared by train and test:", len(hashes["train"] & hashes["test"]))
print("Images shared by validation and test:", len(hashes["validation"] & hashes["test"]))

# Output
# Images shared by train and validation: 1
# Images shared by train and test: 0
# Images shared by validation and test: 0
