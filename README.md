# CS 594: Vector Databases — Programming Project

**University of Illinois Chicago | Fall 2026**

**Instructor:** A. Asudeh

**Course website:** https://asudeh.github.io/teaching/archive/cs594fall26

# Team information

Team member: Khoi Le - kle539@uic.edu

Machine specs:

- Processor Intel(R) Core(TM) i7-9700 CPU @ 3.00GHz (3.00 GHz)
- Installed RAM 32.0 GB (31.8 GB usable)
- Graphics card NVIDIA GeForce RTX 2070 (8 GB)

# Project: VectorDB + RAG for Pathology and LLM for additional description for PathVQA

Pathology images contain rich visual information but often have limited descriptive metadata.

The goal of this programming project is to investigate whether existing image descriptions, combined with vector similarity search and retrieval-augmented generation (RAG), can provide useful descriptive information about pathology images.

Specifically, for this project, apart from building a RAG system for the original PathVQA dataset to evaluate, I will be using Ollama's Medgemma:4b to add additional description corresponding to each train images. PathVQA do not have description for images, so I will be using the training QAs as the initial description for Medgemma to generate additional description for each images in PathVQA. My main question here is if additional generated information helps with retrieval and answering questions using the PathVQA dataset.

# Overview of the repository

The code should be read/explored in the following order:

- [explore_data.py](src/explore_data.py): The test script I wrote to check the dataset and its structure. I found that the validation set shares 1 image with the train dataset. I simply remove that image with its QA in the validation set since the validation set will be used to evaluate the performance.
- [prepare_data.py](src/prepare_data.py): hash all images and save these images under `data/images`. Due to the large size, the images for this run can be downloaded from [here](https://drive.google.com/file/d/1mDmEjLBNmtdwnpY2AE3yEh8kQdYtBgeV/view?usp=sharing). The QAs are also extracted and saved as [qa.jsonl](data/qa.jsonl)
- [build_captions.py](src/build_captions.py): build the caption for each image by concatenating all the QAs. The result is this [captions.jsonl](data/captions.jsonl)
- [embed_captions.py](src/embed_captions.py): embed the captions, resulting in [caption embedding](data/caption_embeddings.npy) and [caption IDs](data/caption_ids.json)
- [embed_images.py](src/embed_images.py): embed the images, resulting in [image embedding](data/image_embeddings.npy) and [image IDs](data/image_ids.json)
- [retrieve.py](src/retrieve.py): define the Retriever class that build an index on input caption and image embeddings.
- [ask_medgemma.py](src/ask_medgemma.py): functions to pass image and instruction to ask medgemma to generate answer.
- [run_eval.py](src/run_eval.py): functions to evaluate testing set of PathVQA using the original images and captions from QA pairs.
- [describe_images.py](src/describe_images.py): ask medgemma to generate additional captions for every train images. The additional captions can be seen at [this file](data/descriptions.jsonl).
- [build_caption_sets.py](src/build_caption_sets.py): using the generated captions, I either match them with the correct image, or shuffle them to verify if the additional captions really give additional insight on the image. This results in the two new sets of captions [augmented](data/captions_augmented.jsonl) and [shuffle](data/captions_shuffled.jsonl)
- [embed_caption_sets.py](src/embed_caption_sets.py): embed all the two sets of captions we generated, resulting in embedded [augmented](data/caption_embeddings_augmented.npy) and [shuffle](data/caption_embeddings_shuffled.npy).
- [run_eval_stage2.py](src/run_eval_stage2.py): run experiments on the augmented and shuffled embeddings.
- [score.py](src/score.py): evaluate the accuracy, precision, and recall of our 2 stages predictions: [stage1](data/predictions.jsonl) [stage2](data/predictions_stage2.jsonl)

# Dataset and system functionalities:

The dataset I used is [PathVQA](https://huggingface.co/datasets/flaviagiammarino/path-vqa).

- 4,998 pathology images
- 32,799 question-answer pairs
- Derived from pathology textbooks and the Pathology Education Informational Resource (PEIR)

The public dataset do not have any description for each images. Thus, I use the training QAs to generate the description for the images to perform retrieval. For example, for a pair of question answer:

    - Question: where are liver stem cells (oval cells) located?

    - Answer: in the canals of hering

The description of the image is then "where are liver stem cells (oval cells) located? in the canals of hering". If there are multiple QAs, we will separate each description by a newline character ("\n").

Our system embeds the caption (original, augmented, shuffled) and images for indexing. For each QA query, we either perform image2image search (cosine similarity between query image and the image index) or image2text search (cosine similarity between query image and the text index). The search result (retrieved **text** from the index) is then passed to the LLM for answering.

# System Architecture and Implementation/Exception details

Main embedder: [PLIP](https://github.com/pathologyfoundation/plip)

Main LLM to be used for answering and generating additional captions: [medgemma:4b](https://ollama.com/library/medgemma:4b)

For stage 1, I work with what is given in PathVQA. The diagram of the system is the following:

```mermaid
flowchart LR
    subgraph prep["Data preparation"]
        HF[("PathVQA<br/>Hugging Face")] --> DEDUP["Hash images (md5)<br/>drop val/test rows whose image is in train"]
        DEDUP --> QA["QA pairs<br/>question · answer · split"]
        QA --> CAP["Proxy captions<br/>one 'question? answer' line per QA pair"]
    end

    subgraph kb["Knowledge base (train images only)"]
        IMG_EMB["PLIP image vectors"] --> I2I[("FAISS index<br/>i2i")]
        CAP_EMB["PLIP caption vectors<br/>77-token chunks, summed"] --> I2T[("FAISS index<br/>i2t")]
    end
    DEDUP --> IMG_EMB
    CAP --> CAP_EMB

    subgraph ans["Answering (validation questions)"]
        Q["Query image + question"] --> C{"Condition"}
        C -- none --> P["Prompt"]
        C -- "rag_i2i / rag_i2t" --> TOPK["Top-3 train captions"] --> P
        C -- oracle --> OWN["Query image's own caption"] --> P
        P --> MG["MedGemma 4B<br/>Ollama, temperature 0"] --> A["Answer"]
    end
    I2I --> TOPK
    I2T --> TOPK
    A --> S["Scoring<br/>accuracy, precision, recall"]
```

_Figure 1. Overview of the system. PathVQA images and proxy captions form a train-only knowledge base indexed with PLIP and FAISS; for each question, MedGemma answers with no references, retrieved references (i2i or i2t), or the image's own caption (oracle)._

For stage 2, I let medgemma:4b generate additional captions for the train data and index them for retrieval.

```mermaid
flowchart LR
    TI["Train image + its caption"] --> D["MedGemma 4B<br/>describer"] --> DESC["2–4 extra sentences<br/>per train image"]
    DESC --> AUG["Augmented captions<br/>caption + its own description"]
    DESC --> SHU["Shuffled captions (control)<br/>caption + another image's description"]
    AUG --> EMB["Re-embed with PLIP<br/>new i2t index"]
    SHU --> EMB
    EMB --> RAG["Same answering as Stage 1<br/>rag_i2i / rag_i2t"]
```

_Figure 2. Overview of the augmented caption pipeline_

## Prepare the data: prepare_data.py

My system first prepare the data by loading the public `flaviagiammarino/path-vqa` dataset using HuggingFace. Each image is assigned a hash value using Python's `hashlib` to receive an ID, meaning that images mapped to the same ID are the same image. Each image is then saved as `{ID}.jpeg` under `data/images`. In addition, every question/answer was also read and saved under `data/qa.jsonl` containing a list of QA objects:

```json
{
  "qa_id": 0,
  "image_id": "2244e6f61d2c8e21b2ae6f5222f32f6f",
  "split": "train",
  "question": "where are liver stem cells (oval cells) located?",
  "answer": "in the canals of hering",
  "qtype": "open"
}
```

where `qa_id` is the id of the QA pair, `image_id` is the hash value of images, `split` indicating which set does the QA pair belong to, `question` is the question, `answer` is the answer, and `qtype` indicating the question time, either yes/no or open question.

**Note** I figured out that the validation set shares 1 image with the training set. That image and 6 associated QAs were removed.

## Building the caption: build_caption.py

For each image, since PathVQA does not contain captions itself, I treat its QA pairs as the caption themselves. Each QA pair is concatenated and separated with a whitespace. If there are multiple QA pairs for an image, we concatenate and separate them by a newline character ("\n"). The captions are stored under `data/captions.jsonl`. For example,

```json
{
  "image_id": "2244e6f61d2c8e21b2ae6f5222f32f6f",
  "split": "train",
  "caption": "where are liver stem cells (oval cells) located? in the canals of hering\nwhat are stained here with an immunohistochemical stain for cytokeratin 7? bile duct cells and canals of hering\nwhat are bile duct cells and canals of hering stained here with for cytokeratin 7? an immunohistochemical stain\nare bile duct cells and canals of hering stained here with an immunohistochemical stain for cytokeratin 7? yes"
}
```

## Embedding: images and captions

My system embeds images and text using PLIP into 512-dimensional vectors. PLIP is loaded in python using the `transformers` library using the CLIP's loader. This works because PLIP is built on top of CLIP.

### Image Embedding:

The images in JPEG format are feed directly into PLIP to get the embedding. Given my 8GB of GPU RAM, I chose the batch size to be 64 to feed into PLIP.

### Caption Embedding:

A similar procedure to image embedding is implemented for caption embedding with batch size of 64. The addition step here is to divide the caption into chunks that fit into the `MAX_TOKENS` of 77 of PLIP. We always split the description so that it fits into the token limit of PLIP. We implemented a safe guard for line 82 in `src/embed_captions.py`, but it never happens since the longest token we encountered is 67 tokens.

## Retrieval system

Using the embedded vectors of the training images and captions, we use `faiss.IndexFlatIP`. The system I wrote perform cosine similarity search between the query images versus the indexed images (image2image or i2i in the code) or indexed text (image2text or i2t in the code). `faiss.IndexFlatIP.search` method use dot product to find the top k result. In our implementation, we selected k=3, which is standard in retrieval. I have performed L2 normalization, making it a valid cosine similarity search. Then, given the returned IDs, we retrieve the images and return the most similar **text** result to pass to the LLM.

The index method `IndexFlapIP` is a brute-force, but exact index. For this scale of data, this method is sufficient. On the machine I ran on, the retrieval time takes around 0.83s for one query. For faster query time and different datasets/resources, a few other indexing methods might be considered:

- IndexHNSWFlat: use HNSW. Best for speed and accuracy.
- IndexIVFFlat: use k-means clustering to partition vectors into Voronoi cells. This is best for large datasets that create overhead time for HNSW.
- IndexIVFPQ: use product quantization to compress high dimensional vectors into efficient codes by splitting vectors and quantizing them. This is best for massive scale and reducing the RAM.

## LLM for answering questions and generate additional captions: ask_medgemma.py

Our choice of LLM for such tasks is Ollama's Medgemma:4b. The reason is that this is a compact and open model with moderate number of parameters builts by Google for healthcare text and medical image comprehension. The multimodal aspect and size of Medgemma:4b is perfect for our tasks and our resources. In addition, medgemma was not trained/fine-tuned using the PathVQA dataset. Thus, we are safe from the risk of leaking data when testing.

Then, we are free to input any image and/or prompt to ask medgemma to answer or generate captions.

For **answering**, we give medgemma a header:

```
Reference descriptions of similar images (may or may not apply):
```

followed by the retrieved captions, which are concatenated QAs that we discussed. Finally, we give the LLM the query question.

For **generating captions**, we use the following prompt:

```
Below is an expert-written description of this pathology image. It is correct; do not change or repeat it.

Expert description:
{caption}

Write 2-4 additional sentences describing visual features that the expert description does not mention: tissue architecture, cell morphology, nuclear features, staining pattern and colour, and any visible structures. Describe only what is visible. Do not contradict the expert description and do not propose a different diagnosis. Output only the additional sentences.
```

where we can input the caption corresponding to the image. The additionally generated is then appended to the caption from stage 1 for embedding. The reason I chose to append instead of replacing is that the original caption, or QA pairs, contain valid base information. Thus, keeping it gives important information that describe the image. I am just trying to see if additional information helps. Also, I do not have medical knowledge to verify the generated caption, so it is not safe to leave them as the lone description.

# Installation

This project is set up for Windows. For this project, I use [Python 3.11.9](https://www.python.org/downloads/release/python-3119/).

If you plan to only verify my execution, please download the image from this [link](https://drive.google.com/file/d/1mDmEjLBNmtdwnpY2AE3yEh8kQdYtBgeV/view?usp=sharing). Then, extract all the images under `data/images`. The rest of the information should match exactly with the extracted images for verification. Otherwise, please remove all files under `data` to rerun everything.

## Set up virtual environment and activation

```
py -3.11 -m venv .venv
.venv\Scripts\activate
```

## Install pytorch with CUDA

```
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

## Install required packages

```
pip install -r requirements.txt
```

## Environment variable

This step is optional, but it is recommended to add HuggingFace tokens to a `.env` file: `HF_TOKEN=...`

## Install Ollama and Medgemma:4b

Open Windows Powershell. Then, install Ollama by running

```
irm https://ollama.com/install.ps1 | iex
setx OLLAMA_CONTEXT_LENGTH 8192
```

Then, install medgemma:4b by running

```
ollama pull medgemma:4b
```

Verify medgemma by running:

```
ollama run medgemma:4b "hello"
```

## Execution

For stage 1, please run the following:

```
python src/prepare_data.py
python src/build_captions.py
python src/embed_images.py
python src/embed_captions.py
python src/run_eval.py
```

For stage 2, please run the following:

```
python src/describe_images.py
python src/build_caption_sets.py
python src/embed_caption_sets.py
python src/run_eval_stage2.py
```

# Evaluation

We evaluate 8 experiments on the validation set:

- Original i2i: i2i retrieval from the original embedding.
- Original i2t: i2t retrieval from the original embedding.
- Augmented i2i: i2i retrieval from the augmented embedding.
- Augmented i2t: i2t retrieval from the augmented embedding.
- Shuffled i2i: i2i retrieval from the shuffled embedding.
- Shuffled i2t: i2t retrieval from the shuffled embedding.
- none: we simply feed the image and question to medgemma:4b
- oracle: we feed the caption (QA pair) of the query image and question to medgemma:4b. Basically we give it the answer in the description.

We divide the two sets of questions into yes/no and open question to evaluate the accuracy, precision, and recall. For yes/no question, we only get the first word of the answer generated by the LLM to check if it is a yes or a no. For open question, we measure accuracy as exact match of the prediction and the result, while for precision and recall, for each QA pair, we evaluate the number of overlapping words over the answer's total words and target's total word, respectively.

Because of the 1 image that the validation set shares with the training sets, 6 QA pairs were removed from the validation set of PathVQA, resulting in only 6253 QA pairs, with 3121 yes/no questions and 3132 open questions.

The result is the following (copied from [this file](results/scores.md)):

## Yes/no questions (positive class: yes)

| Condition         | Accuracy | Precision | Recall |
| ----------------- | -------- | --------- | ------ |
| none              | 63.1     | 63.4      | 77.2   |
| rag_i2i           | 69.4     | 80.0      | 58.8   |
| rag_i2t           | 57.5     | 73.8      | 34.9   |
| oracle            | 93.9     | 95.1      | 93.7   |
| rag_i2i_augmented | 68.1     | 82.0      | 53.5   |
| rag_i2i_shuffled  | 69.0     | 81.7      | 56.0   |
| rag_i2t_augmented | 55.1     | 73.5      | 28.4   |
| rag_i2t_shuffled  | 57.1     | 74.3      | 33.1   |

## Open questions (precision/recall: word overlap)

| Condition         | Accuracy | Precision | Recall |
| ----------------- | -------- | --------- | ------ |
| none              | 1.4      | 5.8       | 9.5    |
| rag_i2i           | 24.8     | 29.4      | 29.1   |
| rag_i2t           | 6.3      | 9.2       | 9.6    |
| oracle            | 51.5     | 63.4      | 61.2   |
| rag_i2i_augmented | 20.7     | 26.2      | 26.5   |
| rag_i2i_shuffled  | 23.3     | 27.6      | 27.1   |
| rag_i2t_augmented | 5.3      | 8.3       | 9.1    |
| rag_i2t_shuffled  | 4.0      | 6.9       | 7.8    |

As a clear observation, we can see that matching images with texts (i2t) lower all metrics drastically, indicating that the matching between images and texts is not an effective method for retrieval.

Regarding i2i, it is clear that RAG provides an improvement on pathology QA for yes/no question. As we can see, among all i2i RAG methods, having no reference data performs the worst in all metrics we produced. For open question, the impact of RAG is substaintial as rag_i2i performs the best, boosting accuracy from 1.4% to 24.8%, precision from 5.8% to 29.4%, and recall from 9.5% to 29.1%.

Surprisingly, adding additional information hurts the performance for both types of questions. For yes/no question, the new information reduces the accuracy by at most 1.3%. Both the augmented and shuffled information has higher precision and lower recall, indicating that they both are saying less "yes" to questions and they both catch less positive answer. Another interesting observation is that shuffled caption performs better than the matched augmented caption. This means that somehow giving random caption from different images helps that prediction, indicating that the additional generated captions do not help. This is further refined by the result from the open question, where both the augmented and shuffled captions lose to rag_i2i on all metrics, and shuffled still outperforms augmented.

We can safely conclude that on medgemma:4b, PathVQA images and captions (from QA pairs) is still relevant and RAG has shown to be very effective in question answering.

## Limitation

The description for each image is generated from the QA pairs, so it is not entirely fair to ask medgemma to generate additional information based on that. For future works, we can try to get or scrape the original caption of each image from its textbooks and rerun the experiment. We can simply replace the dataset in our system and rerun it.

Only the validation set was evaluated. For a more complete result, I need to run it on the test set as well. I only tested on medgemma:4b. Additional run on other models that were not trained on PathVQA will help us understand better.

# Academic Integrity and LLM Usage

Please see [this file](AI_usage.md)

# Video Recording Demonstration

Please see [this video](https://drive.google.com/file/d/1CRgsqprbmIl17Yrb0E9qt-chfzUKZ3Ru/view?usp=sharing)
