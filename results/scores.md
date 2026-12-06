# Scores (validation)

6253 questions: 3121 yes/no, 3132 open. All numbers in %.

## Yes/no questions (positive class: yes)

| Condition | Accuracy | Precision | Recall |
|---|---|---|---|
| none | 63.1 | 63.4 | 77.2 |
| rag_i2i | 69.4 | 80.0 | 58.8 |
| rag_i2t | 57.5 | 73.8 | 34.9 |
| oracle | 93.9 | 95.1 | 93.7 |
| rag_i2i_augmented | 68.1 | 82.0 | 53.5 |
| rag_i2i_shuffled | 69.0 | 81.7 | 56.0 |
| rag_i2t_augmented | 55.1 | 73.5 | 28.4 |
| rag_i2t_shuffled | 57.1 | 74.3 | 33.1 |

## Open questions (precision/recall: word overlap)

| Condition | Accuracy | Precision | Recall |
|---|---|---|---|
| none | 1.4 | 5.8 | 9.5 |
| rag_i2i | 24.8 | 29.4 | 29.1 |
| rag_i2t | 6.3 | 9.2 | 9.6 |
| oracle | 51.5 | 63.4 | 61.2 |
| rag_i2i_augmented | 20.7 | 26.2 | 26.5 |
| rag_i2i_shuffled | 23.3 | 27.6 | 27.1 |
| rag_i2t_augmented | 5.3 | 8.3 | 9.1 |
| rag_i2t_shuffled | 4.0 | 6.9 | 7.8 |
