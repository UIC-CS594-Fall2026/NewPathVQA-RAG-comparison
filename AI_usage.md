# AI usage disclosure

For this coding project, I used Claude Opus 5.5 to help me.

The idea on how to initiate this project is mine alone in coming up with the augmented caption. Claude suggested me with an additional experiment which is the shuffled caption. The reason it gave me was that it will determine if the caption is truely helping, or simply as good as giving any random caption. I think it was a good idea so I added it, especially when I have no knowledge in pathology, so this will help understanding the result a lot.

Other than that, I only asked Claude to generate the backbones (like functions, what do they do, target input and output, etc.) of the steps I proposed to it without any code. I then coded myself and asked Claude to verify and optimize running time if needed. They were mostly cleaning up the code without any major modification of my original code. I verify the code by adding comments myself to reflect my understanding.

Claude also helped me with coming up with a way to measure the precision and recall for open question. I genuinely do not know how this can be done, and I think the number of overlapping words is a fair metric. Finally, it helps me with generate the table in `results`.

Some other small tasks it helped me were:

- Generate the diagram in README.md. I verified it by looking at it myself.
- Find the suitable LLM models that were not trained on PathVQA to use in this experiment. It was a back-and-forth discussion on why it was chosen and I went online to read about medgemma:4b myself and verified that PathVQA was not mentioned in its training process.
