# QA Fine-Tuning on SQuAD v1.1

This is a Google Colab notebook where I fine-tune a pre-trained BERT model (`bert-base-uncased`) on the Stanford Question Answering Dataset (SQuAD v1.1) to build an extractive question answering system.

## What this notebook actually does

You give the model a paragraph of context and a question about that paragraph, and it points to the exact span of text in the paragraph that answers the question. So for example if the context is "Albert Einstein developed the theory of relativity in the early 20th century" and the question is "Who developed the theory of relativity?", the model returns "Albert Einstein".

This is different from a classification model that just predicts a category. Here the model is predicting two token positions inside the context - where the answer starts and where it ends.

## Steps in the notebook

1. **Setup** - installs transformers, datasets, evaluate, accelerate. Fixes random seed to 42 for reproducibility.

2. **Load and explore SQuAD** - loads the dataset using the Hugging Face `datasets` library and prints out a few sample examples to understand the structure (each example has a question, context, answer text, and answer_start position).

3. **Tokenization and preprocessing** - tokenizes the question-context pairs using the bert-base-uncased tokenizer. Handles two annoying issues:
   - Long contexts get split into multiple overlapping chunks using a sliding window (doc_stride = 128)
   - Character-level answer positions get converted to token-level positions using the offset mapping

4. **Model setup** - loads `bert-base-uncased` with a question answering head on top using `AutoModelForQuestionAnswering`.

5. **Fine-tuning** - trains the model with the Hugging Face `Trainer` API. Hyperparameters from the assignment:
   - 2 epochs
   - batch size 16
   - learning rate 3e-5

6. **Evaluation** - runs predictions on the validation set, post-processes the start/end logits into actual text spans, and computes Exact Match (EM) and F1 scores using the standard SQuAD metric.

7. **Custom examples** - tests the fine-tuned model on a few made-up question-context pairs to see how it generalizes outside the validation set.

8. **Reflection** - short writeup of what I learned, the tricky parts, and my main insights from the project.

## How to run

1. Open the `.ipynb` file in [Google Colab](https://colab.research.google.com/)
2. Go to **Runtime > Change runtime type** and select **T4 GPU**
3. Click **Runtime > Run all**
4. Wait around 30 to 40 minutes for fine-tuning to finish (BERT on SQuAD is slow even on a GPU)

## Notes

- I am training on a subset of 20,000 examples by default to keep the runtime manageable on Colab. You can set `USE_SUBSET = False` to train on the full SQuAD training set (~87k examples) but expect a few hours of training time.
- The notebook uses `warmup_steps=500` and weight decay because they help BERT training converge more smoothly.
- All seeds are fixed (random, numpy, torch) for reproducibility.

## Tools used

- Python 3
- Hugging Face Transformers
- Hugging Face Datasets
- Hugging Face Evaluate
- PyTorch
- Google Colab with T4 GPU

## Author

Md. Shadman Sakib Rahman
