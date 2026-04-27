"""Build the QA fine-tuning notebook for SQuAD."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md("""# Fine-Tuning BERT for Question Answering on SQuAD v1.1

In this notebook I fine-tune a pre-trained BERT model (`bert-base-uncased`) on the SQuAD v1.1 dataset to build an extractive question answering system.

**Author:** Md. Shadman Sakib Rahman""")

md("""## Introduction

### How is Question Answering different from Classification?

I had only worked with classification problems before this so I had to wrap my head around how QA actually works. In a normal classification task like sentiment analysis you just pick one label from a small set (positive or negative, spam or not spam). The model maps an input to a category and that is it.

QA is pretty different. The model gets a question and a context paragraph and has to find the exact span of text inside the context that answers the question. So instead of outputting one number (the class), it outputs two - where the answer starts and where the answer ends in the context.

The main practical differences I noticed while reading about it:

- Classification gives back one integer (the class). QA gives back two (start and end token positions).
- Classification trains with cross entropy on the class. QA trains with cross entropy on start and end positions separately and averages the loss.
- Classification needs (text, label) pairs. QA needs (question, context, answer_start, answer_text) tuples.
- Classification is graded with accuracy or F1 on class labels. QA uses Exact Match and token-level F1 by comparing the predicted text with the gold answer text.

The model architecture is actually pretty similar in both cases. Both put a small head on top of BERT. Classification puts a linear layer over the [CLS] token, while QA puts a 2-output linear layer over every token (start logit and end logit).""")


md("""---
## 1. Environment Setup""")

code("""# install required libraries
!pip install -q transformers datasets evaluate accelerate""")

code("""# imports
import os
import random
import collections
import time
import numpy as np
import torch

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer,
    default_data_collator,
)
import evaluate

# fixing seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')""")


md("""---
## 2. Load and Explore the SQuAD Dataset""")

code("""# loading SQuAD v1.1
dataset = load_dataset('squad')
print(dataset)""")

code("""# inspecting the structure
print('Train size:     ', len(dataset['train']))
print('Validation size:', len(dataset['validation']))
print()
print('Keys in each example:', list(dataset['train'][0].keys()))""")

code("""# printing a sample example
sample = dataset['train'][0]
print('Question:', sample['question'])
print()
print('Context :', sample['context'][:400], '...')
print()
print('Answers :', sample['answers'])
print('ID      :', sample['id'])""")

code("""# a few more samples to get a feel for the data
for i in [10, 100, 1000]:
    ex = dataset['train'][i]
    print(f"--- example {i} ---")
    print(f"Q: {ex['question']}")
    print(f"A: {ex['answers']['text'][0]}")
    print()""")


md("""---
## 3. Tokenization and Preprocessing

Tokenization for QA was the part that took me the longest to figure out because it has two annoying issues:

1. The context paragraph is often longer than BERT can handle (512 tokens max). To deal with this I use a sliding window with a doc stride, so a long context becomes multiple overlapping chunks instead of getting cut off.

2. The dataset gives us answer positions as character indices in the original text, but the model needs token positions inside the tokenized sequence. The fast tokenizer gives back an offset mapping that I use to convert between the two.""")

code("""MODEL_NAME = 'bert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

MAX_LENGTH = 384
DOC_STRIDE = 128

print(f'Tokenizer: {MODEL_NAME}')
print(f'Max length: {MAX_LENGTH}, doc stride: {DOC_STRIDE}')""")

code("""# preprocessing function for training
# converts each example into one or more features with start_positions and end_positions

def prepare_train_features(examples):
    examples['question'] = [q.lstrip() for q in examples['question']]

    tokenized = tokenizer(
        examples['question'],
        examples['context'],
        truncation='only_second',
        max_length=MAX_LENGTH,
        stride=DOC_STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding='max_length',
    )

    sample_mapping = tokenized.pop('overflow_to_sample_mapping')
    offset_mapping = tokenized.pop('offset_mapping')

    tokenized['start_positions'] = []
    tokenized['end_positions'] = []

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized['input_ids'][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)

        sequence_ids = tokenized.sequence_ids(i)
        sample_idx = sample_mapping[i]
        answers = examples['answers'][sample_idx]

        if len(answers['answer_start']) == 0:
            tokenized['start_positions'].append(cls_index)
            tokenized['end_positions'].append(cls_index)
            continue

        start_char = answers['answer_start'][0]
        end_char = start_char + len(answers['text'][0])

        token_start = 0
        while sequence_ids[token_start] != 1:
            token_start += 1
        token_end = len(input_ids) - 1
        while sequence_ids[token_end] != 1:
            token_end -= 1

        if not (offsets[token_start][0] <= start_char and offsets[token_end][1] >= end_char):
            tokenized['start_positions'].append(cls_index)
            tokenized['end_positions'].append(cls_index)
        else:
            while token_start < len(offsets) and offsets[token_start][0] <= start_char:
                token_start += 1
            tokenized['start_positions'].append(token_start - 1)

            while offsets[token_end][1] >= end_char:
                token_end -= 1
            tokenized['end_positions'].append(token_end + 1)

    return tokenized""")

code("""# preprocessing for validation
# we keep the offset mapping and example_id to map predictions back to original text

def prepare_validation_features(examples):
    examples['question'] = [q.lstrip() for q in examples['question']]

    tokenized = tokenizer(
        examples['question'],
        examples['context'],
        truncation='only_second',
        max_length=MAX_LENGTH,
        stride=DOC_STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding='max_length',
    )

    sample_mapping = tokenized.pop('overflow_to_sample_mapping')

    tokenized['example_id'] = []

    for i in range(len(tokenized['input_ids'])):
        sequence_ids = tokenized.sequence_ids(i)
        context_idx = 1
        sample_idx = sample_mapping[i]
        tokenized['example_id'].append(examples['id'][sample_idx])

        tokenized['offset_mapping'][i] = [
            (o if sequence_ids[k] == context_idx else None)
            for k, o in enumerate(tokenized['offset_mapping'][i])
        ]

    return tokenized""")

code("""# To keep the runtime manageable on Colab I am using a subset of the training data.
# You can set USE_SUBSET = False to train on the full SQuAD training set (~87k examples).
# The full set takes a few hours on a T4 GPU.

USE_SUBSET = True
TRAIN_SAMPLES = 20000

if USE_SUBSET:
    train_raw = dataset['train'].shuffle(seed=SEED).select(range(TRAIN_SAMPLES))
else:
    train_raw = dataset['train']

val_raw = dataset['validation']

print(f'Training on:    {len(train_raw)} examples')
print(f'Validating on:  {len(val_raw)} examples')""")

code("""# applying preprocessing
train_dataset = train_raw.map(
    prepare_train_features,
    batched=True,
    remove_columns=train_raw.column_names,
)

val_dataset = val_raw.map(
    prepare_validation_features,
    batched=True,
    remove_columns=val_raw.column_names,
)

print(f'Training features:   {len(train_dataset)}')
print(f'Validation features: {len(val_dataset)}')""")


md("""---
## 4. Model Setup

Loading `bert-base-uncased` with a question answering head bolted on top. The head is just a linear layer that gives two logits per token - one says how likely the token is to be the start of the answer, the other how likely it is to be the end.""")

code("""model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME)
print(f'Model: {MODEL_NAME}')
print(f'Total parameters: {sum(p.numel() for p in model.parameters()):,}')""")


md("""---
## 5. Fine-Tuning the Model

Going with the hyperparameters the assignment recommends - 2 epochs, batch size 16, learning rate 3e-5. I also added a small warmup and weight decay because they usually help BERT training be more stable.""")

code("""training_args = TrainingArguments(
    output_dir='./qa_output',
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=3e-5,
    weight_decay=0.01,
    warmup_steps=500,
    logging_steps=200,
    save_strategy='no',
    eval_strategy='no',
    seed=SEED,
    report_to='none',
    fp16=torch.cuda.is_available(),
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=default_data_collator,
)

print('Trainer ready')""")

code("""# fine-tuning
t0 = time.time()
trainer.train()
elapsed = time.time() - t0
print(f'\\nTraining took {elapsed/60:.1f} minutes')""")


md("""---
## 6. Evaluation

Evaluating QA is more involved than just calling `accuracy_score`. The model gives back start and end logits but we actually need predicted text spans to compare with the gold answers. So the steps are:

1. Pick the top-k start positions and top-k end positions for each example
2. Map those token positions back to character positions in the original context using the offset mapping
3. Slice the context to get the predicted answer text
4. Run the SQuAD metric to get Exact Match and F1""")

code("""# running predictions on validation set
val_for_pred = val_dataset.remove_columns(['example_id', 'offset_mapping'])
val_for_pred.set_format('torch')

raw_predictions = trainer.predict(val_for_pred)
print(f'Raw predictions shape: {raw_predictions.predictions[0].shape}')""")

code("""# post-processing function
# this finds the best answer span for each example based on the top-k start/end logits

N_BEST = 20
MAX_ANSWER_LENGTH = 30

def postprocess_qa_predictions(examples, features, raw_preds):
    all_start_logits, all_end_logits = raw_preds

    example_id_to_index = {k: i for i, k in enumerate(examples['id'])}
    features_per_example = collections.defaultdict(list)
    for i, feature in enumerate(features):
        features_per_example[example_id_to_index[feature['example_id']]].append(i)

    predictions = collections.OrderedDict()

    for example_index, example in enumerate(examples):
        feature_indices = features_per_example[example_index]
        valid_answers = []
        context = example['context']

        for feature_index in feature_indices:
            start_logits = all_start_logits[feature_index]
            end_logits = all_end_logits[feature_index]
            offset_mapping = features[feature_index]['offset_mapping']

            start_indexes = np.argsort(start_logits)[-1: -N_BEST - 1: -1].tolist()
            end_indexes = np.argsort(end_logits)[-1: -N_BEST - 1: -1].tolist()

            for start_index in start_indexes:
                for end_index in end_indexes:
                    if (
                        start_index >= len(offset_mapping)
                        or end_index >= len(offset_mapping)
                        or offset_mapping[start_index] is None
                        or offset_mapping[end_index] is None
                    ):
                        continue
                    if end_index < start_index or end_index - start_index + 1 > MAX_ANSWER_LENGTH:
                        continue

                    start_char = offset_mapping[start_index][0]
                    end_char = offset_mapping[end_index][1]
                    valid_answers.append({
                        'score': start_logits[start_index] + end_logits[end_index],
                        'text': context[start_char:end_char],
                    })

        if valid_answers:
            best = sorted(valid_answers, key=lambda x: x['score'], reverse=True)[0]
        else:
            best = {'text': '', 'score': 0.0}

        predictions[example['id']] = best['text']

    return predictions""")

code("""# running post-processing
final_predictions = postprocess_qa_predictions(
    val_raw,
    val_dataset,
    raw_predictions.predictions,
)
print(f'Generated {len(final_predictions)} predictions')""")

code("""# computing EM and F1 using the SQuAD metric
metric = evaluate.load('squad')

formatted_predictions = [
    {'id': k, 'prediction_text': v} for k, v in final_predictions.items()
]
references = [
    {'id': ex['id'], 'answers': ex['answers']} for ex in val_raw
]

results = metric.compute(predictions=formatted_predictions, references=references)
print('Validation Results:')
print('=' * 40)
print(f"Exact Match: {results['exact_match']:.4f}")
print(f"F1 Score:    {results['f1']:.4f}")""")

code("""# show a few example predictions vs gold answers
print('Sample Predictions:')
print('=' * 60)
for i in range(5):
    ex = val_raw[i]
    pred = final_predictions[ex['id']]
    gold = ex['answers']['text'][0]
    correct = '[CORRECT]' if pred.strip().lower() == gold.strip().lower() else '[WRONG]'
    print(f"\\nQ: {ex['question']}")
    print(f"   Gold: {gold}")
    print(f"   Pred: {pred}  {correct}")""")


md("""---
## 7. Testing on Custom Examples

Now lets see how the model does on some made up question-context pairs to make sure it actually generalizes outside of the SQuAD validation set.""")

code("""# helper function to run the model on a single question/context
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)
model.eval()

def answer_question(question, context):
    inputs = tokenizer(
        question,
        context,
        return_tensors='pt',
        max_length=MAX_LENGTH,
        truncation='only_second',
        padding='max_length',
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    start_logits = outputs.start_logits[0].cpu().numpy()
    end_logits = outputs.end_logits[0].cpu().numpy()

    start_idx = int(np.argmax(start_logits))
    end_idx = int(np.argmax(end_logits))

    if end_idx < start_idx:
        end_idx = start_idx

    input_ids = inputs['input_ids'][0]
    answer_tokens = input_ids[start_idx: end_idx + 1]
    answer = tokenizer.decode(answer_tokens, skip_special_tokens=True)
    return answer""")

code("""# Custom test 1
question1 = 'Who developed the theory of relativity?'
context1 = 'Albert Einstein developed the theory of relativity in the early 20th century. The theory revolutionized physics and our understanding of space and time.'

print('Question:', question1)
print('Context :', context1)
print('Answer  :', answer_question(question1, context1))""")

code("""# Custom test 2
question2 = 'When did World War II end?'
context2 = 'World War II was a global conflict that lasted from 1939 to 1945. It involved most of the worlds nations and ended with the surrender of the Axis powers in September 1945.'

print('Question:', question2)
print('Context :', context2)
print('Answer  :', answer_question(question2, context2))""")

code("""# Custom test 3
question3 = 'What is the capital of Bangladesh?'
context3 = 'Bangladesh is a country in South Asia. Its capital and largest city is Dhaka, which is located in the central part of the country. The official language is Bengali.'

print('Question:', question3)
print('Context :', context3)
print('Answer  :', answer_question(question3, context3))""")

code("""# Custom test 4 - a multi-sentence context where the answer is in the middle
question4 = 'How many sides does a hexagon have?'
context4 = 'A polygon is a closed shape with straight sides. A triangle has three sides while a square has four. A pentagon has five sides and a hexagon has six sides. An octagon has eight sides.'

print('Question:', question4)
print('Context :', context4)
print('Answer  :', answer_question(question4, context4))""")


md("""---
## 8. Reflection

The biggest takeaway for me is that QA is really a token-level span prediction task, not a classification task, and that flips a lot of the usual ML intuition on its head. The hardest part was the preprocessing because the model needs token positions but the dataset gives character positions, and on top of that long contexts need a sliding window which means one example becomes multiple features. Evaluation was also way more involved than I expected since you cannot just call accuracy - you have to convert logits to text spans and use Exact Match and F1 to compare with the gold answers. After fine-tuning bert-base-uncased even with the modest hyperparameters from the assignment I could see the model genuinely learning to pull out the right spans, which was satisfying. My main takeaway is that the Hugging Face ecosystem makes the surface part easy, but you really need to understand offset mappings and span post-processing to actually get it working end to end. Overall this was a great hands-on introduction to using transformers on a task other than classification.""")

nb['cells'] = cells

nbf.write(nb, 'QA_FineTuning_SQuAD_ShadmanSakibRahman.ipynb')
print('Notebook written.')
print(f'Total cells: {len(cells)}')
