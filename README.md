# News Category Classification with Transformers

Fine-tuning and comparing four pretrained Transformer models (DistilBERT, BERT, RoBERTa, and ELECTRA) on 4-class news classification with AG News, including error analysis and an accuracy/cost comparison.

| | |
|---|---|
| **Task** | Classify a news article as World, Sports, Business, or Sci/Tech |
| **Dataset** | [AG News](https://huggingface.co/datasets/ag_news), balanced subset: 8,000 train / 1,600 evaluation |
| **Best result** | BERT-base: **92.19% accuracy, 0.9221 macro-F1** on the [checkpoint-selected evaluation subset](#evaluation-methodology--limitations) |
| **Hardware** | One NVIDIA RTX 4060 Laptop GPU (8 GB) |
| **Stack** | Python, PyTorch, Hugging Face Transformers / Datasets / Evaluate, scikit-learn, pandas, Matplotlib, Seaborn |

## Results

| Model | Parameters (approx.) | Training time | Accuracy | Macro-F1 |
|---|---|---|---|---|
| DistilBERT-base-uncased | ~66M | 3.53 min | 90.50% | 0.9050 |
| BERT-base-uncased | ~110M | 6.59 min | **92.19%** | **0.9221** |
| RoBERTa-base | ~125M | 6.87 min | 91.44% | 0.9141 |
| ELECTRA-small-discriminator | ~14M | 2.08 min | 89.69% | 0.8968 |

These scores come from the same 1,600 articles that were used to pick each model's best epoch, so they are not independent test scores. See [Evaluation Methodology & Limitations](#evaluation-methodology--limitations).

![Accuracy and macro-F1 of the four models](results/bar_chart.png)

*"Test" in the chart titles refers to the 1,600-article evaluation subset. The y-axis starts at 0.85, which magnifies the differences between models.*

### What the results show

- **BERT-base scored highest**, 12 correct predictions ahead of RoBERTa-base (125 vs. 137 errors out of 1,600). With a single training seed, a gap this small does not establish that BERT is the better model.
- **ELECTRA-small was the cheapest to train.** It finished in 2.08 minutes, about a third of BERT's time, and scored 2.5 percentage points lower with roughly one eighth of the parameters.
- **Sports was the easiest class** for every model (F1 0.967 to 0.976). Business was the hardest (F1 0.849 to 0.885).

### Confusion matrices

![Confusion matrices of the four models](results/confusion_matrices.png)

### Efficiency

![Accuracy per million parameters and per training minute](results/efficiency.png)

### Training loss

![Training loss curves over three epochs](results/loss_curves.png)

## Error analysis

- **76 articles were misclassified by all four models.** In 42 of them (55%), the most common wrong prediction swapped Business and Sci/Tech.
- **RoBERTa and ELECTRA make partly different mistakes.** RoBERTa was right and ELECTRA wrong on 65 articles; the opposite happened on 37.
- **Medium-length articles were classified most reliably.** Error rates were 7–9% for 20–50 words and 10–19% for more than 50 words. Articles under 20 words had error rates of 24–31%, but there are only 29 of them.

More figures are in [`results/`](results), including [per-class F1](results/per_class_f1.png), [accuracy by text length](results/text_length_accuracy.png), and [example predictions](results/prediction_examples.png).

## Approach

1. **Stratified sampling:** 2,000 training articles per class from the AG News training split and 400 evaluation articles per class from its test split.
2. **Tokenization:** each model uses its own tokenizer (WordPiece for DistilBERT, BERT, and ELECTRA; BPE for RoBERTa), truncated or padded to 128 tokens.
3. **Fine-tuning:** all four models use the same hyperparameters through the Hugging Face `Trainer`.
4. **Evaluation:** accuracy, macro-F1, per-class precision/recall/F1, confusion matrices, text-length buckets, and errors shared across models.

```python
TrainingArguments(
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    warmup_ratio=0.1,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    seed=42,
)
```

## Evaluation Methodology & Limitations

- **The evaluation subset was also used for checkpoint selection.** The 1,600 articles (`test_tok` in the notebook) were passed to the `Trainer` as `eval_dataset` and scored after every epoch. With `load_best_model_at_end=True` and `metric_for_best_model="accuracy"`, the epoch with the highest accuracy on those articles was kept, and the reported scores were then computed on the same articles.
- **92.19% is therefore a checkpoint-selected evaluation subset score**, not a score on an untouched independent test set, and it may be slightly optimistic. The final epoch was selected for BERT, RoBERTa, and ELECTRA; epoch 2 was selected for DistilBERT.
- **The scores cover a subset.** Training used 8,000 of the 120,000 available training articles and evaluation used 1,600 of the 7,600 test articles, so the numbers are not directly comparable with published AG News results.
- **Each model was trained once with one seed**, so run-to-run variance was not measured.

A stricter setup would select checkpoints on a validation split taken from the training data and score the untouched test articles once.

## Verify the published numbers

The saved labels and predictions are in the repository, so the metrics can be recomputed without a GPU or PyTorch:

```bash
pip install numpy pandas scikit-learn
python scripts/verify_results.py
python -m unittest discover -s tests -v
```

`verify_results.py` recomputes accuracy, macro-F1, per-class scores, confusion matrices, and the 76 shared errors from the prediction files, then compares them with the saved tables. GitHub Actions runs both commands on every push to `main` and on every pull request. This checks that the reported numbers match the saved predictions; it does not retrain the models.

## Run the notebook

```bash
conda create -n news-classification python=3.10
conda activate news-classification
pip install -r requirements.txt
jupyter lab notebook/news_classification.ipynb
```

`requirements.txt` installs CUDA 12.4 builds of PyTorch. Change the index URL at the top of the file for a different CUDA version.

By default the notebook **reuses the saved predictions**, because `results/training_state.json` lists all four models as completed. To retrain them, delete that file before running the notebook. Retraining overwrites the files in `results/` and saves the model weights to `models/`, which is not tracked by Git.

## Project structure

```text
news-category-classification-transformers/
├── .github/workflows/ci.yml        # Recomputes the metrics and runs the tests
├── notebook/
│   └── news_classification.ipynb   # Full pipeline, from sampling to error analysis
├── results/
│   ├── *.png                       # 10 figures
│   ├── metrics_table.csv           # Accuracy, macro-F1, and training time per model
│   ├── per_class_metrics.csv       # Precision, recall, and F1 per class
│   ├── text_length_accuracy.csv    # Accuracy by text length
│   ├── dataset_stats.csv           # Split and class counts
│   ├── *_preds.npy, *_cm.npy       # Predictions and confusion matrix per model
│   ├── *_log.json, *_report.txt    # Training history and classification report per model
│   ├── test_labels.npy             # Evaluation labels
│   ├── test_texts.json             # Evaluation texts
│   └── training_state.json         # Models the notebook treats as already trained
├── scripts/verify_results.py       # Recomputes and checks the published metrics
├── tests/test_results.py           # Unit tests
└── requirements.txt
```

## My Role & Contribution

**Perawis Buranasing (Dew)** developed and ran the full pipeline end to end: stratified dataset sampling, the WordPiece/BPE tokenization pipeline, fine-tuning of the four Transformer models, evaluation, error analysis, and visualizations.

## Academic Context

Course project for ITCS348 Introduction to Natural Language Processing, Faculty of Information and Communication Technology, Mahidol University.

- **Teammate:** Supitsara Tanasarnsukstid
- **Advisor:** Asst. Prof. Dr. Thanapon Noraset
