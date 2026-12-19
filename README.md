# News Topic Classification (AG News)
https://huggingface.co/salma456/newspulse-roberta


Idea #10 of the AI Skills Projects 2026. We classify news articles (title + description) into four topics, **World, Sports, Business, Sci/Tech**, by fine-tuning six transformer models and comparing them with a TF-IDF + Linear SVM baseline, all on the **same split and the same test set**.

## Dataset

- Source: AG News (Zhang et al., 2015), 120k train / 7.6k test articles.
- **Our variant (shared by all models):** a balanced, cleaned subsample built in `notebooks/00_data_preparation_and_baseline.ipynb`, seed 42.

| Split | Rows | Per class |
|---|---|---|
| train | 20,000 | 5,000 |
| val | 4,000 | 1,000 |
| test | 7,600 | 1,900 |

- Files: `data/processed/{train,val,test}.csv`. Columns: `text, label, label_name, n_words` (test has `text, label, label_name`). Labels: 0 World, 1 Sports, 2 Business, 3 Sci/Tech.
- Cleaning: see the data preparation notebook. No text is shared between train, val and test (checked by assertion in the model notebooks).
- Models are tuned on **val only**; **test is used once** for the final numbers.

## Models

| Model | Owner | Notebook |
|---|---|---|
| TF-IDF + Linear SVM (baseline) | Salma | `notebooks/00_data_preparation_and_baseline.ipynb` |
| BERT-base | Mariam | `notebooks/01_bert_base_model.ipynb` |
| RoBERTa-base | Salma | `notebooks/02_roberta_model.ipynb` |
| DistilBERT | Yassin | `notebooks/03_distilbert_model.ipynb` |
| ALBERT-base-v2 | Yassin | `notebooks/04_albert_model.ipynb` |
| ELECTRA-small | Youssef | `notebooks/05_electra_model.ipynb` |
| DeBERTa-v3-small (full + LoRA) | Youssef Ashraf | `notebooks/06_deberta_model.ipynb` |

## Results (test set, 7,600 articles)

| Model | Acc | Macro-F1 | Errors | Params | Size (MB) | Train (s) | Inference (ms) |
|---|---|---|---|---|---|---|---|
| RoBERTa-base | 0.9357 | 0.9355 | 489 | 124,648,708 | 498.6 | 329.6 | 9.92 |
| BERT-base | 0.9326 | 0.9326 | 512 | 109,485,316 | 438.0 | 332.8 | 9.27 |
| DeBERTa-v3-small (full) | 0.9284 | 0.9283 | 544 | 141,897,988 | 543.67 | 572.8 | 3.84 |
| DistilBERT | 0.9279 | 0.9278 | 548 | 66,956,548 | 256.12 | 286.7 | 1.44 |
| ALBERT-base-v2 | 0.9247 | 0.9246 | 572 | 11,686,660 | 46.76 | 568.8 | 3.29 |
| ELECTRA-small | 0.9171 | 0.9171 | 630 | 13,549,828 | 54.2 | 98.0 | 9.41 |
| TF-IDF + Linear SVM (baseline) | 0.9089 | 0.9086 | 692 | 269,328 | 3.9 | 1.3 | 0.61 |
| DeBERTa-v3-small (LoRA, bonus) | 0.8650 | 0.8648 | 1026 | - | 2.94 | 259.7 | - |

Full table with precision/recall: `docs/results/model_comparison.csv`.

![Macro-F1](docs/results/f1_by_model.png)
![Quality vs size](docs/results/f1_vs_size.png)
![Training time](docs/results/training_time.png)

### Caveats (read before comparing numbers)

- **Training budgets differ.** RoBERTa, BERT and ELECTRA use batch size 32 with a learning-rate search on val (best: 3e-5, 5e-5, 1e-4). DistilBERT and ALBERT use batch 16 and a fixed 2e-5, 3 epochs, no search. DeBERTa uses batch 16 and chose between 2e-5 and 3e-5. All use seed 42 and the same data.
- **Inference time is not measured the same way**: batch-1 GPU for BERT, RoBERTa (includes tokenization) and ELECTRA; batch-of-16 pre-tokenized GPU, divided per sample, for DistilBERT and ALBERT; batched per-article average for DeBERTa; CPU for the baseline. Use these as rough guides, not a ranking.
- Training times come from each member's own run (GPU for the transformers, CPU for the baseline). Re-runs vary by a few seconds, and BERT can pick a different learning rate between runs (its accuracy then moves by about 0.3 points).
- Differences under about 0.5 points (DeBERTa, DistilBERT, ALBERT) are within what a different seed can change; we did not run several seeds.

## Which model is best?

- **Best quality: RoBERTa-base** (93.55 macro-F1, 489 errors), followed by BERT-base. Both are large (440-500 MB) and slow on CPU.
- **Best trade-off: DistilBERT** loses only 0.7 F1 points to RoBERTa with about half the size and the fastest GPU inference. **ALBERT** gets within 1 point at 47 MB but trains twice as long.
- **ELECTRA-small** is the cheapest to train (98 s) but the weakest transformer; it also gives lower confidence on short inputs.
- **The baseline is strong**: TF-IDF + SVM reaches 90.9% in 1.3 s with a 3.9 MB model, only 2.7 points below RoBERTa. Transformers are worth it when those points matter; otherwise the baseline is hard to beat on cost.
- **LoRA** (adapter 2.94 MB) is much smaller than full fine-tuning but 6 points worse in our setting.
- All models confuse **Business vs Sci/Tech** most (per-class F1 around 0.88-0.91, versus about 0.98 for Sports).

## Explainability

LIME explanations for DistilBERT and ALBERT are in `docs/explainability/` (HTML files plus error CSVs with the misclassified articles and their confidence). Each model notebook also lists correct and incorrect examples.

## Setup

```bash
git clone -b dev https://github.com/Samaali1-9/News-Topic-Classification.git
cd News-Topic-Classification
pip install -r requirements.txt
```

Each notebook runs on **Google Colab with a T4 GPU** (Runtime > Change runtime type > T4). It clones this repo, reads the data from `data/processed` and stops with an error if the data is not the cleaned split. Run all cells; the last cell copies the model to Google Drive. Training takes about 2 to 10 minutes per model.

## Trained models

Weights are too large for GitHub. Download them from: **[ADD GOOGLE DRIVE LINK HERE]** and keep one folder per model:

```
AG_News_models/{bert,roberta,distilbert,albert,electra,deberta}/
    config.json, model.safetensors, tokenizer files
```

## Running the demos (bonus)

- **Multi-model GUI** (Gradio, live prediction, compare all models, CSV batch): `python newspulse_multi.py`. Set `MODELS_DIR` to your models folder (in Colab it uses `/content/drive/MyDrive/AG_News_models`).
- **Real-time client** (RoBERTa): `realtime_client.py`.
- **FastAPI** (`api/app.py`): `uvicorn api.app:app` then `POST /predict` with `{"text": "..."}`, or `/predict/compare` for all models.

## Repository structure

```
data/raw, data/processed
notebooks/   one notebook per model, with outputs
models/      saved models (download link above)
docs/results, docs/explainability
api/
requirements.txt
```

## Team

| Member | Work |
|---|---|
| Salma | Data preparation, TF-IDF baseline, RoBERTa, real-time client, multi-model GUI |
| Mariam | BERT-base |
| Yassin | DistilBERT, ALBERT, LIME explainability |
| Youssef | ELECTRA-small, FastAPI, Streamlit app |
| Youssef Ashraf | DeBERTa-v3-small, LoRA |
| [ADD NAME] | [ADD ROLE] |

## Bonus features

Real-time prediction (2), LoRA (1), FastAPI (1), front end (1).

