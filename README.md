# News-Topic-Classification
NLP project for news topic classification using AG News dataset and multiple machine learning models.
NLP project for news topic classification using AG News dataset and Transformer-based models.

## Model Implementation

Two Transformer models were implemented and trained for the news topic classification task:

- DistilBERT
- ALBERT

Both models were trained to classify news articles into four categories: World, Sports, Business, and Sci/Tech.

## Model Training

The following training configuration was used for both models:

- Number of epochs: 3.
- Batch size: 16.
- Learning rate: 2e-5.
- Maximum sequence length: 128.
- Random seed: 42.

The same training, validation, and test datasets were used for both models.

## Model Evaluation

Both models were evaluated using the following metrics:

- Accuracy.
- Precision.
- Recall.
- Macro F1-score.
- Confusion Matrix.
- Error Analysis.

### Evaluation Results

**DistilBERT**
- Accuracy: 92.79%.
- Precision: 92.81%.
- Recall: 92.79%.
- Macro F1-score: 92.78%.

**ALBERT**
- Accuracy: 92.47%.
- Precision: 92.61%.
- Recall: 92.47%.
- Macro F1-score: 92.46%.

## Error Analysis

Error analysis was performed to examine incorrect predictions and identify classification difficulties.

- DistilBERT incorrect predictions: 548.
- ALBERT incorrect predictions: 572.
- Business and Sci/Tech were among the most challenging categories.

## Explainability

LIME (Local Interpretable Model-agnostic Explanations) was used to explain model predictions.

For each model:

- Generated explanations for correctly classified articles.
- Generated explanations for incorrectly classified articles.
- Analyzed important words contributing to the predictions.

## Model Performance and Storage

- DistilBERT training time: 4.78 minutes.
- ALBERT training time: 9.48 minutes.
- DistilBERT model size: 256.12 MB.
- ALBERT model size: 46.76 MB.

## Project Files

The implementation and results are organized as follows:

- `03_distilbert_model.ipynb`
- `04_albert_model.ipynb`
- Performance results for both models.
- Error analysis CSV files.
- LIME explanation HTML files.
- Explainability summary CSV files.
