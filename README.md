# Stroke classification · What does 94% accuracy hide?

In my coursework test set, **960 of 1,022** examples belonged to the majority class. Predicting that class every time would already score **93.9% accuracy**. The random forest with PCA scored 94% but found only 2% of the 62 positive examples.

| Original run | Accuracy | Positive precision | Positive recall | Positive F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 73% | 16% | 76% | 26% |
| Random forest with PCA | 94% | 50% | 2% | 3% |

Logistic regression found more positives at the cost of many false positives. [All eight rounded results](study_metrics.csv) come from the saved notebook reports. This is a retrospective classroom comparison with no clinical validation. Do not use it for medical decisions.

## Architecture

```mermaid
flowchart LR
    A[Local CSV or synthetic rows] --> B[Fixed 80/20 split]
    B --> C[Impute and encode]
    C --> D[Standardize]
    D --> E[PCA at 95% variance]
    D --> F[All features]
    E --> G[Four classifiers]
    F --> G
    G --> H[Holdout metrics and confusion counts]
```

The split uses seed 42 without stratification to follow the notebook. This version fits preprocessing on the training partition only. It uses median imputation and ordinal smoking categories with a fallback for unseen values. The ordering is arbitrary and may affect distance-based models. PCA can retain all six dimensions.

Logistic regression, the 100-tree forest and the decision tree use balanced class weights. The five-neighbor classifier uses uniform votes. A single split gives an uncertain estimate for rare labels. Repeated stratified validation would help measure that uncertainty.

## Run locally

Use a fresh Python 3.11 virtual environment from the repository root.

```sh
python -m pip install -r requirements.txt
python evaluate.py
python -m unittest -v
```

The default demo creates 1,000 fictional rows with an arbitrary label rule. It tests the code path. The original CSV is unavailable here, so demo scores will differ from the historical table.

For a compatible dataset you are allowed to process locally, run `python evaluate.py path/to/data.csv --out reports`. The required headers are `age`, `avg_glucose_level`, `hypertension`, `heart_disease`, `bmi`, `smoking_status` and binary `stroke`. When supplied, `gender` is used only to reproduce the notebook's exclusion of rows labelled Other. This limits representation.

The script writes aggregate scores to `metrics.csv` in the output directory. The last four columns are true negatives, false positives, false negatives and true positives. No person-level records ship with this project.

**Mohammed Yassine BELARBI** · [GitHub profile](https://github.com/Yassine-022)
