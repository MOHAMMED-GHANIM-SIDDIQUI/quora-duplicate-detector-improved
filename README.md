<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/quora-dark.svg"><img src="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/quora-light.svg" width="100%" alt="Duplicate Questions. Checks whether two questions have the same meaning."></picture>

# Quora Duplicate Question Detector

An NLP app that checks whether two questions have the same meaning. It uses sentence embeddings, text similarity features and an XGBoost classifier.

This is an improved version of [the original project by BIRJUNG](https://github.com/BIRJUNG/-Project--Quora-Duplicate-Question-Detection-with-streamlit). I split the code into modules, pinned the dependencies, redesigned the Streamlit app, and added a retraining pipeline and an option to compare questions with transformer models.

## Results

| Metric | Score |
| --- | ---: |
| Accuracy | 0.8402 |
| Precision | 0.7347 |
| Recall | 0.8879 |
| F1 score | 0.8041 |
| ROC-AUC | 0.9269 |

The decision threshold is 0.40.

## Features

- **Single pair.** Shows the probability, label and similarity details for two questions.
- **Batch.** Scores a CSV with `question1` and `question2` columns and lets you download the results.
- **Transformer comparison.** Uses `BAAI/bge-small-en-v1.5` embeddings, with an optional `cross-encoder/quora-distilroberta-base` model.

## How it works

The classifier uses 777 features: 1 cosine similarity, 8 text features, 384 embedding differences and 384 embedding products.

```mermaid
flowchart TD
    A["Raw Questions"] --> B["Text Cleaning"]
    B --> C["SentenceTransformer Embeddings"]
    C --> D["Cosine Similarity"]
    C --> E["Absolute Embedding Difference"]
    C --> F["Element-wise Embedding Product"]
    B --> G["Lexical Features"]
    D --> H["777 Feature Vector"]
    E --> H
    F --> H
    G --> H
    H --> I["XGBoost"]
    I --> J["Probability"]
    J --> K["Threshold = 0.40"]
    K --> L["Final Label"]
```

## Setup

```bash
git clone https://github.com/MOHAMMED-GHANIM-SIDDIQUI/quora-duplicate-detector-improved.git
cd quora-duplicate-detector-improved
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r streamlit_interface/requirements.txt
streamlit run streamlit_interface/app.py
```

For the full version with the local transformer and XGBoost models:

```bash
pip install -r streamlit_interface/requirements-full.txt
streamlit run streamlit_interface/full_app.py
```

## Retraining

```bash
cd streamlit_interface
python -m quora_duplicate_detector.training_v2 ^
  --data-path ..\data\quora.csv ^
  --output-dir ..\artifacts_v2
```

See [ML_PIPELINE_V2.md](ML_PIPELINE_V2.md) and [MODERN_NLP_UPGRADE.md](MODERN_NLP_UPGRADE.md) for details.

## Project structure

```text
quora_duplicate_detector_improved/
|
|-- README.md
|-- ML_PIPELINE_V2.md
|-- MODERN_NLP_UPGRADE.md
|-- artifacts/
|   |-- metadata.json
|   `-- quora_duplicate_classifier.joblib
|
|-- streamlit_interface/
|   |-- app.py
|   |-- requirements.txt
|   `-- quora_duplicate_detector/
|       |-- config.py
|       |-- paths.py
|       |-- text_features.py
|       |-- features.py
|       |-- inference.py
|       |-- model_assets.py
|       |-- modern_nlp.py
|       |-- features_v2.py
|       |-- evaluation.py
|       `-- training_v2.py
|
|-- Training_phase_with_GPU/
`-- *_Project_Quora_Duplicate_Question_Detection.ipynb
```

The saved model is a `joblib` file, so the pinned dependency versions should be used when loading it.
