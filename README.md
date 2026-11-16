# Multilingual Whisper Parkinson's classifier

XGBoost classifier for Parkinson's disease versus healthy control on diadochokinetic (DDK) speech. The input is a mean-pooled encoder vector from `openai/whisper-large-v3`. Glottal, HuBERT, and other features are not used.

The classifier was trained on the pooled Czech, German, and Colombian Spanish DDK utterances from the thesis experiments (1,038 utterances, 377 speakers). Label `A` is Parkinson's disease and label `C` is healthy control. Speaker-grouped cross-validation on that pool selected `n_estimators=400`, `max_depth=3`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=1.0` (inner ROC AUC 0.80). The saved file is that XGBoost refit on every labeled utterance. The thesis reports nested cross-validation scores for this same setup, not the training score of the saved file.

Nested cross-validation on Whisper features only (XGBoost, threshold 0.5):

| Scope | Utterance ROC AUC | Speaker ROC AUC | Utterance F1 | Speaker F1 |
| --- | --- | --- | --- | --- |
| Pooled | 0.81 ± 0.06 | 0.81 ± 0.05 | 0.75 | 0.77 |
| Czech | 0.76 ± 0.14 | 0.80 ± 0.17 | 0.64 | 0.69 |
| German | 0.79 ± 0.11 | 0.81 ± 0.10 | 0.81 | 0.77 |
| Spanish | 0.84 ± 0.09 | 0.90 ± 0.13 | 0.75 | 0.84 |

## Score a feature table

`predict.py` reads a CSV that already contains `whisper_0` ... `whisper_1279` and writes `probability_pd` (probability of label `A`) and `predicted_label` (`A` if the probability is at least 0.5, otherwise `C`). Any other columns are ignored as features. `file_name`, `speaker`, `label`, `task`, and `language` are copied into the output when present.

```bash
pip install -r requirements.txt
python predict.py --features features.csv --output predictions.csv
```

## Build the same features from audio

The training vectors are the mean of the final encoder hidden states of `openai/whisper-large-v3` at 16 kHz. `extract_whisper_features.py` writes that table for one or more wav files.

```bash
pip install -r requirements-extract.txt
python extract_whisper_features.py --wav utterance.wav --output features.csv
python predict.py --features features.csv --output predictions.csv
```

## Retrain

Training reads the three thesis feature tables and writes `model/xgb_whisper_pooled.joblib` plus `model/metadata.json`.

```bash
python train_xgb.py \
  --czech-csv features_Czech_whisper_DDK.csv \
  --german-csv features_German_whisper_DDK.csv \
  --spanish-csv features_Colombian_whisper_DDK.csv
```

Those tables are not included here. Each row needs `speaker`, `label` (`A` or `C`), and `whisper_0` ... `whisper_1279`.
