# BERT in This Project – Explained

This document explains what BERT is, which variant we use (TinyBERT), and how it is used in the Industrial AI governance pipeline and app. All content is in English.

**Note:** This pilot uses **frozen** TinyBERT embeddings (feature extraction only). It does not train LoRA adapters. `docs/roadmap_v2.md` does not add LoRA. PCA, when embeddings are enabled, is fit on the training split only.

---

## 1. What is BERT?

**BERT** (Bidirectional Encoder Representations from Transformers) is a neural network that turns **text** into **vectors** (embeddings). It is a bidirectional transformer for natural language understanding.

- **Input:** A string (e.g. *"Gas plant 500 MW United States"*).
- **Output:** A fixed-size vector that captures the **meaning** of the text (semantics), not just keywords.
- **How it works:** The text is split into **tokens** (words or subwords). Each token gets a contextual representation by looking at **all** other tokens (bidirectional). The model was pre-trained on huge text corpora (e.g. Wikipedia, books) to predict masked words and next sentences, so the resulting vectors are good for many downstream tasks.

In this project BERT is only a feature extractor. The weights stay frozen. The embedding vector is reduced with a training-fit PCA and passed to the EBM.

---

## 2. Why TinyBERT (and not full BERT)?

**Full BERT-base** has ~110M parameters and 768-dimensional embeddings. It is heavy for CPU and for “green AI” goals.

We use **TinyBERT** (public checkpoint `prajjwal1/bert-tiny`):

- **Small:** ~4.4M parameters; 2 encoder layers; **128-dimensional** output (hidden size 128).
- **CPU-friendly:** Runs on CPU without GPU; suitable for edge or low-power deployment.
- **Pre-trained:** Same type of pre-training as BERT (masked LM, etc.), so it still gives **semantic** embeddings, just with less capacity than BERT-base.

Trade-off: TinyBERT is less expressive than BERT-base, but for our use (plant descriptions, fuel, capacity, country) it is enough to add useful signal to the EBM without blowing up compute or carbon footprint.

---

## 3. How we use BERT in the pipeline

### 3.1 Text we embed

We build **one text per plant** from structured fields (no separate document corpus):

- If the dataset has an `esg_policy` (or similar) column, we use that.
- Otherwise we **concatenate:** plant name + fuel + capacity (e.g. *"500 MW"*) + country.

Example: *"Coal Plant Alpha Coal 1200 MW CHN"*.

So “BERT” here is used on **short, structured-style text** (plant identifier + key attributes), not on long reports. For long reports you would use the same pipeline (same model, same PCA) but pass the report text instead.

### 3.2 CLS token = sentence embedding

BERT adds a special **[CLS]** token at the start of the sequence. It is common to use the **hidden state of that token** (after the last layer) as a single vector representing the **whole sentence**.

- **Code:** We take `outputs.last_hidden_state[:, 0, :]` — i.e. the first position (CLS) for each sample.
- **Shape:** (n_plants, **128**) — one 128-dimensional vector per plant.

So each plant is described by 128 numbers that encode the semantics of its text (name, fuel, capacity, country).

### 3.3 PCA: 128 → 10 (bert_0 … bert_9)

We do **not** feed 128 dimensions into the EBM directly (too many, noisy, slow).

- We run **PCA** on the 128-dimensional embeddings. The PCA is fit on training rows only, then applied to the test set and to full-universe scoring.
- We keep **10 components** and call them **bert_0, bert_1, …, bert_9**.
- These 10 columns are **numeric features** like any other; the EBM gets tabular features + these 10.

So:

- **BERT** → 128-dim vector per plant (semantic embedding).
- **PCA** → 10-dim vector per plant (bert_0..bert_9).
- **EBM** → uses these 10 plus 21 tabular columns (31 features in total) to predict the engineering proxy `CO2_est`. `Emission_ratio` is not included unless `--include-emission-ratio` is set. On the published run the largest term is `Generation_norm` at 26.6%. Hold-out metrics and CPU latency are in [evaluation.md](evaluation.md). The text the encoder sees in training is a structured plant string, not a maintenance report.

The fitted **PCA object** is saved as `visualizations/pca_adapter.joblib` so the **same** transform is used at training time and in the Streamlit app (Screening Scenario Simulation).

---

## 4. Where BERT appears in the pipeline

| Step | What happens |
|------|----------------------|
| 1 | Build text column (name + fuel + capacity + country) per plant. |
| 2 | Load TinyBERT tokenizer and model (`prajjwal1/bert-tiny`). |
| 3 | For each text: tokenize → forward pass → take CLS hidden state → (n, 128). |
| 4 | Fit PCA(128 → 10) on the training rows only; transform every row to bert_0..bert_9. |
| 5 | Save PCA as `pca_adapter.joblib`; add bert_0..bert_9 to the feature matrix. |
| 6 | EBM is trained on tabular features + bert_0..bert_9. |

If you run with **`--skip-embeddings`**, steps 2–5 are skipped and the EBM uses only tabular features (no bert_* columns).

---

## 5. How the app uses BERT (Screening Scenario Simulation)

In the Streamlit app, the **Screening Scenario Simulation** tab lets the user type free text (e.g. *"Gas plant 500 MW United States"*).

- The app loads the **same** TinyBERT model and the **same** PCA adapter (`pca_adapter.joblib`) as in the pipeline.
- User text → tokenize → BERT forward → CLS 128-dim → **PCA.transform** → 10 numbers (bert_0..bert_9).
- The app builds a row with these 10 values plus **median defaults** for the other EBM features (Capacity_norm, Fuel dummies, etc.) and calls **EBM.predict**.
- So the “live” prediction uses the **same** BERT → PCA → EBM path as in training; only the text is new, the rest is fixed at training medians (disclaimer in the app: partial inputs, screening only).

---

## 6. Summary table

| Topic | Detail |
|--------|--------|
| **Model** | TinyBERT (`prajjwal1/bert-tiny`), 128 hidden dims, 2 layers, ~4.4M params. |
| **Input** | One text per plant: name + fuel + capacity + country (or esg_policy if present). |
| **Output (raw)** | 128-dimensional vector per plant (CLS token, last hidden state). |
| **Output (for EBM)** | 10 PCA components: bert_0 … bert_9. |
| **Saved artifact** | `visualizations/pca_adapter.joblib` (same PCA for train and app). |
| **Role** | Semantic text features for the EBM; lightweight, CPU-friendly, explainable via EBM term importance (e.g. bert_5, bert_8). |

---

## 7. References

- Pipeline: `run_pipeline.py` — `get_lightweight_embeddings`, `build_text_column`, `run_embeddings_and_pca`.
- App: `app.py` — Screening Scenario Simulation tab, `_load_bert()`, PCA.transform then EBM.predict.
- TinyBERT checkpoint: [prajjwal1/bert-tiny](https://huggingface.co/prajjwal1/bert-tiny).
- General BERT: Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019.
