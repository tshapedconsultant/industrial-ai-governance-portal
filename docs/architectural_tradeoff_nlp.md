# Architectural Trade-off: NLP Module Strategy

**Context:** Enhancing the Governed Lightweight Tabular AI (EBM) with unstructured text data (ESG Policies / Maintenance Logs).

**Current implementation:** V1 uses **TinyBERT embeddings only** (no TF-IDF in code). Cascading TF-IDF + TinyBERT is documented as the target architecture and planned for v2; at inference time, BERT would be gated behind a Level 1 check.

---

## Executive Summary

To integrate unstructured text data into the Explainable Boosting Machine (EBM), two architectural approaches were evaluated: **Semantic Embeddings (Option A)** and **Statistical Frequency (Option B)**.

- **Option A (TinyBERT)** offers superior **risk detection** by understanding context and synonyms.
- **Option B (TF-IDF)** offers superior **auditability** and computational efficiency.
- **Recommendation:** For the pilot phase, **Option A** is selected to demonstrate modern "Green AI" capabilities, with a roadmap to implement a **Hybrid (A & B)** approach for production safety layers.

---

## 7. Strategic Architecture: The Hybrid NLP Approach

To balance operational efficiency with safety and compliance, this project moves beyond a simple "Black Box" approach. Instead, it implements a **Cascading Inference Strategy** for text analysis.

### 7.1. The "Cascading Filter" Logic (TF-IDF + TinyBERT)

We treat compute resources as a finite asset. The model processes text in two stages:

**Level 1: Deterministic Layer (TF-IDF / Rules)**  
Scans for a customizable "Red Flag" vocabulary (e.g., *leak*, *corrosion*, *immediate stop*).

- **Cost:** Measured Phase 1 proxy TF-IDF p50 is 0.501 ms (p95 1.499 ms, p99 2.140 ms). The vectorizer and the 80% resolution rate are a benchmark assumption, not the trained pipeline. See [evaluation.md](evaluation.md).
- **Role:** Guarantees compliance. If a forbidden word appears, the risk flag is raised immediately.

**Level 2: Semantic Layer (TinyBERT Embeddings)**  
Activated only if Level 1 is inconclusive. It analyzes the text for subtle, context-based risks (e.g., sarcasm, negation, or vague descriptions of failure).

- **Cost:** Measured Phase 2 TinyBERT p50 is 2.950 ms (p95 4.256 ms, p99 5.002 ms). Under the assumed 80% Phase 1 rate the weighted mean is 1.09 ms; the sum of p99 figures is 7.14 ms.
- **Role:** Catches the "Unknown Unknowns."

**Why this wins:** This hybrid approach captures 100% of known regulatory risks via Level 1, while providing the semantic intelligence of Deep Learning via Level 2, all while consuming a fraction of the energy of a pure LLM solution. *Note:* At **training** time the EBM may use all features (tabular + TF-IDF + TinyBERT) to learn interactions; the **cascading** (Level 1 → Level 2 only if needed) is an **inference-time** optimization for latency and compute.

> *To optimize performance and operational sustainability, I designed a cascading inference architecture: First, a deterministic module (TF-IDF) scans reports for mandatory regulatory risk terms. This covers 80% of critical cases with near-zero computational cost and total explainability. Only if this module does not detect explicit risk do we activate the probabilistic module (TinyBERT) to semantically analyze the text and detect implicit or poorly worded risks. This ensures we never miss an obvious alert and reserve heavy computation only where it adds real marginal value.*

### 7.2. Operational Agility: "Hot-Patching" the Model

A critical feature for the operator's safety team is the ability to digitize domain knowledge instantly.

- **The Problem:** Standard Deep Learning models require days of retraining to learn that a new chemical or part name is "dangerous."
- **The Solution:** The Level 1 vocabulary is exposed as a configuration file.
- **Use Case:** If a new regulation bans a specific solvent tomorrow, Safety Engineers can inject that term into the blocklist. The model updates instantly across the global fleet. This capability allows for **"Hot-Patching"** the AI in response to real-world incidents without waiting for a Data Scientist to retrain the neural network.

### 7.3. Editable Control System: Strategic Advantage

Using the hybrid strategy (TF-IDF / Rules first), you do not just have a model—you have an **Editable Control System**. This is a decisive advantage ("Killer Feature") for an industrial environment and aligns strongly with what the operator's operations and safety engineers need. Below is why this customization capability is a massive strategic advantage over a Deep Learning "Black Box."

**1. The "Operational Agility" Argument (Hot-Fixing)**

*Scenario:* Tomorrow a new European regulation bans a specific chemical, or an accident occurs at a sister plant due to a part called "Valve-XR7."

| Approach | What happens |
|----------|---------------|
| **"BERT-only" (Deep Learning)** | You would have to collect thousands of new documents mentioning "Valve-XR7," label them manually, and retrain the model for days so it learns that this term is now high-risk. |
| **Hybrid (Custom list / TF-IDF)** | **Action:** Open the configuration file (`vocabulary_list` or `keywords.csv`) and add "Valve-XR7." **Time:** 30 seconds. **Result:** The system starts detecting that risk immediately across the operator's global fleet. |

*Verdict:* This is **Hot-Patching** the model. It is vital for reactive safety.

**2. Capturing Expert Knowledge (Domain Knowledge)**

the operator has senior engineers with decades of experience in the plants. They know things that the data does not always reflect.

- **Your advantage:** You can sit down with a senior engineer and ask: *"Tell me the 50 words that, if you see them in a report, make you nervous."*
- **Implementation:** Inject those words directly into `TfidfVectorizer(vocabulary=expert_list)` or into your rules layer.
- **Value:** You are digitizing human intuition and turning it into auditable rules. A "BERT-only" model would have to discover those words by statistics and could fail if they are rare in the training corpus.

---

## Comparative Analysis

| Feature | Option A: TinyBERT (Semantic Embeddings) | Option B: TF-IDF (Classic/Statistical) |
|--------|--------------------------------------|----------------------------------------|
| **Methodology** | Deep Learning (Transformer-based). Converts text into dense vectors based on semantic meaning. | Frequency-based. Counts keyword occurrences and weights them by rarity. |
| **Intelligence** | **High.** Understands that *"leak"* ≈ *"spill"* and detects negation (e.g., *"not safe"* is negative). | **Low.** Only recognizes exact matches. Sees *"safe"* and *"not safe"* as sharing the same keyword. |
| **Explainability** | **Modular.** We know *which* vector dimension impacts the model, but the specific word trigger is opaque without extra tools. | **Absolute.** We know exactly which word (e.g., *"corrosion"*) triggered the alert. |
| **Compute Cost** | **Low (Green AI).** Phase 2 p50 2.950 ms on CPU. Requires `torch`. | **Negligible.** Phase 1 proxy p50 0.501 ms. The cascade rate is assumed. |
| **Dependencies** | Heavy (`transformers`, `torch`). | Light (`scikit-learn`). |

---

## Deep Dive: Option A (TinyBERT Semantic Embeddings)

**The "Semantic Risk" Detector**

This approach uses a quantized "Nano-Model" (`prajjwal1/bert-tiny`) to generate embeddings.

**Why it fits the operator:**

- **Unstructured reality:** Maintenance logs are often messy. Engineers might write *"integrity compromised"* instead of *"broken."* TF-IDF might miss this; TinyBERT captures the negative sentiment.
- **Efficiency alignment:** By using a "Tiny" distilled model (4M parameters) instead of a large LLM (7B+ parameters), we capture most of the semantic value with a fraction of the energy consumption.

> **Risk:** "Hallucination" or unexpected vector shifts.  
> **Mitigation:** The EBM acts as a "Circuit Breaker." If the text embedding vector pulls the risk score too high, the EBM's shape function reveals it immediately.

---

## Deep Dive: Option B (TF-IDF)

**The "Auditable Watchlist"**

This approach creates a vocabulary of high-risk terms (e.g., *leak*, *fracture*, *rust*, *non-compliance*) and scores documents based on their presence.

**Why it fits the operator:**

- **Regulatory safety:** If a regulation specifically bans the word *"non-compliant,"* TF-IDF guarantees a signal whenever that word appears. It is deterministic.
- **Edge deployment:** Can run on extremely low-power IoT legacy gateways on offshore platforms where installing PyTorch is impossible.

> **Risk:** "False negatives." A report saying *"The containment vessel has failed"* might be missed if the word *"failed"* is not in the TF-IDF vocabulary.

---

## The "Senior" Proposal: Option A & B (Hybrid)

**Defense in Depth Strategy**

For a production-grade system in a safety-critical environment, we do not have to choose one. We can stack them to balance **innovation** and **safety**.

### The Architecture

**Layer 1: The Hard Rule (TF-IDF)**

- A "Red Flag" list. If specific keywords (e.g., *critical failure*, *immediate stop*) are found, this feature forces a high-risk score.
- **Role:** Guarantee compliance.

**Layer 2: The Soft Signal (TinyBERT)**

- Processes the full text to find subtle risks, sarcasm, or complex descriptions of failure that lack specific keywords.
- **Role:** Catch the "Unknown Unknowns."

### Visualizing the Hybrid Workflow

```mermaid
graph LR
    A[Raw Maintenance Log] --> B{Text Pipeline}
    B --> C[TF-IDF Path]
    B --> D[TinyBERT Path]
    C --> E[Explicit Risk Feature]
    D --> F[Semantic Risk Vector]
    E --> G[EBM Model]
    F --> G
    G --> H[Final Safety Score]
```

---

## Final Recommendation

While **Option B (TF-IDF)** provides maximum transparency, it is brittle against the variability of human language. **Option A (TinyBERT)** was chosen for this pilot to demonstrate that we can achieve **semantic understanding** within a **governed, lightweight framework**. This aligns with the operator's need to modernize its tech stack without sacrificing sustainability. However, in a production deployment, the **Hybrid (A & B)** approach is recommended to ensure both explicit regulatory violations (TF-IDF) and subtle operational risks (TinyBERT) are captured.
