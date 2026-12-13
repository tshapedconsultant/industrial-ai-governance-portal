# Roadmap 2.0: From Pilot to Corporate Standard

While the **v1.0 Pilot** focuses on Governance and Stability, the **v2.0 vision** focuses on Action and Evolution.

**Philosophy: "The path is made by walking"**  
We adopt the mindset that a model is not "finished" at deployment; it must evolve with the business.

> *As the Spanish saying goes: "The path is made by walking." We apply this to our AI lifecycle. The v2.0 roadmap implements Active Learning, meaning the model doesn't just predict; it learns by walking alongside the engineers. Every time an operator validates or corrects an alert, the system gets smarter, paving its own road to higher accuracy.*

---

## Phase 1: Short Term (Hardening & Feedback)

*Goal: Close the human feedback loop.*

- **Action:** Implement a "Feedback Button" in the Streamlit dashboard.
- **Tech:** Capture False Positives to retrain the TinyBERT layer dynamically.

*(Additional v1 hardening: ONNX conversion for <5 ms inference on legacy hardware.)*

---

## Phase 2: Mid Term (Causal AI)

*Goal: Move from Descriptive to Prescriptive.*

- **Action:** Integrate **DoWhy** causal inference libraries.
- **Impact:** Instead of just flagging risk, the system will suggest: *"Switching maintenance to Monthly will reduce risk by 15%."*

*(Additional: RAG for policy — connect NLP to the operator technical manuals for exact regulation citations.)*

---

## Phase 3: Long Term (Multimodality & Edge)

*Goal: Physical Validation.*

- **Action:** Cross-reference tabular predictions with **Sentinel-5P** satellite data (methane detection) and deploy quantized ONNX models to offshore Edge gateways.
- **Impact:** Independent physical validation; real-time risk analysis without connectivity at remote industrial sites; integration with the operator's own cloud platform.

---

## Executive Summary Table

| Horizon | Key Technology | Value for enterprise operations | Status |
|--------|----------------|-------------------|--------|
| **Current** | EBM + TinyBERT | Prioritized Audit (Top 10%) | Ready |
| **Q1 (Ops)** | ONNX + Active Learning | False Positive Reduction | Design |
| **Q2 (AI)** | Causal Inference | Maintenance Recommendation | Concept |
| **Q4 (Future)** | Satellite Vision | Methane Leak Detection | R&D |
