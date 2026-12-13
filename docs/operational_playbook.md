# Industrial AI Governance: Operational Playbook

**Scope.** This is a reusable Industrial AI Governance standard. The examples below are offshore assets and predictive maintenance. This repository applies the same ideas to a public-data emission-risk pilot (WRI plants, glass-box EBM).

**Current implementation:** Public-data industrial exposure ranking and explainable governance prototype.

**Production architecture roadmap:** Deterministic screening, operational data integration, real-time monitoring, safety controls, and human-authorised interventions. The sections below are that roadmap.

The pilot code implements the temporal split, train-only preprocessing, EBM ranking, and a PSI dashboard (`run_pipeline.py`: warn 0.15, alert 0.25). It does not implement SCADA interlocks, conformal prediction, the `enterprise-ops` rollback CLI, or the sign-off block at the end of this file. Those items are the target standard, not features of this repo. This is not an EU AI Act conformity decision.

**Example system in the standard:** tabular AI for predictive maintenance  
**Version:** 1.0 (reference standard)  
**Severity level in the standard:** high (industrial safety critical)

---

## 1. Core Mandate: "Zero Harm, Governed Operations"

All AI systems deployed on the operator's assets must adhere to the **Double-Lock Principle**:

- **Safety Lock:** No model output can override a safety system (SCADA) without human confirmation. No automatic actuation (e.g. setpoint change) from model output; operator must confirm in SCADA/UI within the defined SLA or alert escalates.
- **Sustainability Lock:** Models must prove "frugality" (low energy cost) compared to deep learning baselines.

---

## 2. Architecture Standards (The "White Box" Rule)

To ensure auditability in regulated deployments (e.g. EU AI Act where applicable), "Black Box" models are prohibited for critical maintenance prediction.

- **Primary Model:** Explainable Boosting Machine (EBM).
  - **Requirement:** Global and Local feature contribution graphs (SHAP/LIME equivalent) available for every inference.
- **Uncertainty Wrapper:** Conformal Prediction.
  - **Requirement:** Outputs must include a confidence interval. **Specification:** Conformal Prediction (classification: marginal coverage 90%; regression: prediction intervals). Example: "Failure probability 85% ± 5%" means 90% coverage of the true outcome over a rolling 7-day window. Alternatively, **Expected Calibration Error (ECE) < 0.05** may be used where applicable.
- **Compute Budget:** Training must run on CPU standard instances. GPU usage requires VP-level waiver.

---

## 3. Lifecycle Guardrails & RACI Matrix

Who does what, and when do we stop.

| Phase | Gate / Check | Success Metric (Threshold) | RACI Owner |
|-------|--------------|----------------------------|------------|
| Data Prep | Distribution Audit | >95% overlap with historical asset states (KS-test). | Data Steward |
| Training | Physical Plausibility | Monotonicity constraints respected (e.g. higher temp ⇒ higher risk). Document constraints in Model Card. | Lead ML Eng |
| Green Gate | Eco-Audit | Inference cost < 0.05 kWh per 1k predictions. Measured on staging (CPU-only); report kWh via agreed tool/meter. Training: report total kWh per run in Model Card. | Sustainability Officer |
| Deploy | Calibration Test | Brier score < 0.1 (predicted probs match observed reality), or ECE < 0.05. | Asset Manager |
| Monitor | Drift Detection | **Example PSI tiers for this standard:** PSI < 0.1: OK; 0.1–0.2: WARN (review within 48 h); > 0.2: ALERT (suspend or VP waiver). The emission-risk pilot uses 0.15 / 0.25 in code. | MLOps Eng |
| Any | Go/No-Go dispute | Escalation: Head of Digitalisation (final say); VP waiver for GPU/compute exceptions. | Head of Digitalisation |

---

## 4. Operational Protocols (The "Kill Switch")

### A. The "Stop" Criteria (Automatic Suspension)

The model endpoint enters **SUSPENDED** state automatically if:

- **Input Drift:** Per-feature KS or 2σ vs. training baseline; recomputed every 1 h. Sensor data varies by >2σ from training baseline for **6 consecutive hours**.
- **Uncertainty Spike:** Average prediction confidence drops below 70% for a 24-hour window.
- **Physical Violation:** Model predicts "Safe" while sensors report vibration **above ISO 10816** (or asset-specific limit defined in Model Card). Model must not output "Safe" when any safety sensor exceeds limit.

### B. Rollback Procedure

If a model is suspended, the MLOps pipeline executes the following immediately:

**Emergency Rollback Protocol**

```
enterprise-ops model rollback --asset="Compressor_Alpha" --target="previous_stable_v1" --reason="Drift_Alert"
```

(or equivalent API/runbook step)

- **Notification:** Automatic email/SMS to the Asset Manager and Lead ML Engineer.
- **Re-enable:** Who can re-enable after rollback? **Lead ML Engineer + Asset Manager** joint sign-off; post-mortem within 5 business days.

---

## 5. Regulatory Compliance (example: EU AI Act mapping)

| Regulatory Article | Technical Implementation |
|-------------------|---------------------------|
| **Transparency (Art. 13)** | **Model Card:** A live JSON document accessible via API detailing training data lineage, date range, feature list, known limitations, and CO2 footprint. API returns Model Card version with every prediction. |
| **Human Oversight (Art. 14)** | **Advisory Loop:** The model sends alerts to the dashboard. It cannot execute a shutdown command. A human operator must press the "Confirm" button. Audit log of confirmations retained for defined retention period (e.g. 12 months). |
| **Robustness (Art. 15)** | **Adversarial Testing:** Pre-deployment stress tests with simulated sensor failures (nulls, spikes, noise). |

---

## 6. Deployment Checklist (The "Go/No-Go")

- [ ] **Data:** Training data includes at least 3 years of history covering all seasons.
- [ ] **Explainability:** Top 3 contributing features verified by a Senior Mechanical Engineer.
- [ ] **Sustainability:** Carbon footprint (kWh × grid emission factor, e.g. kg CO2e/kWh) calculated and logged in the corporate ESG dashboard with run ID and asset.
- [ ] **Fallback:** Hard-coded "Safe Mode" heuristics are active if the model API fails.
- [ ] **Model Card:** Monotonicity constraints and "Do not use if" conditions documented in Model Card.

---

## 7. Next Steps: Pilot Execution

To move from concept to **Month 3 Pilot**:

- **Week 1:** Initialize the Model Card for the specific asset (e.g. Gas Turbine B).
- **Week 2:** Conduct the Physical Plausibility Workshop with site engineers to define monotonicity constraints. Document constraints in Model Card (e.g. "Temp ↑ ⇒ risk ↑"); EBM config enforces these.
- **Week 4:** Deploy **Shadow Mode** (predictions generated but not shown to operators) to measure Brier score (or ECE). Minimum shadow duration: **2 weeks**; Brier/ECE computed on held-out period before Go-Live.

---

**Approved By:** ____________________ (Head of Digitalisation)  
**Date:** ____________________
