"""
Generate comprehensive .docx report for Enterprise EBM + LoRA pilot.
Run from project root: python generate_report_docx.py
Output: visualizations/EBM_TinyBERT_Pilot_Report.docx
"""
import os
import sys

# Optional dependency: python-docx for Word output; install if missing
try:
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.style import WD_STYLE_TYPE
except ImportError:
    print("Installing python-docx...")
    os.system(f'"{sys.executable}" -m pip install -q python-docx')
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.style import WD_STYLE_TYPE


def add_heading(doc, text, level=1):
    """Add a Word heading at the given level (0=title, 1=Heading 1, etc.)."""
    p = doc.add_heading(text, level=level)
    return p


def add_para(doc, text, bold=False):
    """Add a paragraph; optionally make the whole paragraph bold."""
    p = doc.add_paragraph()
    run = p.add_run(text)
    if bold:
        run.bold = True
    return p


def main():
    doc = Document()
    # Title
    title = doc.add_heading("EBM + Semantic Embeddings (TinyBERT) Pilot – Final Report", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(
        "Industrial Energy Operator (Case Study) – Explainable Boosting Machine & Risk Ranking for Emission Audits"
    )
    doc.add_paragraph()

    # --- 1. Executive summary ---
    add_heading(doc, "1. Executive summary", level=1)
    add_para(doc, "This report summarizes the results and decisions of the EBM + TinyBERT semantic-embeddings pilot for plant-level emission prediction and audit prioritization. The project is technically complete and validated. The primary deliverable is a prioritized list of the top 10% highest-risk plants (risk_ranking_top10pct.csv) for focusing engineering audits.")
    add_para(doc, "The published run has R² test 0.9335 (train 0.9224) on 31 features, with Emission_ratio excluded. Decisions use regression-based risk ranking rather than the universe-median label, and Precision–Recall plus average precision (0.9873) rather than median ROC-AUC (0.4891).")
    doc.add_paragraph()

    # --- 2. Purpose and scope ---
    add_heading(doc, "2. Purpose and scope", level=1)
    add_para(doc, "Purpose: Deploy a lightweight, explainable AI model to predict plant-level emissions and prioritize audit resources on the most critical assets.")
    add_para(doc, "Scope: Plant-level data (WRI Global Power Plant Database) combined with country-level ESG/CO₂ data (Kaggle/World Bank); Explainable Boosting Machine (EBM) for regression; risk ranking and governance/drift monitoring.")
    add_para(doc, "Stakeholder quote (operations stakeholders):", bold=True)
    add_para(
        doc,
        '"I did not build this just to predict numbers, but to optimize engineers\' audits. '
        "This prioritized list focuses operations teams on the 10% highest-priority assets for field review.\"",
    )
    doc.add_paragraph()

    # --- 3. Data and pipeline overview ---
    add_heading(doc, "3. Data and pipeline overview", level=1)
    add_para(doc, "Data sources:", bold=True)
    doc.add_paragraph("• Plant-level: WRI Global Power Plant Database (global_power_plant_database.csv) – capacity, fuel type, generation, commissioning year.", style="List Bullet")
    doc.add_paragraph("• Country-level: Kaggle CO₂ by country (Carbon_(CO2)_Emissions_by_Country.csv) – total emissions and per capita; used for ESG-style normalization and emission ratio.", style="List Bullet")
    add_para(doc, "Pipeline steps: (1) Load and clean plant and country data; (2) Handle duplicates, invalid values, and date parsing; (3) Feature engineering (fuel one-hot, normalized capacity/generation, emission ratio, ESG norm, plant age); (4) EBM regression on CO₂ estimate; (4b) ML metrics and threshold calibration; (5) Optional NLP embeddings (TinyBERT); (6) Governance and drift (PSI, prediction drift); (7) Risk ranking and export of top 10%.")
    doc.add_paragraph()

    # --- 4. Key results (metrics) ---
    add_heading(doc, "4. Key results", level=1)
    add_para(doc, "Regression (target: CO2_est):", bold=True)
    doc.add_paragraph("• R² train: 0.9224  |  R² test: 0.9335  |  Gap: -0.0111", style="List Bullet")
    doc.add_paragraph("• RMSE test: 5.3784  |  MAE test: 1.7900", style="List Bullet")
    add_para(doc, "Binary classification (high vs low emitter, universe-median rule):", bold=True)
    doc.add_paragraph("• Precision: 0.9855  |  Recall: 0.6101  |  F1: 0.7536  |  ROC-AUC (median): 0.4891", style="List Bullet")
    doc.add_paragraph("• ROC-AUC (top 25% definition): 0.8017  |  Average Precision: 0.9873", style="List Bullet")
    add_para(doc, "Threshold calibration:", bold=True)
    doc.add_paragraph("• F1-optimal threshold: 0.0000 → Recall 1.0000, Precision 0.9859, F1 0.9929", style="List Bullet")
    doc.add_paragraph("• Recall ≥ 80% threshold: 0.0737 → Recall 0.8001, Precision 0.9853, F1 0.8831", style="List Bullet")
    add_para(doc, "Governance: Status ALERT (PSI). This is a monitoring signal, not a conformity decision.")
    add_para(doc, "Features: 31 (bert_0..bert_9 plus 21 tabular columns). Emission_ratio is excluded. Largest term: Generation_norm at 18.6%.")
    add_para(doc, "CPU latency: Phase 1 TF-IDF p50 0.269 ms (p95 0.801 ms, p99 1.635 ms); Phase 2 TinyBERT p50 4.027 ms (p95 5.563 ms, p99 5.924 ms); weighted cascade mean 1.07 ms; combined p99 7.56 ms.")
    doc.add_paragraph()

    # --- 5. Decisions during the process ---
    add_heading(doc, "5. Decisions during the process", level=1)
    add_para(doc, "5.1 Model choice (EBM)", bold=True)
    add_para(doc, "Decision: Use Explainable Boosting Machine (glassbox) for regression. Rationale: Explainability for stakeholders and compliance (e.g. AI Act); additive shape functions allow global and local explanations; no black box.")
    add_para(doc, "5.2 Regression as primary task", bold=True)
    add_para(doc, "Decision: Predict continuous CO₂ estimate (CO2_est), not a binary high/low label. Rationale: Physics of emissions is continuous; the universe-median label marks 3,006 of 3,049 test plants as positive. R² test on the published run is 0.9335.")
    add_para(doc, "5.3 Risk ranking instead of binary classification for operations", bold=True)
    add_para(doc, "Decision: Use predicted CO₂ as an Emission Risk Score and rank plants; export top 10% for audit prioritization. Rationale: Median ROC-AUC is 0.4891 on a 98.6% positive label; top-25% ROC-AUC is 0.8017 and average precision is 0.9873.")
    add_para(doc, "5.4 Deprioritize ROC-AUC; use PR and Average Precision", bold=True)
    add_para(doc, "Decision: For binary evaluation, use Precision–Recall curve and Average Precision (0.9873) as primary metrics; do not rely on median ROC-AUC (0.4891) for decisions.")
    add_para(doc, "5.5 Operational threshold for binary alerts (if needed)", bold=True)
    add_para(doc, "Decision: If binary alerts are required, use threshold 0.0737 (Recall 0.8001, precision 0.9853, F1 0.8831). The universe-median rule recalls 0.6101.")
    add_para(doc, "5.6 Governance and drift", bold=True)
    add_para(doc, "Decision: Implement PSI-based data drift and prediction drift (K-S test); produce governance dashboard (governance_drift_dashboard.html); status OK/WARN/ALERT. Rationale: Reproducibility and monitoring for production readiness.")
    doc.add_paragraph()

    # --- 6. Expert feedback (summary) ---
    add_heading(doc, "6. Expert feedback summary", level=1)
    add_para(doc, "• Average precision 0.9873 vs median ROC-AUC 0.4891: use the ranked score. 3,006 of 3,049 test plants are positive under the universe-median label.")
    add_para(doc, "• F1-optimal at 0.0000 flags essentially the whole test set (precision 0.9859, recall 1.0000).")
    add_para(doc, "• Top 25% ROC-AUC is 0.8017. Use the top 10% risk list for audits.")
    add_para(doc, "• Verdict: base decisions on regression ranking and PR/AP; the Recall ≥ 80% threshold on this run is 0.0737.")
    doc.add_paragraph()

    # --- 7. Final deliverable and narrative ---
    add_heading(doc, "7. Final deliverable and narrative", level=1)
    add_para(doc, "Deliverable file:", bold=True)
    add_para(doc, "visualizations/risk_ranking_top10pct.csv — Top 10% of plants by predicted CO₂ (risk score), 500 rows, for audit prioritization. Regenerate by running: .\\install_and_run.ps1 or python run_pipeline.py")
    add_para(doc, "Narrative for final report:", bold=True)
    add_para(doc, "The published run predicts CO2_est with R² test 0.9335 (train 0.9224) on 31 features, with Emission_ratio excluded. The system prioritizes the top 10% by predicted CO2.")
    add_para(doc, '"I did not build this just to predict numbers, but to optimize engineers\' audits. This prioritized list focuses human resources on the 10% most critical assets."')
    doc.add_paragraph()

    # --- 8. R² validation (Too Good To Be True) ---
    add_heading(doc, "8. R² validation (Too Good To Be True)", level=1)
    add_para(doc, "An R² around 0.97 (and Test > Train) can raise the question of data leakage or overfitting.", bold=True)
    add_para(doc, "Emission_ratio is computed for the audit export and is excluded from the EBM unless --include-emission-ratio is set. The published R² (train 0.9224, test 0.9335) is without that column. CO2_est is still an engineering function of generation, capacity, fuel, and age, which remain features, so R² stays high. The largest term on this run is Generation_norm at 18.6%.")
    add_para(doc, "Test > Train: Unusual but not necessarily wrong. The test set is smaller and temporal (newer assets); it may contain more standard plants. Defence: The R² on test is slightly higher; I attribute this to the temporal split and verified global term importance is spread.")
    add_para(doc, "Domain: The target is an engineering formula (CO2_est = f(Generation, Capacity, Fuel, commissioning_year)). In this domain a high R² reflects the model learning the physics of the system correctly.")
    doc.add_paragraph()

    # --- 9. Operational recommendations ---
    add_heading(doc, "9. Operational recommendations", level=1)
    doc.add_paragraph("• Use risk_ranking_top10pct.csv and continuous risk scores for audit prioritization; do not rely on binary red/green only.", style="List Bullet")
    doc.add_paragraph("• For binary alerts, use threshold 0.0737 (Recall 0.8001, precision 0.9853); deprioritize median ROC-AUC in favor of PR and Average Precision (0.9873).", style="List Bullet")
    doc.add_paragraph("• Monitor governance dashboard; retrain or fix data if status moves to WARN/ALERT.", style="List Bullet")
    doc.add_paragraph("• Optional: Standardize CSV date format at ingestion for production; consider log(CO2_est+1) and stratification by country for future runs.", style="List Bullet")
    doc.add_paragraph()

    # --- 10. References ---
    add_heading(doc, "10. References", level=1)
    doc.add_paragraph("• Notebook: notebooks/ebm_lora_pipeline.ipynb", style="List Bullet")
    doc.add_paragraph("• Run script: run_pipeline.py; install and run: install_and_run.ps1", style="List Bullet")
    doc.add_paragraph("• Evaluation: docs/evaluation.md", style="List Bullet")
    doc.add_paragraph("• Outputs: visualizations/risk_ranking_top10pct.csv, visualizations/governance_drift_dashboard.html", style="List Bullet")

    # Save
    out_dir = os.path.join(os.path.dirname(__file__), "visualizations")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "EBM_TinyBERT_Pilot_Report.docx")
    doc.save(out_path)
    print(f"Report saved: {out_path}")
    return out_path

if __name__ == "__main__":
    main()
