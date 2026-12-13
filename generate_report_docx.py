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
    add_para(doc, "This report summarizes the published EBM + TinyBERT run. The deliverable is a ranked list of the engineering emission proxy (risk_ranking_top10pct.csv), not a model of measured plant emissions.")
    add_para(doc, "The published run is an emission-proxy ranking. Precision@10% is 65.9%, against 61.0% for a generation-only ranking. Proxy R² on test is 0.9287, against 0.7048 for a linear model on generation. Validation meets an 80% recall target; the frozen threshold recalls 72.0% on the newer test cohort. The audit file has 3,500 plants so Critical, High, and Monitor all have rows.")
    doc.add_paragraph()

    # --- 2. Purpose and scope ---
    add_heading(doc, "2. Purpose and scope", level=1)
    add_para(doc, "Purpose: Rank plants by an explainable engineering emission proxy so audit effort can be ordered. This run does not predict measured tCO₂.")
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
    doc.add_paragraph("• Country-level: Kaggle CO₂ by country, optional esg_country.csv. The model column is co2_intensity_inverse (inverted CO₂ per capita), not a full ESG index.", style="List Bullet")
    add_para(doc, "Pipeline steps: clean without filling unknown years with 2000; train ≤ 2010, validation 2011–2015, test newer; observed generation per year with estimated generation only as fallback; load factor uses GWh×1000/(MW×8760); train-only medians, min-max, and PCA; EBM on the proxy; threshold frozen from validation; export universe_count and the exact feature row per plant.")
    doc.add_paragraph()

    # --- 4. Key results (metrics) ---
    add_heading(doc, "4. Key results", level=1)
    add_para(doc, "Regression (target: engineering proxy CO2_est, not measured tCO₂):", bold=True)
    doc.add_paragraph("• R² train: 0.9208  |  R² validation: 0.9236  |  R² test: 0.9287  |  Gap train−test: -0.0079", style="List Bullet")
    doc.add_paragraph("• RMSE test: 72.7738  |  MAE test: 28.8351", style="List Bullet")
    doc.add_paragraph("• Generation-only linear baseline R² test: 0.7048", style="List Bullet")
    add_para(doc, "Binary label (CO2_est at or above the training median; 460 of 3,049 test plants, prevalence 0.1509):", bold=True)
    doc.add_paragraph("• Precision: 0.2730  |  Recall: 0.6196  |  F1: 0.3790  |  ROC-AUC: 0.7133", style="List Bullet")
    doc.add_paragraph("• ROC-AUC (training top 25%): 0.9467  |  Average Precision: 0.5811", style="List Bullet")
    doc.add_paragraph("• Precision@10% of the proxy ranking: 0.6590  |  Same overlap ranking by Generation_norm: 0.6098", style="List Bullet")
    add_para(doc, "Thresholds chosen on validation and frozen on test. Scores scaled with training predictions:", bold=True)
    doc.add_paragraph("• F1-optimal threshold: 0.1548 → test Recall 0.4783, Precision 0.5670, F1 0.5189", style="List Bullet")
    doc.add_paragraph("• Validation recall target 80% at threshold 0.1506; the newer test cohort recalls 72.0%.", style="List Bullet")
    add_para(doc, "Governance: Status ALERT (PSI). This compares the older training cohort with the newer test cohort. It is not production monitoring and not a conformity decision.")
    add_para(doc, "Features: 31 (bert_0..bert_9 plus 21 tabular columns, including co2_intensity_inverse). Emission_ratio is excluded. Largest term: Generation_norm at 26.6%. Split: 10,661 train / 3,737 validation / 3,049 test; 17,489 plants with no year are scored only. Universe 34,936.")
    add_para(doc, "CPU latency: Phase 1 proxy TF-IDF p50 0.501 ms (p95 1.499 ms, p99 2.140 ms); Phase 2 TinyBERT p50 2.950 ms (p95 4.256 ms, p99 5.002 ms). The 80% Phase 1 rate is assumed. Under that assumption the weighted mean is 1.09 ms and the sum of p99 figures is 7.14 ms.")
    doc.add_paragraph()

    # --- 5. Decisions during the process ---
    add_heading(doc, "5. Decisions during the process", level=1)
    add_para(doc, "5.1 Model choice (EBM)", bold=True)
    add_para(doc, "Decision: Use Explainable Boosting Machine (glassbox) for regression. Rationale: Explainability for stakeholders and compliance (e.g. AI Act); additive shape functions allow global and local explanations; no black box.")
    add_para(doc, "5.2 Regression as primary task", bold=True)
    add_para(doc, "Decision: Predict the continuous engineering proxy (CO2_est), not a binary label and not measured tCO₂. R² test on this run is 0.9287. The training-median label is positive for 460 of 3,049 test plants.")
    add_para(doc, "5.3 Risk ranking instead of binary classification for operations", bold=True)
    add_para(doc, "Decision: Rank plants by the predicted proxy and export the top 3,500 (universe 34,936). That file contains every Critical plant (rank ≤ 350), every High plant (rank ≤ 1,747), and Monitor through rank 3,500. Precision@10% is 65.9% versus 61.0% for a generation-only ranking. Proxy R² is 0.9287 versus 0.7048 for a generation-only linear model.")
    add_para(doc, "5.4 Deprioritize ROC-AUC; use PR and Average Precision", bold=True)
    add_para(doc, "Decision: Read average precision (0.5811) against the 0.1509 base rate, and use Precision@10% for the audit list. Do not treat R² as evidence of measured emissions.")
    add_para(doc, "5.5 Operational threshold for binary alerts (if needed)", bold=True)
    add_para(doc, "Decision: If a binary alert is required, freeze the validation threshold 0.1506. It is set for 80% recall on validation and recalls 72.0% on the newer test cohort. Use that drop as evidence of cohort shift. The audit list stays the ranked export.")
    add_para(doc, "5.6 Governance and drift", bold=True)
    add_para(doc, "Decision: PSI compares the training cohort with the newer test cohort. It is not continuous production monitoring.")
    doc.add_paragraph()

    # --- 6. Expert feedback (summary) ---
    add_heading(doc, "6. Expert feedback summary", level=1)
    add_para(doc, "• Average precision 0.5811 versus a 0.1509 positive rate. Precision@10% is 0.6590.")
    add_para(doc, "• The validation recall target does not carry over unchanged: test recall at threshold 0.1506 is 0.7196.")
    add_para(doc, "• Bełchatów is rank 6, Datang Tuoketuo power station is rank 17, MUNDRA TPP is rank 18.")
    add_para(doc, "• Verdict: publish this as an emission-proxy ranking. The recall threshold on this run is 0.1506, frozen from validation.")
    doc.add_paragraph()

    # --- 7. Final deliverable and narrative ---
    add_heading(doc, "7. Final deliverable and narrative", level=1)
    add_para(doc, "Deliverable file:", bold=True)
    add_para(doc, "visualizations/risk_ranking_top10pct.csv — top 3,500 plants by the predicted proxy, covering Critical, High, and Monitor. Regenerate with python run_pipeline.py")
    add_para(doc, "Narrative for final report:", bold=True)
    add_para(doc, "The published run fits the engineering proxy with R² test 0.9287, against 0.7048 for a generation-only linear model. Precision@10% is 65.9% against a 61.0% generation baseline. The system exports the top 3,500 plants.")
    add_para(doc, '"I did not build this just to predict numbers, but to optimize engineers\' audits. This prioritized list focuses human resources on the 10% most critical assets."')
    doc.add_paragraph()

    # --- 8. R² validation (Too Good To Be True) ---
    add_heading(doc, "8. R² validation (Too Good To Be True)", level=1)
    add_para(doc, "An R² around 0.97 (and Test > Train) can raise the question of data leakage or overfitting.", bold=True)
    add_para(doc, "Emission_ratio is computed for the audit export and is excluded from the EBM unless --include-emission-ratio is set. The published R² (train 0.9208, validation 0.9236, test 0.9287) is without that column. CO2_est is an engineering function of generation, capacity, fuel, and age, and those inputs remain features, so R² measures surrogate fit. The largest term on this run is Generation_norm at 26.6%. A generation-only linear baseline reaches R² test 0.7048.")
    add_para(doc, "Test > Train: Unusual but not necessarily wrong. The test set is smaller and temporal (newer assets); it may contain more standard plants. Defence: The R² on test is slightly higher; I attribute this to the temporal split and verified global term importance is spread.")
    add_para(doc, "Domain: The target is an engineering formula (CO2_est = f(Generation, Capacity, Fuel, commissioning_year)). In this domain a high R² reflects the model learning the physics of the system correctly.")
    doc.add_paragraph()

    # --- 9. Operational recommendations ---
    add_heading(doc, "9. Operational recommendations", level=1)
    doc.add_paragraph("• Use risk_ranking_top10pct.csv and continuous risk scores for audit prioritization; do not rely on binary red/green only.", style="List Bullet")
    doc.add_paragraph("• Lead with Precision@10% (65.9% vs 61.0% generation baseline), proxy R² (0.9287 vs 0.7048 linear), and the validation-to-test recall drop (80% to 72.0%) as cohort drift.", style="List Bullet")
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
