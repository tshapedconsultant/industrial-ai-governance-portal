"""
Generate full .docx with all project .md content plus Streamlit guide.
Run from project root: python generate_full_docx.py
Output: visualizations/Enterprise_EBM_LoRA_Full_Documentation.docx
"""
import os
import re

# Optional dependency: python-docx; install if missing
try:
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
except ImportError:
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-docx"])
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH

# Project root and output directory for the generated .docx
BASE = os.path.dirname(os.path.abspath(__file__))
VIZ_DIR = os.path.join(BASE, "visualizations")
# List of (markdown filename, section title in docx) to include in order
MD_FILES = [
    ("README.md", "Project Overview (README)"),
    ("docs/project_documentation.md", "Project Documentation"),
    ("docs/evaluation.md", "Evaluation – EBM + TinyBERT Pilot"),
    ("docs/operational_playbook.md", "Industrial AI Governance: Operational Playbook"),
    ("docs/ebm_vs_xgboost_shap.md", "Responsible AI: EBM vs XGBoost + SHAP"),
    ("docs/explainability_and_adoption.md", "Explainability and Adoption"),
    ("docs/architectural_tradeoff_nlp.md", "Architectural Trade-off: NLP Module Strategy"),
    ("docs/bert_explained.md", "BERT in This Project"),
    ("docs/roadmap_v2.md", "Roadmap 2.0: Future Improvements"),
]


def add_paragraph_with_bold(doc, line):
    """Add a Word paragraph from a line of markdown; **text** is rendered as bold."""
    p = doc.add_paragraph()
    rest = line.strip()
    while rest:
        m = re.search(r"\*\*([^*]+)\*\*", rest)
        if not m:
            p.add_run(rest)
            break
        start = m.start()
        if start > 0:
            p.add_run(rest[:start])
        run = p.add_run(m.group(1))
        run.bold = True
        rest = rest[m.end():]
    return p


def parse_table_lines(lines, i):
    """Parse markdown pipe table from lines starting at index i; return (list of cell rows, index after table)."""
    rows = []
    while i < len(lines):
        line = lines[i]
        if not line.strip().startswith("|"):
            break
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if cells and not all(re.match(r"^[-:\s]+$", c) for c in cells):  # skip separator row
            rows.append(cells)
        i += 1
    return rows, i


def add_md_table(doc, rows):
    """Add a Word table from a list of rows (each row is a list of cell strings)."""
    if not rows:
        return
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if c < len(table.rows[r].cells):
                table.rows[r].cells[c].text = cell.replace("**", "")
    doc.add_paragraph()


def md_to_docx(doc, content, section_title=None):
    """Convert markdown string to Word: headings (#), paragraphs, bullet lists, blockquotes (>), code blocks, tables (|)."""
    if section_title:
        doc.add_heading(section_title, level=0)
    lines = content.replace("\r\n", "\n").split("\n")
    i = 0
    in_blockquote = False
    blockquote_lines = []
    while i < len(lines):
        line = lines[i]
        raw = line
        stripped = line.strip()
        # Blockquote
        if stripped.startswith(">"):
            if not in_blockquote:
                in_blockquote = True
                blockquote_lines = []
            blockquote_lines.append(stripped.lstrip("> ").strip())
            i += 1
            continue
        else:
            if in_blockquote and blockquote_lines:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Pt(24)
                for bl in blockquote_lines:
                    p.add_run(bl + " ")
                in_blockquote = False
                blockquote_lines = []
        # Headings
        if stripped.startswith("# "):
            doc.add_heading(stripped[2:].strip(), level=0)
            i += 1
            continue
        if stripped.startswith("## "):
            doc.add_heading(stripped[3:].strip(), level=1)
            i += 1
            continue
        if stripped.startswith("### "):
            doc.add_heading(stripped[4:].strip(), level=2)
            i += 1
            continue
        if stripped.startswith("#### "):
            doc.add_heading(stripped[5:].strip(), level=3)
            i += 1
            continue
        # Horizontal rule
        if stripped in ("---", "***", "___"):
            i += 1
            continue
        # Table
        if stripped.startswith("|"):
            rows, i = parse_table_lines(lines, i)
            add_md_table(doc, rows)
            continue
        # Bullet
        if stripped.startswith("- ") or stripped.startswith("* "):
            text = stripped[2:].strip()
            doc.add_paragraph(text.replace("**", ""), style="List Bullet")
            i += 1
            continue
        # Numbered list (simple)
        num_match = re.match(r"^(\d+)\.\s+(.+)$", stripped)
        if num_match:
            doc.add_paragraph(num_match.group(2).replace("**", ""), style="List Number")
            i += 1
            continue
        # Code block (skip fence, add as paragraph with monospace font; straight quotes for copy-paste)
        if stripped.startswith("```"):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_line = lines[i].rstrip()
                # Replace curly/smart quotes so pasted code runs (Word often introduces these)
                code_line = code_line.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
                p = doc.add_paragraph()
                r = p.add_run(code_line)
                r.font.name = "Consolas"
                r.font.size = Pt(9)
                i += 1
            if i < len(lines):
                i += 1
            continue
        # Strip placeholder lines (e.g. [Insert Figure...])
        if stripped.startswith("[Insert ") or stripped.startswith("[insert "):
            i += 1
            continue
        # Empty
        if not stripped:
            i += 1
            continue
        # Mermaid / other (treat as paragraph)
        if stripped.startswith("graph ") or "graph LR" in stripped or "graph TD" in stripped:
            doc.add_paragraph("[Diagram: " + stripped[:80] + "...]", style="Normal")
            i += 1
            continue
        # Normal paragraph
        add_paragraph_with_bold(doc, stripped)
        i += 1
    if in_blockquote and blockquote_lines:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Pt(24)
        for bl in blockquote_lines:
            p.add_run(bl + " ")


def add_streamlit_guide(doc):
    """Append Streamlit dashboard guide section."""
    doc.add_page_break()
    doc.add_heading("Streamlit Guide – Industrial AI Governance Portal", level=0)
    doc.add_paragraph()
    doc.add_heading("What it is", level=1)
    doc.add_paragraph(
        "The Streamlit app (app.py) is an interactive dashboard that shows risk ranking, KPIs, "
        "and the governance drift dashboard. It reads the CSV and HTML outputs produced by the pipeline "
        "and lets auditors filter by fuel type and download the filtered audit report."
    )
    doc.add_heading("How to run", level=1)
    doc.add_paragraph("From the project root:", style="List Bullet")
    doc.add_paragraph("pip install streamlit", style="List Bullet")
    doc.add_paragraph("streamlit run app.py", style="List Bullet")
    doc.add_paragraph(
        "Then open the URL shown in the terminal (e.g. http://127.0.0.1:8501) in your browser."
    )
    doc.add_paragraph(
        "First run may ask for an email; you can skip it. To avoid the prompt, the project includes "
        ".streamlit/config.toml with gatherUsageStats = false."
    )
    doc.add_heading("What the app shows", level=1)
    doc.add_paragraph(
        "Header: Industrial AI Governance · Glass-Box Emission Risk Ranking; public WRI global data (CHN, IND, POL, etc.)."
    )
    doc.add_paragraph(
        "Sidebar: fuel filter, tier multiselect (Critical/High/Monitor), risk-score disclaimer, download industrial_ai_risk_audit.csv, Known limitations expander."
    )
    doc.add_paragraph(
        "KPIs: Plants in export; Critical Tier (top 1%); Exposure score (mean, raw EBM prediction, not 0-1); Governance Status (parsed OK/WARN/ALERT from drift HTML)."
    )
    doc.add_paragraph("Tabs:", style="List Bullet")
    doc.add_paragraph("Risk Ranking: Tier column; risk_score gradient.", style="List Bullet")
    doc.add_paragraph("Risk Distribution: Top 20 chart; proxy-scale caption.", style="List Bullet")
    doc.add_paragraph("Governance & Drift: Embedded governance_drift_dashboard.html.", style="List Bullet")
    doc.add_paragraph("Why this score: Plant picker + ebm.explain_local + suggested actions.", style="List Bullet")
    doc.add_paragraph(
        "Screening Scenario Simulation: Text → TinyBERT → PCA → EBM; partial-input disclaimer.",
        style="List Bullet",
    )
    doc.add_heading("Requirements", level=1)
    doc.add_paragraph("The app needs visualizations/risk_ranking_top10pct.csv (generated by run_pipeline.py).")
    doc.add_paragraph("The Governance tab needs visualizations/governance_drift_dashboard.html (also generated by the pipeline).")
    doc.add_paragraph("If either file is missing, the app shows a clear message and suggests running the pipeline first.")
    doc.add_heading("Theme (optional)", level=1)
    doc.add_paragraph(
        "For a high-tech look: In the running app, open Settings (top right) → Theme → choose Dark. "
        "This fits well with a corporate engineering aesthetic."
    )


def main():
    doc = Document()
    doc.add_heading("Enterprise EBM + Semantic Embeddings (TinyBERT) – Full Documentation", level=0)
    doc.add_paragraph("This document contains all project markdown content plus a Streamlit dashboard guide.")
    doc.add_paragraph(
        "Note: For this pilot, we utilize frozen embeddings from the LoRA-compatible TinyBERT architecture."
    )
    doc.add_paragraph(
        "Pipeline design: CO₂ uses an engineering-credible formula (load factor, efficiency, age, optional CCS); country features are exogenous only (no target leakage); train/test split is temporal (older vs newer assets) when commissioning_year is available; app includes Screening Scenario Simulation with disclaimer and operational explainability (feature → suggested action)."
    )
    doc.add_paragraph()
    for filename, section_title in MD_FILES:
        path = os.path.join(BASE, filename)
        if not os.path.isfile(path):
            doc.add_heading(section_title, level=1)
            doc.add_paragraph(f"[File not found: {filename}]")
            continue
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        doc.add_page_break()
        md_to_docx(doc, content, section_title)
    add_streamlit_guide(doc)
    os.makedirs(VIZ_DIR, exist_ok=True)
    out_path = os.path.join(VIZ_DIR, "Enterprise_EBM_LoRA_Full_Documentation.docx")
    doc.save(out_path)
    print(f"Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    main()
