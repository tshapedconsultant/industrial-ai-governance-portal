# Install Python deps and run pipeline (Enterprise EBM + LoRA)
# Run in PowerShell from project root: .\install_and_run.ps1

$ErrorActionPreference = "Stop"
$projectRoot = $PSScriptRoot
Set-Location $projectRoot

# Prefer Python from LocalAppData (winget install)
$py = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
if (-not (Test-Path $py)) {
    $py = "python"  # fallback to PATH
}

Write-Host "Using Python: $py"
& $py --version

Write-Host "`nInstalling dependencies..."
& $py -m pip install --quiet pandas numpy scikit-learn scipy interpret plotly
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nRunning pipeline..."
& $py run_pipeline.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nDone. Metrics are written to visualizations/pipeline_metrics.json. The published write-up is docs/evaluation.md."
