<#
.SYNOPSIS
    Windows equivalent of the Makefile - `make` is not installed by default on Windows.

.EXAMPLE
    .\make.ps1 demo
    .\make.ps1 pipeline -Config base.yaml
    .\make.ps1 test
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('help', 'install', 'data', 'features', 'train', 'predict', 'artifacts',
                 'pipeline', 'demo', 'api', 'web', 'web-install', 'web-build', 'dashboard',
                 'test', 'typecheck', 'ablation', 'baselines', 'full', 'clean', 'clean-all')]
    [string]$Target = 'help',

    [string]$Config = 'demo.yaml',
    [int]$ApiPort = 8000,
    [int]$WebPort = 3000,
    [int]$DashboardPort = 8501
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot
$env:HATF_CONFIG = $Config

function Invoke-Step {
    param([string]$Description, [scriptblock]$Action)
    Write-Host "==> $Description" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Description (exit $LASTEXITCODE)" }
}

function Step-Install   { Invoke-Step 'Installing dependencies (uv sync)' { uv sync } }
function Step-Data      { Invoke-Step 'Generating synthetic LMS data' { uv run python -m src.data.generate_synthetic --config $Config } }
function Step-Features  { Invoke-Step 'Building temporal features' { uv run python -m src.features.build_features --config $Config } }
function Step-Train     { Invoke-Step 'Training HATF' { uv run python -m src.models.train --config $Config } }
function Step-Predict   { Invoke-Step 'Precomputing cohort predictions' { uv run python -m src.models.predict --config $Config } }
function Step-Artifacts { Invoke-Step 'Generating sample explanation artifacts' { uv run python -m scripts.generate_sample_outputs --config $Config } }
function Step-Pipeline  { Step-Data; Step-Features; Step-Train; Step-Predict; Step-Artifacts }
function Step-WebInstall {
    Invoke-Step 'Installing dashboard dependencies (npm)' {
        Push-Location "$PSScriptRoot\frontend"
        try { npm install --no-audit --no-fund } finally { Pop-Location }
    }
}

switch ($Target) {
    'help' {
        Write-Host ""
        Write-Host "  HATF LMS Early Warning POC" -ForegroundColor Green
        Write-Host ""
        @(
            @('install',   'Create the virtual environment and install dependencies'),
            @('data',      'Generate the synthetic LMS dataset'),
            @('features',  'Build leakage-free temporal features'),
            @('train',     'Train HATF and write metrics + fairness artifacts'),
            @('predict',   'Precompute cohort predictions'),
            @('artifacts', 'Write the sample explanation and attention plot'),
            @('pipeline',  'Run the whole pipeline end to end'),
            @('demo',      'Build everything, then start the API and dashboard'),
            @('api',       'Start the REST API on http://localhost:8000/docs'),
            @('web',       'Start the Next.js dashboard on http://localhost:3000'),
            @('web-build', 'Production build of the Next.js dashboard'),
            @('dashboard', 'Start the lightweight Streamlit dashboard on http://localhost:8501'),
            @('test',      'Run the Python test suite'),
            @('typecheck', 'Type-check the Next.js dashboard'),
            @('ablation',  'Measure the effect of the fairness regulariser'),
            @('full',      'Run the full 1200-student / 12-week profile'),
            @('clean',     'Remove generated data and prediction caches'),
            @('clean-all', 'Also remove the trained model and every report')
        ) | ForEach-Object { "    {0,-12} {1}" -f $_[0], $_[1] | Write-Host }
        Write-Host ""
        Write-Host "  Usage: .\make.ps1 <target> [-Config base.yaml]" -ForegroundColor DarkGray
        Write-Host ""
    }
    'install'   { Step-Install }
    'data'      { Step-Data }
    'features'  { Step-Features }
    'train'     { Step-Train }
    'predict'   { Step-Predict }
    'artifacts' { Step-Artifacts }
    'pipeline'  { Step-Pipeline }
    'full'      { $Config = 'base.yaml'; $env:HATF_CONFIG = $Config; Step-Pipeline }
    'test'        { Invoke-Step 'Running tests' { uv run pytest -q } }
    'ablation'    { Invoke-Step 'Fairness ablation (trains twice)' { uv run python -m scripts.run_fairness_ablation --config $Config } }
    'baselines'   { Invoke-Step 'Baseline comparison (trains 8 models)' { uv run python -m scripts.run_baseline_comparison --config $Config } }
    'api'         { Invoke-Step "Starting API on :$ApiPort" { uv run uvicorn src.api.main:app --reload --port $ApiPort } }
    'web-install' { Step-WebInstall }
    'web' {
        Step-WebInstall
        Invoke-Step "Starting dashboard on http://localhost:$WebPort" {
            Push-Location "$PSScriptRoot\frontend"
            try { npm run dev } finally { Pop-Location }
        }
    }
    'web-build' {
        Step-WebInstall
        Invoke-Step 'Building the dashboard' {
            Push-Location "$PSScriptRoot\frontend"
            try { npm run build } finally { Pop-Location }
        }
    }
    'typecheck' {
        Invoke-Step 'Type-checking the dashboard' {
            Push-Location "$PSScriptRoot\frontend"
            try { npm run typecheck } finally { Pop-Location }
        }
    }
    'dashboard' { Invoke-Step "Starting Streamlit dashboard on :$DashboardPort" { uv run streamlit run src/dashboard/app.py --server.port $DashboardPort } }
    'demo' {
        Step-Install
        Step-Pipeline
        Step-WebInstall
        Write-Host ""
        Write-Host "==> Starting API on http://localhost:$ApiPort/docs (separate window)" -ForegroundColor Cyan
        Start-Process -FilePath 'uv' -ArgumentList @('run', 'uvicorn', 'src.api.main:app', '--port', "$ApiPort") -WorkingDirectory $PSScriptRoot
        Start-Sleep -Seconds 6
        Write-Host "==> Starting dashboard on http://localhost:$WebPort (Ctrl-C to stop)" -ForegroundColor Cyan
        Push-Location "$PSScriptRoot\frontend"
        try { npm run dev } finally { Pop-Location }
    }
    'clean' {
        Invoke-Step 'Removing generated data' {
            'data/raw', 'data/processed', 'artifacts/predictions' | ForEach-Object {
                Get-ChildItem $_ -File -ErrorAction SilentlyContinue | Remove-Item -Force
            }
            $global:LASTEXITCODE = 0
        }
    }
    'clean-all' {
        Invoke-Step 'Removing generated data, model and reports' {
            'data/raw', 'data/processed', 'artifacts/predictions', 'artifacts/model',
            'artifacts/metrics', 'artifacts/fairness', 'artifacts/explanations', 'artifacts/plots' |
                ForEach-Object { Get-ChildItem $_ -File -ErrorAction SilentlyContinue | Remove-Item -Force }
            $global:LASTEXITCODE = 0
        }
    }
}
