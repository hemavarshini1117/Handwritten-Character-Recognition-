# Run the Streamlit dashboard
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$streamlit = Join-Path $PSScriptRoot '.venv\Scripts\streamlit.exe'

if (-Not (Test-Path $streamlit)) {
    Write-Error "Streamlit not found in virtual environment."
    exit 1
}

& $streamlit run "$PSScriptRoot\app.py"
