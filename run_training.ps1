# Run the MNIST training script using the workspace virtual environment.
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-Not (Test-Path $python)) {
    Write-Error "Virtual environment not found. Create it first with: python -m venv .venv"
    exit 1
}

& $python "$PSScriptRoot\train.py"
