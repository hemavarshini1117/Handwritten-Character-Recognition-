# Handwritten Character Recognition

## Setup and run

This project uses a Python virtual environment in `.venv`.

### 1. Install dependencies

Open PowerShell in the workspace and run:

```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install tensorflow matplotlib streamlit pillow opencv-python
```

### 2. Run training

Use the helper script:

```powershell
.\run_training.ps1
```

Or run directly:

```powershell
.venv\Scripts\python.exe train.py
```

### 3. Run the Streamlit dashboard

Use the dashboard script:

```powershell
.\run_dashboard.ps1
```

Or run directly:

```powershell
.venv\Scripts\streamlit.exe run app.py
```

The dashboard will open in your default browser at `http://localhost:8501`.

## Notes

- Use the workspace interpreter from `.venv\Scripts\python.exe` in VS Code.
- If you see `ModuleNotFoundError: No module named 'tensorflow.python'`, make sure you are using the `.venv` environment and not the system Python.
