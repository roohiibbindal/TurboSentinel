# Running TurboSentinel on Windows (Command Prompt)

Use **Command Prompt (CMD)**, either standalone or inside VS Code (terminal drop-down → *Command Prompt*). Run every command from the project folder, for example `C:\projects\TurboSentinel`.

## 0. Prerequisites
| Need | Check | Expected |
|---|---|---|
| Python 3.11 or 3.12 | `py -3.11 --version` | `Python 3.11.x` (use `py -3.12` if that is what you have) |
| Git (optional) | `git --version` | any version |
| Docker Desktop (optional) | `docker --version` | `Docker version 2x…` |

## 1. Virtual environment
```cmd
cd C:\projects\TurboSentinel
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```
*What it does:* creates an isolated Python in `.venv` and activates it. Your prompt now starts with `(.venv)`.
*If activation fails:* make sure you are in CMD, not PowerShell. In PowerShell the command is `.venv\Scripts\Activate.ps1`.

## 2. Install dependencies
```cmd
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```
*What it does:* installs the pinned libraries. PyTorch installs as the CPU build.
*Takes:* about 5–10 minutes the first time.
*Common error:* `Microsoft Visual C++ 14.0 is required` means a wheel was not found for your Python version. Use Python 3.11 or 3.12.

**Optional NVIDIA GPU.** After step 2, install the CUDA build of PyTorch 2.15 with the command from https://pytorch.org/get-started/locally/ for your CUDA version. Check it with:
```cmd
python -c "import torch; print(torch.cuda.is_available())"
```
Expected output: `True`. To force CPU anyway: `set FORCE_CPU=1`.

## 3. Secrets
```cmd
copy .env.example .env
notepad .env
```
Set `JWT_SECRET_KEY` to a random string of at least 32 characters, and set `API_PASSWORD`. Never commit `.env`; it is listed in `.gitignore`.

## 4. Quick path: use the shipped trained models
```cmd
python -m src.data.bootstrap
```
*What it does:* loads the 265,256 labelled readings and the monitoring history into `data\turbosentinel.db` (SQLite).
*Expected output:* JSON log lines ending in `"msg": "bootstrap complete"`.

Then jump to step 6.

## 5. Full path: rebuild everything from raw data
```cmd
python -m src.data.download
python -m src.data.ingest --to-db
python -m src.data.eda
python -m src.features.build
python -m src.training.train
python -m src.monitoring.simulate
python -m src.training.retrain --epochs 10
```
Expected:
* `download` finds the 12 files already present: `"msg": "cached"`.
* `ingest` logs `"rows": 265256`.
* `train` prints a leaderboard table and RUL metrics. It takes about 10 minutes on a laptop CPU; `python -m src.training.train --quick` does a 2-minute smoke run.
* `simulate` prints 5 weekly lines; weeks 4–5 show `status=alert`.
* `retrain` prints a gate JSON with `"passed": true`.

The same pipeline through DVC: `dvc repro`.

## 6. Start the application (two terminals)
Terminal 1, the API:
```cmd
.venv\Scripts\activate.bat
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Expected: `Uvicorn running on http://127.0.0.1:8000`. Open http://127.0.0.1:8000/docs.

Terminal 2, the dashboard:
```cmd
.venv\Scripts\activate.bat
streamlit run frontend\app.py
```
Expected: your browser opens http://localhost:8501.

Optional terminal 3, MLflow:
```cmd
.venv\Scripts\activate.bat
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Generate some live traffic for the history and monitoring pages:
```cmd
python scripts\demo_requests.py --n 60
```

## 7. Tests
```cmd
pytest
pytest --cov
ruff check src app tests frontend scripts
```
Expected: `61 passed`. The API tests need the trained bundle in `artifacts\models`, which is shipped.

## 8. Docker
```cmd
docker compose up --build
```
Then open http://localhost:8501 (dashboard) and http://localhost:8000/docs (API). Stop with `Ctrl+C`, then `docker compose down`.
*Common error:* `port is already allocated` means a local uvicorn or streamlit is still running. Close it first.

## 9. Screenshots (optional)
```cmd
python -m playwright install chromium
python scripts\capture_screenshots.py
```
The API (8000), dashboard (8501) and MLflow UI (5000) must be running.

## Troubleshooting
| Symptom | Fix |
|---|---|
| Dashboard badge says "API offline" | Start the API (step 6), or check `API_URL` in `.env` |
| `/auth/token` returns 503 | `JWT_SECRET_KEY` is shorter than 32 characters, or `API_PASSWORD` is empty |
| `No trained model found` | Run step 5, or check that `artifacts\models\manifest.json` exists |
| Streamlit "Address already in use" | `streamlit run frontend\app.py --server.port 8502` |
