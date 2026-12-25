# Windows setup, step by step

Tested target: Windows 10/11, Python 3.11, 8 GB RAM, GTX 1650 4 GB (optional). The code
itself was built and tested on Linux; these are the equivalent Windows steps.

## 1. Install Python

Download Python 3.11 from python.org, tick **Add python.exe to PATH** during install.

```powershell
python --version
```

## 2. Install ffmpeg (needed for MP3/M4A)

```powershell
winget install Gyan.FFmpeg
```

Close and reopen the terminal, then:

```powershell
ffmpeg -version
```

If `winget` is unavailable, download the "essentials" build from gyan.dev, unzip to
`C:\ffmpeg`, and add `C:\ffmpeg\bin` to PATH.

## 3. Get the project

Unzip the project folder, then in PowerShell:

```powershell
cd C:\path\to\arabic-call-intelligence
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

## 4. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

That is the CPU path and the only one you need to start. It installs FastAPI, Streamlit,
faster-whisper and numpy.

## 5. Configure

```powershell
copy .env.example .env
notepad .env
```

Defaults are fine for a first run. `ACI_ASR_MODEL=small` is the CPU default; if the laptop
struggles, use `base` or `tiny`.

## 6. Start the API

```powershell
uvicorn app.main:app --port 8000
```

Leave that window open. Check `http://localhost:8000/health` in a browser: you should see
`"status": "ok"` and the ASR model name. API docs live at `http://localhost:8000/docs`.

## 7. Start the dashboard

New PowerShell window, same folder:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/streamlit_app.py
```

It opens `http://localhost:8501`. Upload `samples\sample_call_egyptian.mp3` and press
**Analyse call**. The first run downloads the Whisper weights (a few hundred MB).

## 8. Run the tests

```powershell
python -m pytest tests/ -q
```

Expected: `65 passed`. These never download a model; the ASR backend is a test double.

## 9. Optional: speaker diarization

1. Install a CUDA build of torch first if you have a GPU (pytorch.org, CUDA 12.x):
   `pip install torch --index-url https://download.pytorch.org/whl/cu121`
2. `pip install pyannote.audio`
3. Create a Hugging Face token, accept the terms on
   `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`.
4. In `.env`: `ACI_DIARIZATION_ENABLED=true` and `ACI_HF_TOKEN=hf_...`
5. Restart the API. `/health` should now show `"diarization": {"available": true}`.

On a 4 GB card, do not run diarization and a `medium`/`large` ASR model at the same time.

## 10. Optional: GPU for ASR

```powershell
pip uninstall faster-whisper ctranslate2
pip install faster-whisper
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

Then in `.env`:

```
ACI_ASR_DEVICE=cuda
ACI_ASR_COMPUTE_TYPE=float16
```

If it fails with a cuDNN error, the CUDA/cuDNN version does not match ctranslate2's build.
Falling back to `device=cpu, compute_type=int8` always works.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `ffmpeg not found` | Install ffmpeg and reopen the terminal so PATH refreshes |
| First request takes minutes | Model download; watch the console, later runs are fast |
| `CUDA out of memory` | Use `ACI_ASR_DEVICE=cpu` or a smaller model |
| `422 Unsupported file type` | Only wav/mp3/m4a/flac are accepted |
| Dashboard says it cannot reach the API | The API window must stay open; check the URL in the sidebar |
| Arabic text renders reversed in the console | Terminal limitation; the JSON and dashboard are correct |
