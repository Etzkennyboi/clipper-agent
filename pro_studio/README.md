# Pro Studio — AI Viral Video Clipper

Self-contained LangGraph + FFmpeg hardware-accelerated Shorts clipping studio (local Windows QSV/CPU & Google Colab T4 `h264_nvenc`).

## Layout
```
pro_studio/
├── assets/
│   ├── fonts/          # Poppins-ExtraBold.ttf (Bolt 3-layer seamless glow captions)
│   ├── luts/           # 33 .cube LUTs (slay-05-portrait default)
│   └── models/         # face_detection_yunet_2023mar.onnx
├── media/              # audio.py, broll.py, captions.py, lut_engine.py, renderer.py, timeline.py, tracker.py
├── nodes/              # intake.py (audio-only YT digest + 1080p section fetch), transcribe.py, director.py, qa_critic.py
├── web/                # FastAPI + SSE Web Studio UI (app.py + static/index.html)
├── tests/              # pytest suite (test_pipeline.py)
├── cli.py              # CLI entrypoint (`python -m pro_studio`)
├── config.py           # Hardware auto-detection (NVENC -> QSV -> libx264) & paths
├── graph.py            # LangGraph StateGraph + Send() swarm + SqliteSaver + max-2 QA retry loop
├── state.py            # Pydantic models & JobState schema
└── colab_t4_launcher.ipynb
```

## Crisp Workflows

### 1. 2-Step Link Digest + LLM-Curated Render (Fastest & Highest Quality)
```powershell
# Step 1: Audio-only digest (heatmap + chapters + audio RMS peaks + Whisper words -> director_packet.json)
.\pro_studio\.venv\Scripts\python.exe -m pro_studio "https://www.youtube.com/watch?v=VIDEO_ID" --analyze-only

# Step 2: Render ONLY your approved/curated clips (downloads crisp 1080p sections only for selected clips)
.\pro_studio\.venv\Scripts\python.exe -m pro_studio "https://www.youtube.com/watch?v=VIDEO_ID" --plan pro_studio_data\jobs\<job_id>\plan.json
```

### 2. One-Command Auto Clip
```powershell
.\pro_studio\.venv\Scripts\python.exe -m pro_studio "<youtube_url_or_local_mp4>" --clips 3 --style bolt --look slay-05-portrait
```

### 3. Web Studio UI (`http://127.0.0.1:8000`)
```powershell
.\pro_studio\.venv\Scripts\python.exe -m uvicorn pro_studio.web.app:app --host 127.0.0.1 --port 8000
```

### 4. Tests
```powershell
.\pro_studio\.venv\Scripts\python.exe -m pytest pro_studio/tests/test_pipeline.py -v
```
