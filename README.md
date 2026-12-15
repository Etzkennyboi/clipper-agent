# Clipper Agent (`pro_studio`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Etzkennyboi/clipper-agent/blob/main/pro_studio/colab_t4_launcher.ipynb)

Self-contained AI viral video clipper built with **LangGraph**, **Faster-Whisper (Batched CUDA)**, **YuNet + Norfair**, **33 `.cube` LUTs**, and **FFmpeg hardware acceleration** (`h264_nvenc` on Colab T4, `h264_qsv` on Intel, `libx264` fallback).

## Key Features
- **Metadata-First YouTube Digest:** Extracts YouTube `"Most Replayed"` heatmap peaks, chapters, and audio-only (`media_cache/<video_id>`), then downloads **crisp 1080p sections only** for approved clips.
- **2-Step Smart Director Workflow:** `--analyze-only` exports `director_packet.json` (numbered sentences + heatmap + 1-sec audio RMS peaks) for LLM curation or Web UI checkbox approval before rendering.
- **Zero-Flash Tripod Lock Framing:** Frame-exact HSV+luma shot-cut detection + `trim=start_frame:end_frame` eliminates 1-frame crop flashes; supports `tripod` (default), `gimbal` (1080p sub-pixel smooth), and `opus_punch`, plus auto 2-speaker `split_podcast`.
- **Bolt 3-Layer Seamless Glow Captions:** Bundled `Poppins-ExtraBold.ttf`, 3-layer (`CaptionShadow` -> `CaptionGlow` -> `Caption`) pixel-locked glow at `y ≈ 61%` (below mouth/chin), stutter collapse, and dangling-word balancing.
- **Broadcast Audio & Ducked BGM:** `-14 LUFS` voice polish (`highpass`, `afftdn`, `acompressor`, `loudnorm`) + optional `sidechaincompress` background music ducking (`--bgm`).
- **Automated QA Loop:** LangGraph `SqliteSaver` + `qa_critic` checks A/V drift, loudness, and ASS overlaps (max 2 auto-retries).

## Run on Google Colab T4 (1 Click)
Click the **Open in Colab** badge above, switch Runtime -> **T4 GPU**, and run the cells in [pro_studio/colab_t4_launcher.ipynb](pro_studio/colab_t4_launcher.ipynb).

## Run Locally
```powershell
python -m venv pro_studio\.venv
.\pro_studio\.venv\Scripts\python.exe -m pip install -r pro_studio\requirements.txt

# 2-Step Link Digest -> Curated Render
.\pro_studio\.venv\Scripts\python.exe -m pro_studio "https://www.youtube.com/watch?v=VIDEO_ID" --analyze-only
.\pro_studio\.venv\Scripts\python.exe -m pro_studio "https://www.youtube.com/watch?v=VIDEO_ID" --plan pro_studio_data\jobs\<job_id>\plan.json

# Web Studio UI (http://127.0.0.1:8000)
.\pro_studio\.venv\Scripts\python.exe -m uvicorn pro_studio.web.app:app --host 127.0.0.1 --port 8000

# Run Tests
.\pro_studio\.venv\Scripts\python.exe -m pytest pro_studio/tests/test_pipeline.py -v
```
