# AutoClip Setup & Verification Log

## Environment
- **OS:** Microsoft Windows 11 Pro (`10.0.26100`, 64-bit)
- **CPU:** Intel(R) Core(TM) i5-8365U CPU @ 1.60GHz (4 cores, 8 logical processors)
- **GPU:** Intel(R) UHD Graphics 620 (no NVIDIA CUDA GPU)
- **Free Disk (`C:`):** `201.84 GB` free
- **Repo:** `https://github.com/zhouxiaoka/autoclip` pinned at `1fc4a1e6c2275da8a29ce3490a25c09f08f83d7d` (`autoclip 1.7.4`)
- **Data Directory:** `C:\Users\DELL\Documents\antigravity\gallant-turing\autoclip\data` (`AUTOCLIP_DATA_DIR=./data`)

---

## Exact Commands That Worked

### 1. System Prerequisites
```powershell
winget install --id Git.MinGit -e --source winget --accept-package-agreements --accept-source-agreements --silent
winget install --id Python.Python.3.11 -e --source winget --force --accept-package-agreements --accept-source-agreements --override "/quiet InstallAllUsers=0 PrependPath=1 Include_launcher=0 Include_test=0"
winget install --id Gyan.FFmpeg -e --source winget --accept-package-agreements --accept-source-agreements --silent
winget install --id Microsoft.VCRedist.2015+.x64 -e --source winget --accept-package-agreements --accept-source-agreements --silent
```
Verified versions:
- `git version 2.56.1.windows.2`
- `Python 3.11.9` (64-bit)
- `ffmpeg version 9.1-full_build-www.gyan.dev`
- `ffprobe version 9.1-full_build-www.gyan.dev`

### 2. Clone, Checkout, Virtualenv, and Python Packages
```powershell
git clone https://github.com/zhouxiaoka/autoclip.git autoclip
Set-Location autoclip
git checkout -f 1fc4a1e

& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps .
.\.venv\Scripts\python.exe -m pip install faster-whisper
```

### 3. Data Directory & Health Check
```powershell
New-Item -ItemType Directory -Force -Path ".\data" | Out-Null
$env:AUTOCLIP_DATA_DIR = (Resolve-Path ".\data").Path
.\.venv\Scripts\autoclip.exe --version
.\.venv\Scripts\autoclip.exe doctor
```
Observed output:
```text
autoclip 1.7.4
数据目录 C:\Users\DELL\Documents\antigravity\gallant-turing\autoclip\data · Python 3.11.9
✓ ffmpeg   C:\Users\DELL\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin\ffmpeg.EXE
✓ whisper  faster-whisper 已安装
✗ 模型       dashscope · qwen-plus  未配置 API Key。需要自备密钥，到「设置 → 服务商与模型」填写提供商、密钥和模型名后再测试连接。
```

### 4. No-API-Key Flow (`ingest` → `plan.json` → `render`)
```powershell
$env:AUTOCLIP_DATA_DIR = (Resolve-Path ".\data").Path
.\.venv\Scripts\autoclip.exe ingest "C:\Users\DELL\Desktop\You Can Have Everything You Want in 90 Days _ Alex Hormozi Compilation(480P).mp4" --keyframes
.\.venv\Scripts\autoclip.exe render f4904dcb-1310-4712-8f09-6b17610ec6d0 --plan plan.json --platform youtube_shorts
```

### 5. Output Verification (`ffprobe` & Frame Extraction)
```powershell
ffprobe -v error -show_entries format=duration,size -show_entries stream=index,codec_type,codec_name,width,height,sample_rate,channels -of default=noprint_wrappers=1 <clip.mp4>
ffmpeg -y -ss 8 -i <clip.mp4> -frames:v 1 -q:v 2 <frame.jpg>
```

---

## Errors Hit & Fixes

1. **`winget` `msstore` certificate error (`0x8a15005e`)**
   - **Cause:** `winget` queried `msstore` alongside `winget` and failed TLS cert validation on `msstore`.
   - **Fix:** Passed `--source winget` explicitly.

2. **`Git.Git` UAC elevation failure (`exit code: 1` / `-1978335226`)**
   - **Cause:** Full `Git.Git` installer requested administrator elevation in a non-interactive background shell.
   - **Fix:** Installed portable `Git.MinGit` (`2.56.1.2`) into user space (`%LOCALAPPDATA%\Microsoft\WinGet\Packages\...`).

3. **`Python.Python.3.11` skipped by `winget` (`-1978335189`: "Found an existing package already installed")**
   - **Cause:** `Python.Launcher` (`> 3.15.2`) and `Python 3.15.3 (32-bit)` were already present, causing `winget` to skip `Python.Python.3.11`.
   - **Fix:** Passed `--force` with `--override "/quiet InstallAllUsers=0 PrependPath=1 Include_launcher=0 Include_test=0"`.

4. **`winget` / `curl` download stalls on GitHub release assets and `CRYPT_E_REVOCATION_OFFLINE`**
   - **Cause:** Direct `curl` hit SChannel revocation offline (`0x80092013`) and GitHub release-asset CDN throttled to ~843 B/s, while `winget` background Delivery Optimization completed `Gyan.FFmpeg` (`9.1-full_build`) and `Git.MinGit`.

5. **`autoclip doctor` reported `✗ whisper 未安装` after `pip install faster-whisper`**
   - **Cause:** Importing `faster_whisper` failed with `FileNotFoundError: Could not find module '...\ctranslate2\ctranslate2.dll' (or one of its dependencies)` because `vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll`, and `msvcp140_1.dll` were missing from `C:\Windows\System32`.
   - **Fix:** Installed `Microsoft.VCRedist.2015+.x64` (`14.52.37029.0`) via `winget`. Re-running `autoclip doctor` then passed `✓ whisper  faster-whisper 已安装`.

---

## Output Paths & Verification Results

- **Project ID:** `f4904dcb-1310-4712-8f09-6b17610ec6d0`
- **Ingested Video & SRT:**
  - `autoclip\data\projects\f4904dcb-1310-4712-8f09-6b17610ec6d0\raw\input.mp4` (`4420.15s`, `854x480`)
  - `autoclip\data\projects\f4904dcb-1310-4712-8f09-6b17610ec6d0\raw\input.srt` (`804` cues, `whisper_local`)
- **Plan:** `autoclip\plan.json` (3 clips, `platforms: ["youtube_shorts"]`, `subtitles: true`, `brand_outro: false`)
- **Rendered Clips (`1080x1920`, `h264`, `aac` `48000 Hz` stereo):**
  1. `autoclip\data\projects\f4904dcb-1310-4712-8f09-6b17610ec6d0\output\studio\zk_clip1_just_start_youtube_shorts_08abb48d.mp4`
     - Duration: `45.133333s` | Size: `10,871,001` bytes | Frame: `autoclip\verify_frames\clip1.jpg`
     - Visual check: 2-line centered captions visible (`just start working, confront the work. People`); wide two-speaker table shot crops speakers on left/right edges under center crop.
  2. `autoclip\data\projects\f4904dcb-1310-4712-8f09-6b17610ec6d0\output\studio\zk_clip2_never_from_scratch_youtube_shorts_6fe32804.mp4`
     - Duration: `40.933333s` | Size: `15,403,987` bytes | Frame: `autoclip\verify_frames\clip2.jpg`
     - Visual check: 2-line centered captions visible (`again but the thing is is that I had this idea that`); speaker centered cleanly in frame.
  3. `autoclip\data\projects\f4904dcb-1310-4712-8f09-6b17610ec6d0\output\studio\zk_clip3_no_shortcuts_youtube_shorts_bb0c22f6.mp4`
     - Duration: `46.733333s` | Size: `8,443,792` bytes | Frame: `autoclip\verify_frames\clip3.jpg`
     - Visual check: 2-line centered captions visible (`shit loads and shit loads of work. Every time I try`); speaker positioned on left edge, partially cropped.
- **Publish Kits:**
  - `autoclip\data\projects\f4904dcb-1310-4712-8f09-6b17610ec6d0\output\studio\publish-kits\clip1_just_start-youtube_shorts-d268fd1998ed.zip`
  - `autoclip\data\projects\f4904dcb-1310-4712-8f09-6b17610ec6d0\output\studio\publish-kits\clip2_never_from_scratch-youtube_shorts-62fc22f9b1d7.zip`
  - `autoclip\data\projects\f4904dcb-1310-4712-8f09-6b17610ec6d0\output\studio\publish-kits\clip3_no_shortcuts-youtube_shorts-0adbbc5645d7.zip`

---

## Time Taken Per Step

| Step | Duration |
| --- | --- |
| Python 3.11.9 install (`winget --force`) | `189.61s` |
| VC++ 2015–2022 Redistributable x64 (`winget`) | `41.47s` |
| `git checkout -f 1fc4a1e` | `31s` |
| Step 2 total (`.venv` + `requirements.txt` + `--no-deps .` + `faster-whisper`) | `913.04s` (`venv`: `31.64s`, `faster-whisper`: `143.32s`) |
| Step 4 (`autoclip --version` + `autoclip doctor`) | `21s` |
| Step 6a (`autoclip ingest ... --keyframes` on 73.7 min video, CPU) | `1755.42s` (~29m 15s) |
| Step 6d (`autoclip render ... --platform youtube_shorts`, 3 clips) | `116.49s` (~1m 56s) |

---

## Post-Processing Fixes Applied (`fixes/`)

### Flaws Identified in Initial AutoClip Outputs
1. **Static dead-center crop (`x=292`, `speaker_ids: ['None']`):** Half-cropped speakers on left/right thirds (`clip1` at `24s`, `clip3` at `2s`/`14s`/`28s`) and cut off both speakers in wide two-shots (`clip1` at `8s`).
2. **Hook overlay overlapping face (`t=2s`):** `hook` box covered the speaker's face in `clip2_2s.jpg`.
3. **4× upscale softness (`270x480` → `1080x1920`)** and **plain 2-line sentence captions** instead of word-level pop-up captions.

### Fix Setup & Commands (`fixes/fix_clips.py`)
Cloned `https://github.com/jianfch/stable-ts.git` and `https://github.com/tkarabela/pysubs2.git` into `fixes/`, and installed `norfair==2.1.1`, `opencv-python-headless==4.14.0.94` (`<5` for `CascadeClassifier`), `faster-whisper==1.2.1`, and `pysubs2==1.8.1` in `fixes/.venv`.

```powershell
.\fixes\.venv\Scripts\python.exe .\fixes\fix_clips.py
```
- **Duration:** `528.87s` (~8m 49s) for all 3 clips.
- **Face tracking:** OpenCV Haar frontal/profile face detection + Norfair `Tracker(distance_function="mean_euclidean", distance_threshold=110)` with scene-cut snap and wide-shot blurred-background fallback.
- **Captions & Hook:** `faster-whisper` (`word_timestamps=True`) + `pysubs2` 3-word pop-up ASS chunks with active-word yellow highlight (`#FFE600`) and top-safe-margin hook (`MarginV=95`, `0.0s -> 3.2s`), burned via `ffmpeg` `libass`.
- **Sharpness polish:** `cv2.INTER_LANCZOS4` + unsharp mask during `270x480` → `1080x1920` scale.

### Fixed Output Paths & `ffprobe` Verification
1. `fixes\output\clip1_just_start_fixed.mp4` — `1080x1920`, `h264`, `aac` `44100 Hz` stereo, `45.14s`, `21,868,509` bytes (`fixes\verify_frames\clip1_2s.jpg`, `clip1_8s.jpg`, `clip1_24s.jpg`)
2. `fixes\output\clip2_never_from_scratch_fixed.mp4` — `1080x1920`, `h264`, `aac` `44100 Hz` stereo, `40.90s`, `18,076,421` bytes (`fixes\verify_frames\clip2_2s.jpg`, `clip2_8s.jpg`)
3. `fixes\output\clip3_no_shortcuts_fixed.mp4` — `1080x1920`, `h264`, `aac` `44100 Hz` stereo, `46.70s`, `18,654,020` bytes (`fixes\verify_frames\clip3_2s.jpg`, `clip3_14s.jpg`, `clip3_28s.jpg`)

---

## v2 QA Fixes (`fixes/fix_clips.py`)

### Flaws Addressed in v2
1. **Mid-sentence cutoffs:** Snapped start/end timestamps via `faster-whisper` word timestamps so every clip opens and closes on complete sentences (`clip1`: `0.000s -> 48.990s`, `clip2`: `1696.010s -> 1737.950s`, `clip3`: `204.690s -> 253.650s`).
2. **Audio loudness mismatch (`clip2` at `-33.7 dB` mean vs `-18.6 dB`):** Normalized all 3 clips with `ffmpeg` `loudnorm=I=-14:TP=-1.0:LRA=11` (`aac` `192k`, `48000 Hz`).
3. **Missed side profiles, jitter, & false-positive `wide_mode`:** Switched from Haar cascades to `cv2.FaceDetectorYN` (`fixes/models/face_detection_yunet_2023mar.onnx`) + two-pass shot segmentation (`Norfair` `mean_euclidean`, frame-0 cut snap, `18px` deadband, `cy < 0.62 * src_h` false-face guard).
4. **Overlapping captions & unfiltered profanity:** Enforced strict non-overlapping `.ass` clamping (`overlaps=0`), punctuation-aware 2–4 word chunks, profanity masking (`m*sturbation`, `sh*t loads`), and `{\fad(200,350)}` wrapped top hook.

### v2 Verification Metrics
- **`clip1_just_start_fixed.mp4`:** `1080x1920` `30fps`, `49.00s` (video & audio `49.000000s`), `25,049,209` bytes, `mean_volume: -17.8 dB`, `max_volume: -1.0 dB`, `147` caption events (`overlaps=0`, `raw_profanity=False`). Sheet: `fixes\audit\clip1_sheet_v2.jpg`.
- **`clip2_never_from_scratch_fixed.mp4`:** `1080x1920` `30fps`, `41.933s` (audio `41.916s`), `18,256,386` bytes, `mean_volume: -19.5 dB`, `max_volume: -1.0 dB`, `136` caption events (`overlaps=0`, `raw_profanity=False`). Sheet: `fixes\audit\clip2_sheet_v2.jpg`.
- **`clip3_no_shortcuts_fixed.mp4`:** `1080x1920` `30fps`, `48.967s` (audio `48.957s`), `21,991,483` bytes, `mean_volume: -17.3 dB`, `max_volume: -1.0 dB`, `161` caption events (`overlaps=0`, `raw_profanity=False`). Sheet: `fixes\audit\clip3_sheet_v2.jpg`.
- **Re-render timings:** `clip1`+`clip2`+`clip3` initial v2 pass `~8m` (interrupted on `clip3` by server restart; `clip3` resumed in `148.15s`), final `clip1`+`clip3` pass after table false-face & `\bshit\b` fix `286.2s`.

---

## Color Grading & Filter Pipeline (`fixes/grade_clips.py`, Options 1–3)

### Cloned GitHub LUT Packs (`fixes/luts/`)
- `https://github.com/slaycamera/luts.git` → `fixes/luts/slaycamera/` (5 `.cube` LUTs, `CC-BY-4.0`)
- `https://github.com/monoproxy/m-mode-luts.git` → `fixes/luts/m-mode/` (28 × 33-point sRGB `.cube` LUTs)

### Option 1 — LUT Preview Contact Sheets
- `fixes\luts\lut_preview_clip1.jpg` (3×3 grid: Original + 8 `.cube` LUTs on `clip1`)
- `fixes\luts\lut_preview_clip2.jpg` (3×3 grid: Original + 8 `.cube` LUTs on `clip2`)

### Options 2 & 3 — Clean Base + Adjustable LUT Blend + Polish (`fixes/grade_clips.py`)
```powershell
.\fixes\.venv\Scripts\python.exe .\fixes\grade_clips.py
```
- **Clean tracked un-captioned bases (`fixes/output/clean/`):** `clip1_just_start_clean.mp4`, `clip2_never_from_scratch_clean.mp4`, `clip3_no_shortcuts_clean.mp4` (`loudnorm=I=-14:TP=-1.0:LRA=11`, YuNet + Norfair tracking, `INTER_LANCZOS4` scale).
- **Filter stack (applied before `.ass` captions so caption colors stay pure):**
  - **Look 1 (`look1_portrait`):** `slay-05-portrait.cube` at `0.55` blend + `hqdn3d=1.2:1.2:3:3` + `cas=0.35` + `vignette=PI/6` + `ass`
  - **Look 2 (`look2_tealo`):** `TEAL-O-SRGB.cube` at `0.55` blend + `hqdn3d=1.2:1.2:3:3` + `cas=0.40` + `vignette=PI/5` + `ass`
- **Resumed run duration (`task-495`):** `1028.35s` (~17m 08s).

### Verified Graded Outputs (`1080×1920`, `30 fps`, `h264` + `aac 48000 Hz` stereo)
1. `fixes\output\graded\clip1_just_start_look1_portrait.mp4` (`49.00s`, `24,906,291` bytes)
2. `fixes\output\graded\clip1_just_start_look2_tealo.mp4` (`49.00s`, `24,402,449` bytes)
3. `fixes\output\graded\clip2_never_from_scratch_look1_portrait.mp4` (`41.933s`, `18,675,558` bytes)
4. `fixes\output\graded\clip2_never_from_scratch_look2_tealo.mp4` (`41.933s`, `19,170,924` bytes)
5. `fixes\output\graded\clip3_no_shortcuts_look1_portrait.mp4` (`48.967s`, `21,438,988` bytes)
6. `fixes\output\graded\clip3_no_shortcuts_look2_tealo.mp4` (`48.967s`, `21,044,404` bytes)

### 3-Way Visual Comparisons (`Original v2 | Look 1 | Look 2`)
- `fixes\audit\compare_clip1.jpg`
- `fixes\audit\compare_clip2.jpg`
- `fixes\audit\compare_clip3.jpg`

---

## Pro Studio (`pro_studio/`) — Graph + Swarm + QA Loop + Web Studio + Colab T4

### Architecture
- **Graph & Swarm (`pro_studio/graph.py`):** LangGraph `StateGraph` (`intake -> transcribe -> director -> Send("clip_worker", ...) -> qa_review -> conditional retry (max 2) -> finalize`) backed by `SqliteSaver` checkpoints (`pro_studio_data/checkpoints.sqlite`).
- **Media Engine (`pro_studio/media/`):**
  - `lut_engine.py`: pre-blends any of the 33 `.cube` LUTs with an identity cube in NumPy (cached in `pro_studio_data/lut_cache/`) so `ffmpeg` uses single `lut3d` without CPU `blend=all_expr`.
  - `timeline.py`: `TimelineMap` collapses silences `> 0.65s` to `0.18s` and remaps word timestamps monotonically (`av_drift_sec <= 0.006s`).
  - `tracker.py`: half-res YuNet (`427×240` @ `5 fps`) + Norfair (`mean_euclidean`) + lower-face mouth-motion ASD + 4 layouts (`fill`, `split_podcast`, `split_gaming`, `blur_wide`) + sub-pixel beat jump-zoom (`1.0x <-> 1.07x`).
  - `captions.py`: 3 brand templates (`hormozi`, `minimal`, `cinema`), punctuation-aware chunks, profanity masking, zero-overlap clamping, `{\fad(200,350)}` top hook.
  - `audio.py`: `highpass=f=80,afftdn=nf=-25,acompressor=...,loudnorm=I=-14:TP=-1.0:LRA=11`.
  - `renderer.py`: auto-selects `h264_nvenc` (Colab T4) → `h264_qsv` (local Intel UHD 620) → `libx264`, piping `540×960` frames into a single `ffmpeg` encode pass + ZIP publish kit.

### Setup & Launch Commands
```powershell
# Install (already set up in pro_studio\.venv)
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv pro_studio\.venv
.\pro_studio\.venv\Scripts\python.exe -m pip install -r pro_studio\requirements.txt

# Run unit & LangGraph QA-loop tests (5/5 passed in 3.35s)
.\pro_studio\.venv\Scripts\python.exe -m pytest pro_studio/tests/test_pipeline.py -v

# CLI mode (YouTube URL or local video)
.\pro_studio\.venv\Scripts\python.exe -m pro_studio "<youtube_url_or_video>" --clips 3 --style hormozi --look slay-05-portrait

# Local Web Studio UI (http://127.0.0.1:8000)
.\pro_studio\.venv\Scripts\python.exe -m uvicorn pro_studio.web.app:app --host 127.0.0.1 --port 8000
```
For Google Colab T4 GPU hosting, open `pro_studio\colab_t4_launcher.ipynb`.

### Benchmarks & Verification
- **Phase 1 single-clip benchmark (`bench_clip1_fast`, `49.0s` output, `h264_qsv` + `slay-05-portrait` + silence cut + beat zoom + voice polish):** `119.51s`, `av_drift_sec: 0.0`, `mean_volume_db: -17.5`, `max_volume_db: -1.0`, `ass_overlaps: 0`.
- **Phase 2 parallel 2-clip CLI swarm (`demo_2min` on `pro_studio_data/test_2min.mp4`):** `119.15s` wall-clock (`clip_01`: `107.15s`, `av_drift_sec: 0.0047`, `-18.2 dB`; `clip_02`: `97.05s`, `av_drift_sec: 0.006`, `-17.4 dB`; both `passed: True`, `ass_overlaps: 0`).
- **Phase 3 Web Studio & Colab notebook checks:** `pytest` `5/5` passed, `colab_t4_launcher.ipynb` nbformat v4 validated (6 cells), FastAPI `TestClient` + live `uvicorn` smoke test returned `200 OK` on `/`, `/api/health`, `/api/luts`, `/api/jobs`, and clip media endpoints; `autoclip/` tracked files remain untouched.


### T4-Ready Workflow & Speed Upgrades (2026-12-14)
1. **Batched CUDA Whisper + Global Transcript Cache (`pro_studio/nodes/transcribe.py`):**
   - Added `_transcript_cache_path` (`PRO_STUDIO_DATA_DIR/transcript_cache/<sha1>.json`) keyed on file `(name, size, mtime)` or YouTube URL so re-runs / re-renders skip Whisper completely.
   - Uses `BatchedInferencePipeline(model=model)` with `batch_size=16` when `whisper_device == "cuda"` (falling back to `model.transcribe`).
2. **Native FFmpeg Shot-Based Filtergraph (`pro_studio/media/renderer.py`):**
   - Replaced Python's per-frame `cv2.warpAffine` + `rawvideo` stdin pipe with `_build_native_shot_filtergraph` (fast-seeked `-ss/-t -i` per shot, `sendcmd` + `crop@c{k}` for `fill` tracking/beat-zoom, `vstack` for `split_podcast`/`split_gaming`, `overlay` for `blur_wide`, `setsar=1`, pre-scale `hqdn3d` + `lut3d` on `480p`, and `concat`).
   - **Native FFmpeg benchmark (`bench_native`, `49.0s` output, `h264_qsv` + `slay-05-portrait`):** `170.58s` on local Intel CPU/QSV, `av_drift_sec: 0.0`, `mean_volume_db: -17.5`, `max_volume_db: -1.0`, `caption_events: 110`, `ass_overlaps: 0`, `passed: True` (`pro_studio_data/bench_native/bench_native_sheet.jpg`). Eliminates Python `rawvideo` pipe memory pressure for Colab T4 multi-worker runs.
3. **2-Step `Analyze -> Approve/Edit -> Render Selected` Flow (`state.py`, `graph.py`, `web/app.py`, `web/static/index.html`):**
   - Added `analyze_only: bool` (`JobState`, `run_job`, `POST /api/jobs`, UI `#analyzeOnly` checkbox) to stop after `director` (`status="planned"`, `stage="planned"`), plus `POST /api/jobs/{job_id}/render` (`RenderSelectedRequest`) and UI per-card `.clip-select` checkboxes + **Render Selected Clips** button.
   - **Live 2-step smoke test (`pro_studio_data/test_2min.mp4` on `http://127.0.0.1:8000`, job `c767a4327945`):** Phase 1 (`analyze_only=True`) reached `planned` in `30.24s` (2 draft clips); Phase 2 (`POST /api/jobs/c767a4327945/render` for `["clip_01"]`) completed in `147.61s` (`clip_01` render `138.13s`, `passed: True`, `av_drift_sec: 0.0007`, `-17.4 dB`, `ass_overlaps: 0`).
4. **Updated Unit Tests (`pro_studio/tests/test_pipeline.py`):**
   - `.\pro_studio\.venv\Scripts\python.exe -m pytest pro_studio/tests/test_pipeline.py -v` -> **`8 passed in 7.76s`**.
