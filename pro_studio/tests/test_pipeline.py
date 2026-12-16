"""Unit & LangGraph graph/loop/swarm tests for Pro Studio."""
from __future__ import annotations

import re
from pathlib import Path

import pysubs2
from langgraph.checkpoint.sqlite import SqliteSaver

from pro_studio.graph import build_graph
from pro_studio.media.captions import build_ass_file
from pro_studio.media.lut_engine import preblend_cube, resolve_lut
from pro_studio.media.timeline import TimelineMap
from pro_studio.nodes.intake import is_youtube_url
from pro_studio.state import ClipPlan, ClipResult, QAVerdict, RenderOptions, ViralityScore, WordToken


def test_is_youtube_url():
    assert is_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert is_youtube_url("https://youtu.be/dQw4w9WgXcQ")
    assert not is_youtube_url("https://vimeo.com/12345")
    assert not is_youtube_url(r"C:\Users\DELL\Desktop\video.mp4")


def test_timeline_map_silence_collapse_and_remap():
    words = [
        WordToken(start=0.20, end=0.60, text="Hello"),
        WordToken(start=0.62, end=1.00, text="world."),
        # 2.0s silence gap -> should collapse down to ~0.18s (+ pads)
        WordToken(start=3.00, end=3.50, text="Next"),
        WordToken(start=3.55, end=4.00, text="beat!"),
    ]
    tmap = TimelineMap.from_words(words, src_duration=5.0)
    assert len(tmap.intervals) == 2
    assert tmap.dst_duration < 3.0
    remapped = tmap.remap_words(words)
    assert len(remapped) == 4
    for i in range(len(remapped) - 1):
        assert remapped[i].start <= remapped[i].end <= remapped[i + 1].start + 0.05


def test_preblend_cube_midpoint(tmp_path: Path):
    lut = resolve_lut("slay-05-portrait")
    assert lut is not None and lut.is_file()
    blended = preblend_cube(lut, 0.50, cache_dir=tmp_path)
    assert blended.is_file()
    lines = [ln for ln in blended.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith(("TITLE", "LUT_", "DOMAIN_"))]
    assert len(lines) == 33 ** 3
    # At strength 0.0 -> pure identity
    ident = preblend_cube(lut, 0.0, cache_dir=tmp_path)
    ident_lines = [ln for ln in ident.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith(("TITLE", "LUT_", "DOMAIN_"))]
    assert [float(x) for x in ident_lines[0].split()] == [0.0, 0.0, 0.0]
    assert [float(x) for x in ident_lines[-1].split()] == [1.0, 1.0, 1.0]


def test_captions_zero_overlap_and_profanity_mask(tmp_path: Path):
    words = [
        WordToken(start=0.00, end=0.10, text="This"),
        WordToken(start=0.10, end=0.12, text="is"),
        WordToken(start=0.12, end=0.14, text="shit"),
        WordToken(start=0.14, end=0.25, text="loads"),
        WordToken(start=0.26, end=0.50, text="and"),
        WordToken(start=0.51, end=0.90, text="masturbation."),
    ]
    for preset in ("hormozi", "minimal", "cinema"):
        ass_p = tmp_path / f"{preset}.ass"
        build_ass_file(words, "Watch this shit hack", ass_p, preset=preset)
        subs = pysubs2.load(str(ass_p))
        hooks = [e for e in subs.events if e.style == "Hook"]
        caps = [e for e in subs.events if e.style == "Caption"]
        assert len(hooks) == 1
        assert r"\fad(180,320)" in hooks[0].text
        assert "shit" not in hooks[0].text.lower()
        overlaps = sum(1 for i in range(1, len(caps)) if caps[i].start < caps[i - 1].end)
        assert overlaps == 0
        plain = " ".join(re.sub(r"\{[^}]*\}", "", e.text) for e in caps)
        assert "sh*t" in plain
        assert "m*sturbation" in plain
        assert not re.search(r"\b(shit|masturbation)\b", plain, re.I)


def test_langgraph_qa_retry_loop_and_sqlite_checkpoint(tmp_path: Path):
    calls: dict[str, int] = {"c1": 0, "c2": 0}

    def fake_intake(state):
        return {
            "video_path": "fake.mp4",
            "video_meta": {"duration": 60.0, "width": 1920, "height": 1080},
            "detected_mode": "podcast",
            "stage": "transcribe",
            "logs": ["[fake_intake] ok"],
        }

    def fake_transcribe(state):
        return {
            "words": [{"start": 0.0, "end": 1.0, "text": "Hello."}],
            "stage": "director",
            "logs": ["[fake_transcribe] ok"],
        }

    def fake_director(state):
        c1 = ClipPlan(
            clip_id="c1",
            title="C1",
            hook="H1",
            start=0.0,
            end=20.0,
            virality=ViralityScore(overall=90, hook=90, flow=90, payoff=90, completeness=90),
        )
        c2 = ClipPlan(
            clip_id="c2",
            title="C2",
            hook="H2",
            start=25.0,
            end=45.0,
            virality=ViralityScore(overall=85, hook=85, flow=85, payoff=85, completeness=85),
        )
        return {"clips": [c1.model_dump(), c2.model_dump()], "stage": "render_swarm", "logs": ["[fake_director] 2 clips"]}

    def fake_render(source_video, clip, all_words, out_dir, content_mode="podcast", retries=0):
        calls[clip.clip_id] += 1
        out_dir.mkdir(parents=True, exist_ok=True)
        mp4 = out_dir / f"{clip.clip_id}.mp4"
        mp4.write_bytes(b"fake")
        return ClipResult(
            clip_id=clip.clip_id,
            title=clip.title,
            hook=clip.hook,
            virality=clip.virality,
            options=clip.options,
            video_path=str(mp4),
            duration_sec=20.0,
            retries=retries,
        )

    def fake_eval(res: ClipResult, out_dir: Path) -> QAVerdict:
        # c1 passes first try; c2 fails twice and passes on retry 2
        if res.clip_id == "c2" and res.retries < 2:
            return QAVerdict(
                clip_id=res.clip_id,
                passed=False,
                issues=["mock_drift"],
                patch={"silence_cut": False},
            )
        return QAVerdict(clip_id=res.clip_id, passed=True, metrics={"ok": True})

    db_path = tmp_path / "cp.sqlite"
    job_dir = tmp_path / "job1"
    job_dir.mkdir(parents=True, exist_ok=True)

    with SqliteSaver.from_conn_string(str(db_path)) as cp:
        graph = build_graph(
            checkpointer=cp,
            intake_fn=fake_intake,
            transcribe_fn=fake_transcribe,
            director_fn=fake_director,
            render_fn=fake_render,
            eval_fn=fake_eval,
        )
        final_state = graph.invoke(
            {
                "job_id": "job1",
                "source": "fake.mp4",
                "job_dir": str(job_dir),
                "worker_outputs": [],
                "results_by_id": {},
                "retries_by_id": {},
                "qa_verdicts": {},
                "logs": [],
            },
            config={"configurable": {"thread_id": "job1"}, "recursion_limit": 30},
        )
        saved_cp = cp.get({"configurable": {"thread_id": "job1"}})

    assert calls["c1"] == 1
    assert calls["c2"] == 3  # attempt 0 + retry 1 + retry 2
    assert final_state["retries_by_id"]["c2"] == 2
    assert final_state["results_by_id"]["c2"]["options"]["silence_cut"] is False
    assert final_state["qa_verdicts"]["c1"]["passed"] is True
    assert final_state["qa_verdicts"]["c2"]["passed"] is True
    assert saved_cp is not None
    assert (job_dir / "summary.json").is_file()



def test_transcript_cache_hit(tmp_path: Path, monkeypatch) -> None:
    import json
    from pro_studio.nodes.transcribe import _transcript_cache_path, run_transcribe

    data_dir = tmp_path / "data"
    monkeypatch.setenv("PRO_STUDIO_DATA_DIR", str(data_dir))
    video = tmp_path / "clip_src.mp4"
    video.write_bytes(b"dummy-video")
    job_dir = tmp_path / "job_cache"
    job_dir.mkdir(parents=True, exist_ok=True)

    cache_file = _transcript_cache_path(str(video), str(video))
    sample_words = [{"start": 0.0, "end": 0.5, "text": "hello"}]
    cache_file.write_text(json.dumps(sample_words), encoding="utf-8")

    out = run_transcribe(
        {
            "job_id": "job_cache",
            "source": str(video),
            "video_path": str(video),
            "job_dir": str(job_dir),
            "logs": [],
        }
    )
    assert out["words"] == sample_words
    assert out["stage"] == "director"
    assert "global transcript_cache hit" in out["logs"][0]
    assert (job_dir / "words.json").is_file()


def test_analyze_only_stops_before_render(tmp_path: Path) -> None:
    import json
    from langgraph.checkpoint.sqlite import SqliteSaver
    from pro_studio.graph import build_graph
    from pro_studio.state import ClipPlan, ViralityScore

    calls = {"c1": 0, "c2": 0}

    def fake_intake(state):
        return {"video_path": "fake.mp4", "duration_sec": 60.0, "stage": "transcribe", "logs": []}

    def fake_transcribe(state):
        return {"words": [{"start": 0.0, "end": 1.0, "text": "hi"}], "stage": "director", "logs": []}

    def fake_director(state):
        c1 = ClipPlan(
            clip_id="c1",
            title="C1",
            hook="H1",
            start=0.0,
            end=20.0,
            virality=ViralityScore(overall=90, hook=90, flow=90, payoff=90, completeness=90),
        )
        c2 = ClipPlan(
            clip_id="c2",
            title="C2",
            hook="H2",
            start=25.0,
            end=45.0,
            virality=ViralityScore(overall=85, hook=85, flow=85, payoff=85, completeness=85),
        )
        return {"clips": [c1.model_dump(), c2.model_dump()], "stage": "render_swarm", "logs": []}

    def fake_render(source_video, clip, all_words, out_dir, content_mode="podcast", retries=0):
        calls[clip.clip_id] += 1
        raise AssertionError("render should not run when analyze_only=True")

    def fake_eval(res, out_dir):
        raise AssertionError("eval should not run when analyze_only=True")

    db_path = tmp_path / "cp_plan.sqlite"
    job_dir = tmp_path / "job_plan"
    job_dir.mkdir(parents=True, exist_ok=True)

    with SqliteSaver.from_conn_string(str(db_path)) as cp:
        graph = build_graph(
            checkpointer=cp,
            intake_fn=fake_intake,
            transcribe_fn=fake_transcribe,
            director_fn=fake_director,
            render_fn=fake_render,
            eval_fn=fake_eval,
        )
        final_state = graph.invoke(
            {
                "job_id": "job_plan",
                "source": "fake.mp4",
                "job_dir": str(job_dir),
                "analyze_only": True,
                "worker_outputs": [],
                "results_by_id": {},
                "retries_by_id": {},
                "qa_verdicts": {},
                "logs": [],
            },
            config={"configurable": {"thread_id": "job_plan"}, "recursion_limit": 30},
        )

    assert calls == {"c1": 0, "c2": 0}
    assert final_state["stage"] == "planned"
    summary = json.loads((job_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "planned"
    assert len(summary["clips"]) == 2


def test_api_health_and_analyze_only_endpoint(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient
    import pro_studio.web.app as web_app

    monkeypatch.setenv("PRO_STUDIO_DATA_DIR", str(tmp_path / "data"))
    spawned: list[dict] = []

    def fake_spawn(source, clips, content_mode, options, srt_path=None, analyze_only=False, override_plan=None, job_id=None):
        spawned.append({"source": source, "clips": clips, "analyze_only": analyze_only})
        return {"job_id": "test123", "status": "running", "stage": "intake"}

    monkeypatch.setattr(web_app, "_spawn_job", fake_spawn)

    client = TestClient(web_app.app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["ok"] is True

    r_missing = client.post("/api/jobs/nonexistent/render", json={"clip_ids": ["clip_01"]})
    assert r_missing.status_code == 404

    r_create = client.post(
        "/api/jobs",
        json={"source": "fake.mp4", "clips": 2, "analyze_only": True},
    )
    assert r_create.status_code == 200
    body = r_create.json()
    assert body["job_id"] == "test123"
    assert len(spawned) == 1
    assert spawned[0]["analyze_only"] is True
    assert spawned[0]["clips"] == 2



def test_bolt_caption_preset_center_glow(tmp_path: Path) -> None:
    import pysubs2
    from pro_studio.media.captions import build_ass_file
    from pro_studio.state import RenderOptions, WordToken

    assert RenderOptions().caption_style == "bolt"

    words = [
        WordToken(start=0.0, end=0.4, text="This"),
        WordToken(start=0.4, end=0.9, text="work"),
        WordToken(start=0.9, end=1.4, text="takes"),
        WordToken(start=1.4, end=1.9, text="90"),
        WordToken(start=1.9, end=2.4, text="days."),
    ]
    ass_path = tmp_path / "bolt.ass"
    build_ass_file(words, hook_text="Bolt Test", ass_path=ass_path, preset="bolt")
    subs = pysubs2.load(str(ass_path))

    cap_style = subs.styles["Caption"]
    assert cap_style.alignment == pysubs2.Alignment.BOTTOM_CENTER
    assert cap_style.marginv == 740
    assert cap_style.outline == 0.0
    assert cap_style.fontsize == 96
    assert "CaptionShadow" in subs.styles
    assert "CaptionGlow" in subs.styles
    assert not any(e.style == "Hook" for e in subs.events)

    cap_events = [e for e in subs.events if e.style == "Caption"]
    assert len(cap_events) == 5
    for i in range(len(cap_events) - 1):
        assert cap_events[i].end <= cap_events[i + 1].start

    joined = "\n".join(e.text for e in cap_events)
    assert "WORK" in joined
    assert "90" in joined
    assert r"\blur" in joined
    assert r"\c&H0018C5F5&" in joined



def test_director_signal_fusion_filler_trim_and_packet(tmp_path: Path) -> None:
    import json
    from pro_studio.nodes.director import _trim_leading_filler, run_director
    from pro_studio.state import WordToken

    # 1. Cold-open filler trimming
    lead = [
        WordToken(start=10.0, end=10.2, text="Um,"),
        WordToken(start=10.2, end=10.4, text="so"),
        WordToken(start=10.5, end=10.9, text="never"),
        WordToken(start=10.9, end=11.3, text="quit."),
    ]
    assert _trim_leading_filler(lead) == 10.5

    # 2. Signal-fusion Director boosts heatmap + audio_peaks window and exports director_packet.json
    words = []
    t = 0.0
    for block in range(4):
        txt = "Here is a normal sentence talking about daily routines and simple habits." if block != 2 else "Um, so never ignore the secret shortcut that changes everything!"
        for w in txt.split():
            words.append({"start": round(t, 2), "end": round(t + 3.0, 2), "text": w})
            t += 3.0

    job_dir = tmp_path / "job_sig"
    job_dir.mkdir(parents=True, exist_ok=True)
    out = run_director(
        {
            "job_id": "job_sig",
            "source": "https://youtu.be/dQw4w9WgXcQ",
            "job_dir": str(job_dir),
            "words": words,
            "video_meta": {"duration": t},
            "requested_clips": 1,
            "heatmap": [{"start": 65.0, "end": 100.0, "value": 0.98}],
            "chapters": [{"start": 0.0, "end": 60.0, "title": "Intro"}],
            "audio_peaks": [{"time": 75.0, "energy": 1.2}],
        }
    )
    packet_p = job_dir / "director_packet.json"
    assert packet_p.is_file()
    packet = json.loads(packet_p.read_text(encoding="utf-8"))
    assert packet["sentence_count"] == 4
    assert packet["sentences"][0]["sid"] == "S0001"
    assert len(out["clips"]) == 1
    assert "heatmap=" in out["clips"][0]["virality"]["rationale"]


def test_clip_worker_lazy_youtube_section_fetch(tmp_path: Path, monkeypatch) -> None:
    import pro_studio.graph as gmod
    from pro_studio.state import ClipPlan, ClipResult, RenderOptions, ViralityScore

    dl_calls = []

    def fake_dl_section(url, start, end, dst_mp4, pad_sec=2.0):
        dl_calls.append((url, start, end))
        dst_mp4.parent.mkdir(parents=True, exist_ok=True)
        dst_mp4.write_bytes(b"fake-1080p")
        return dst_mp4, max(0.0, start - pad_sec)

    captured = {}

    def fake_render(source_video, clip, all_words, out_dir, content_mode="podcast", retries=0):
        captured["source_video"] = source_video
        captured["clip_start"] = clip.start
        captured["clip_end"] = clip.end
        captured["word_start"] = all_words[0].start
        return ClipResult(
            clip_id=clip.clip_id,
            title=clip.title,
            hook=clip.hook,
            virality=clip.virality,
            options=clip.options,
            video_path=str(out_dir / "clip_01.mp4"),
            duration_sec=clip.end - clip.start,
        )

    monkeypatch.setattr(gmod, "download_youtube_section", fake_dl_section)
    c = ClipPlan(
        clip_id="clip_01",
        title="Test",
        hook="Hook",
        start=120.0,
        end=150.0,
        virality=ViralityScore(overall=90, hook=90, flow=90, payoff=90, completeness=90),
        options=RenderOptions(),
    )
    gmod.clip_worker_node(
        {
            "clip": c.model_dump(),
            "source": "https://www.youtube.com/watch?v=abc123xyz",
            "is_audio_only": True,
            "video_path": str(tmp_path / "audio.m4a"),
            "words": [{"start": 120.5, "end": 121.0, "text": "Hello"}],
            "job_dir": str(tmp_path / "job_yt"),
            "detected_mode": "podcast",
            "retries": 0,
        },
        render_fn=fake_render,
    )
    assert len(dl_calls) == 1
    assert captured["source_video"].name == "clip_01_src1080.mp4"
    assert captured["clip_start"] == 2.0
    assert captured["clip_end"] == 32.0
    assert captured["word_start"] == 2.5



def test_stutter_collapse_dangling_words_and_eased_zoom(tmp_path: Path) -> None:
    import re
    import pysubs2
    from pro_studio.media.captions import _clean_stutters, build_ass_file
    from pro_studio.media.renderer import _zoom_at
    from pro_studio.state import WordToken

    # 1. Stutter collapse (single + bigram)
    stutter = [
        WordToken(start=0.0, end=0.2, text="I'm"),
        WordToken(start=0.2, end=0.4, text="gonna"),
        WordToken(start=0.4, end=0.6, text="I'm"),
        WordToken(start=0.6, end=0.8, text="gonna"),
        WordToken(start=0.8, end=1.0, text="for"),
        WordToken(start=1.0, end=1.2, text="for"),
        WordToken(start=1.2, end=1.5, text="real."),
    ]
    clean = _clean_stutters(stutter)
    assert [w.text for w in clean] == ["I'm", "gonna", "for", "real."]

    # 2. Dangling word ('and') shifts even when next chunk is 3 words
    words = [
        WordToken(start=0.0, end=0.3, text="marketing"),
        WordToken(start=0.3, end=0.6, text="campaign"),
        WordToken(start=0.6, end=0.8, text="and"),
        WordToken(start=0.8, end=1.1, text="all"),
        WordToken(start=1.1, end=1.4, text="email"),
        WordToken(start=1.4, end=1.7, text="followups."),
    ]
    ass_path = tmp_path / "dangle.ass"
    build_ass_file(words, hook_text="", ass_path=ass_path, preset="bolt")
    subs = pysubs2.load(str(ass_path))
    lines = [re.sub(r"\{[^}]*\}", "", e.text).strip() for e in subs.events if e.style == "Caption"]
    assert all(not ln.endswith(" AND") for ln in lines)

    # 3. Camera zoom modes (tripod, opus_punch, gimbal) & zero-phase Gaussian smoothing
    from pro_studio.media.tracker import _gaussian_smooth_1d

    assert _zoom_at(2.5, [(1.0, 4.0)], camera_mode="tripod") == 1.0
    assert _zoom_at(2.5, [(1.0, 4.0)], camera_mode="opus_punch") == 1.08
    z_start = _zoom_at(1.0, [(1.0, 4.0)], camera_mode="gimbal")
    z_ramp = _zoom_at(1.125, [(1.0, 4.0)], camera_mode="gimbal")
    z_mid = _zoom_at(2.5, [(1.0, 4.0)], camera_mode="gimbal")
    assert z_start == 1.0
    assert 1.01 < z_ramp < 1.06
    assert abs(z_mid - 1.07) < 1e-6

    step_sig = [100.0] * 15 + [200.0] * 15
    sm = _gaussian_smooth_1d(step_sig, sigma=4.0)
    assert len(sm) == 30
    assert 130.0 < sm[15] < 170.0



def test_hsv_cut_detector_bgm_ducking_teaser_and_colab_nb() -> None:
    import json
    import numpy as np
    from pro_studio.media.audio import build_bgm_ducking_filter
    from pro_studio.media.tracker import _is_shot_cut
    from pro_studio.state import ClipPlan, RenderOptions, ViralityScore

    # 1. HSV + luma shot-cut detector
    a = np.full((90, 160, 3), (30, 60, 180), dtype=np.uint8)
    b_same = np.full((90, 160, 3), (32, 62, 182), dtype=np.uint8)
    b_cut = np.full((90, 160, 3), (180, 140, 40), dtype=np.uint8)
    assert _is_shot_cut(a, b_same) is False
    assert _is_shot_cut(a, b_cut) is True

    # 2. Sidechain BGM ducking filter
    flt = build_bgm_ducking_filter(voice_idx=0, bgm_idx=1, audio_polish=True, bgm_volume=0.14)
    assert "sidechaincompress" in flt
    assert "amix=inputs=2" in flt
    assert "[aout]" in flt

    # 3. Teaser + BGM schema & Colab notebook JSON validity
    cp = ClipPlan(
        clip_id="c1",
        title="T",
        hook="H",
        start=10.0,
        end=45.0,
        teaser_start=38.0,
        teaser_end=40.5,
        virality=ViralityScore(overall=90, hook=90, flow=90, payoff=90, completeness=90),
        options=RenderOptions(bgm_path="music.mp3", bgm_volume=0.12),
    )
    assert cp.options.camera_mode == "tripod"
    assert cp.teaser_end == 40.5

    nb = json.loads(Path("pro_studio/colab_t4_launcher.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6



def test_resolve_llm_clips_by_sentence_id() -> None:
    from pro_studio.nodes.director import _resolve_llm_clips, _split_sentences
    from pro_studio.state import RenderOptions, WordToken

    words = [
        WordToken(start=0.0, end=0.3, text="Um,"),
        WordToken(start=0.4, end=1.0, text="Never"),
        WordToken(start=1.0, end=15.0, text="quit."),
        WordToken(start=15.5, end=32.0, text="That's the punchline!"),
    ]
    sents = _split_sentences(words)
    plans = _resolve_llm_clips(
        [
            {
                "title": "Never Quit",
                "hook": "Never Quit",
                "caption": "Punchline",
                "start_sid": "S0001",
                "end_sid": "S0002",
                "virality": {"overall": 94, "hook": 95, "flow": 93, "payoff": 96, "completeness": 95, "rationale": "Strong arc"},
            }
        ],
        sents,
        duration=40.0,
        requested_clips=1,
        default_opts=RenderOptions(),
    )
    assert len(plans) == 1
    assert plans[0].start == 0.32  # trimmed "Um," (0.4 - 0.08)
    assert plans[0].end == 32.25
    assert plans[0].virality.overall == 94
