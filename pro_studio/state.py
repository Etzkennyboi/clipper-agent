"""Pydantic data contracts and LangGraph JobState schema for Pro Studio."""
from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional, TypedDict

from pydantic import BaseModel, Field


class WordToken(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str


class TimelineInterval(BaseModel):
    src_start: float = Field(ge=0.0)
    src_end: float = Field(gt=0.0)
    dst_start: float = Field(ge=0.0)
    dst_end: float = Field(gt=0.0)


class ViralityScore(BaseModel):
    overall: int = Field(ge=0, le=100)
    hook: int = Field(ge=0, le=100)
    flow: int = Field(ge=0, le=100)
    payoff: int = Field(ge=0, le=100)
    completeness: int = Field(ge=0, le=100)
    rationale: str = ""


class RenderOptions(BaseModel):
    caption_style: Literal["bolt", "hormozi", "minimal", "cinema"] = "bolt"
    layout: Literal["auto", "fill", "split_podcast", "split_gaming", "blur_wide"] = "auto"
    camera_mode: Literal["tripod", "gimbal", "opus_punch"] = "tripod"
    lut_name: Optional[str] = "slay-05-portrait"
    lut_strength: float = Field(default=0.55, ge=0.0, le=1.0)
    cas: float = Field(default=0.35, ge=0.0, le=1.0)
    vignette: str = "PI/6"
    silence_cut: bool = True
    beat_zoom: bool = True
    audio_polish: bool = True
    broll: bool = False
    bgm_path: Optional[str] = None
    bgm_volume: float = Field(default=0.14, ge=0.02, le=0.5)


class ClipPlan(BaseModel):
    clip_id: str
    title: str
    hook: str
    caption: str = ""
    tags: list[str] = Field(default_factory=list)
    broll_keyword: Optional[str] = None
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    teaser_start: Optional[float] = Field(default=None, ge=0.0)
    teaser_end: Optional[float] = Field(default=None, gt=0.0)
    virality: ViralityScore
    options: RenderOptions = Field(default_factory=RenderOptions)


class QAVerdict(BaseModel):
    clip_id: str
    passed: bool
    issues: list[str] = Field(default_factory=list)
    patch: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)


class ClipResult(BaseModel):
    clip_id: str
    title: str
    hook: str
    virality: ViralityScore
    options: RenderOptions
    video_path: str
    cover_path: str = ""
    kit_path: str = ""
    sheet_path: str = ""
    ass_path: str = ""
    duration_sec: float = 0.0
    elapsed_sec: float = 0.0
    retries: int = 0
    qa: Optional[QAVerdict] = None


class JobState(TypedDict, total=False):
    job_id: str
    source: str
    content_mode: str
    requested_clips: int
    default_options: dict[str, Any]
    override_plan: Optional[list[dict[str, Any]]]
    analyze_only: bool
    job_dir: str
    video_path: str
    is_audio_only: bool
    video_id: str
    srt_path: Optional[str]
    video_meta: dict[str, Any]
    heatmap: list[dict[str, Any]]
    chapters: list[dict[str, Any]]
    audio_peaks: list[dict[str, Any]]
    detected_mode: str
    keyframes: list[str]
    words: list[dict[str, Any]]
    clips: list[dict[str, Any]]
    worker_outputs: Annotated[list[dict[str, Any]], operator.add]
    results_by_id: dict[str, dict[str, Any]]
    retries_by_id: dict[str, int]
    qa_verdicts: dict[str, dict[str, Any]]
    stage: str
    logs: Annotated[list[str], operator.add]
    error: Optional[str]
