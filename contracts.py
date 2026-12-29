"""Shared A -> B -> C data contracts. No display or DX dependencies."""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

@dataclass
class InferenceResult:
    frame_id: int
    timestamp_sec: float
    frame: np.ndarray
    raw_outputs: list[np.ndarray]
    model_name: str
    original_shape: tuple[int, int]
    input_shape: tuple[int, int]
    scale_xy: tuple[float, float]
    pad_xy: tuple[int, int]
    inference_ms: float

@dataclass
class PoseResult:
    frame_id: int
    timestamp_sec: float
    frame: Optional[np.ndarray]
    person_count: int
    detected: bool
    bbox: Optional[np.ndarray] = None
    keypoints: Optional[np.ndarray] = None
    invalid_reason: Optional[str] = None
    face_visible: Optional[bool] = None
    face_bbox: Optional[np.ndarray] = None

@dataclass
class PostureEvent:
    event_id: int
    type: str
    start_sec: float
    end_sec: Optional[float] = None
    end_reason: Optional[str] = None
    recovered: bool = False

    def as_dict(self):
        return {"event_id": self.event_id, "type": self.type,
                "start_sec": round(self.start_sec, 3),
                "end_sec": None if self.end_sec is None else round(self.end_sec, 3),
                "duration_sec": None if self.end_sec is None else round(self.end_sec-self.start_sec, 3),
                "end_reason": self.end_reason, "recovered": self.recovered}

@dataclass
class AnalysisResult:
    timestamp_sec: float
    valid_observation: bool
    state: str
    shoulder_delta_deg: Optional[float] = None
    torso_delta_deg: Optional[float] = None
    active_events: list[PostureEvent] = field(default_factory=list)
    events_started: list[PostureEvent] = field(default_factory=list)
    events_ended: list[PostureEvent] = field(default_factory=list)
    events_recovered: list[PostureEvent] = field(default_factory=list)
    session_summary: dict = field(default_factory=dict)
    feedback_message: str = ""

@dataclass
class ReactionEvent:
    reaction_id: int
    type: str
    source_event_ids: list[int]
    audience_ids: list[int]
    created_sec: float
    expires_sec: float
    reason: str
