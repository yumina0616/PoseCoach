"""Shared v3.2 defaults; change via one file across A/B/C."""
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Config:
    model_dir: Path = Path.home() / "Workspace/dx-all-suite/workspace/res/models"
    model_name: str = "yolo26s-pose.dxnn"
    input_size: int = 640
    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    person_confidence: float = 0.3
    keypoint_confidence: float = 0.5
    calibration_duration_sec: float = 3.0
    shoulder_threshold_deg: float = 10.0
    torso_threshold_deg: float = 10.0
    release_threshold_deg: float = 8.0
    event_duration_sec: float = 1.0
    max_observation_gap_sec: float = 0.3
    smile_stable_sec: float = 5.0
    recovery_stable_sec: float = 2.0
    reaction_ttl_sec: float = 2.0
    reaction_cooldown_sec: float = 5.0
    reminder_interval_sec: float = 10.0
    report_interval_sec: float = 5.0
    default_target_sec: int = 180
    time_reminder_interval_sec: float = 15.0
    time_feedback_ttl_sec: float = 3.0
    key_debounce_sec: float = 0.5
    audience_count: int = 6
    enable_head_lowering: bool = False  # P1, validation required
    enable_gesture_repetition: bool = False  # P1
    enable_face: bool = False  # P1

    @property
    def model_path(self):
        return self.model_dir / self.model_name

CFG = Config()
