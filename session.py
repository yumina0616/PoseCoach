"""Shared state machine; times supplied from a monotonic clock."""
from config import CFG

class Session:
    def __init__(self, target_sec=CFG.default_target_sec):
        self.reset(target_sec)

    def reset(self, target_sec=None):
        self.target_sec = self.target_sec if target_sec is None else int(target_sec)
        if not 1 <= self.target_sec <= 5999:
            raise ValueError("target time must be 00:01–99:59")
        self.state = "READY"
        self.started_at = None
        self.ended_at = None
        self.last_space = float("-inf")
        self.time_feedback_events = []
        self.time_feedback_until = float("-inf")

    def space(self, now):
        if now - self.last_space < CFG.key_debounce_sec:
            return
        self.last_space = now
        if self.state == "READY":
            self.state = "CALIBRATING"
        elif self.state == "RUNNING":
            self.stop(now)

    def calibrated(self, now):
        if self.state != "CALIBRATING":
            raise RuntimeError("not calibrating")
        self.started_at = now
        self.state = "RUNNING"

    def stop(self, now):
        if self.state == "RUNNING":
            self.ended_at = now
            self.state = "RESULT"

    def elapsed(self, now):
        if self.started_at is None:
            return 0.0
        return max(0.0, (self.ended_at if self.ended_at is not None else now) - self.started_at)

    def tick(self, now):
        elapsed = self.elapsed(now)
        if self.state == "RUNNING" and elapsed >= self.target_sec:
            if not self.time_feedback_events or elapsed-self.time_feedback_events[-1] >= CFG.time_reminder_interval_sec:
                self.time_feedback_events.append(elapsed)
                self.time_feedback_until = now + CFG.time_feedback_ttl_sec

    def snapshot(self, now):
        elapsed = self.elapsed(now)
        return {"state": self.state, "target_duration_sec": self.target_sec,
                "evaluation_duration_sec": round(elapsed,3),
                "remaining_sec": max(0.0,self.target_sec-elapsed),
                "overtime_sec": round(max(0.0,elapsed-self.target_sec),3),
                "unused_target_sec": round(max(0.0,self.target_sec-elapsed),3),
                "time_feedback_count": len(self.time_feedback_events),
                "time_feedback_events": [round(x,3) for x in self.time_feedback_events],
                "time_feedback_active": self.state=="RUNNING" and now < self.time_feedback_until}
