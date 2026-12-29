"""C: summary and atomic JSON save. No original images are stored."""
import json, os
from pathlib import Path

def build_report(session, analyzer, feedback, now, source):
    r=session.snapshot(now)
    elapsed=r["evaluation_duration_sec"]
    valid=min(elapsed,analyzer.valid_sec)
    events=[e.as_dict() for e in analyzer.events]
    r.update({"source":source,"verified_hardware":False if source=="mock" else None,
              "valid_observation_sec":round(valid,3),
              "valid_observation_ratio":round(valid/elapsed,4) if elapsed else None,
              "events":events,"reaction_counts":dict(feedback.counts),
              "head_lowering":{"enabled":False},"gesture_repetition":{"enabled":False}})
    for k in ("shoulder","torso"):
        ev=[e for e in events if e["type"]==k]
        duration=sum(e["duration_sec"] or 0 for e in ev)
        # During periodic snapshots active events are accounted up to last valid evaluation.
        duration+=sum(max(0,(analyzer.last_t or 0)-e["start_sec"]) for e in ev if e["end_sec"] is None)
        r[k]={"event_count":len(ev),"event_duration_sec":round(duration,3),
              "recovered_count":sum(e["recovered"] for e in ev),
              "stable_ratio":round(max(0,1-duration/valid),4) if valid else None}
    return r

def save_report(path, report):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    os.replace(tmp,p)
