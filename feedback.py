"""C: deterministic on-screen simulated audience cues, not emotion inference."""
from config import CFG
from contracts import ReactionEvent

class Feedback:
    def __init__(self):
        self.reset()
    def reset(self):
        self.current=None; self.last={}; self.seq=0
        self.counts={"smile":0,"yawn":0,"clap":0}
        self.last_reminder={}; self.smiled_for_stable=False

    def update(self,a):
        t=a.timestamp_sec
        if self.current and t>=self.current.expires_sec: self.current=None
        if not a.valid_observation:
            self.current=None; self.smiled_for_stable=False
            return None
        typ=None; ids=[]; reason=""
        if a.active_events:
            self.smiled_for_stable=False
            if self.current and self.current.type!="yawn": self.current=None
            eligible=[e for e in a.active_events if e.event_id not in self.last_reminder or
                      t-self.last_reminder[e.event_id]>=CFG.reminder_interval_sec]
            if eligible: typ="yawn"; ids=[e.event_id for e in eligible]; reason="correction_needed"
        elif a.events_recovered:
            typ="clap"; ids=[e.event_id for e in a.events_recovered]; reason="recovered"
            if self.current and self.current.type=="yawn": self.current=None
        elif a.state!="NORMAL":
            self.smiled_for_stable=False
            if self.current and self.current.type=="smile": self.current=None
        elif a.session_summary.get("stable_sec",0)>=CFG.smile_stable_sec and not self.smiled_for_stable:
            typ="smile"; reason="posture_stable"
        if typ and (typ=="clap" or t-self.last.get(typ,float("-inf"))>=CFG.reaction_cooldown_sec):
            self.seq+=1
            n=3 if typ=="clap" else 2
            seats=[(self.seq+i)%CFG.audience_count for i in range(n)]
            self.current=ReactionEvent(self.seq,typ,ids,seats,t,t+CFG.reaction_ttl_sec,reason)
            self.last[typ]=t; self.counts[typ]+=1
            if typ=="smile": self.smiled_for_stable=True
            if typ=="yawn":
                for i in ids: self.last_reminder[i]=t
        return self.current
