"""C: reference P0 posture evaluator. P1 head/gesture intentionally not implemented."""
import math
import numpy as np
from config import CFG
from contracts import AnalysisResult, PostureEvent

def angles(pose):
    if not pose.detected or pose.person_count != 1 or pose.keypoints is None:
        return None
    k = np.asarray(pose.keypoints)
    if k.shape != (17,3):
        return None
    p = k[[5,6,11,12]]
    if not np.isfinite(p).all() or np.any(p[:,2] < CFG.keypoint_confidence):
        return None
    if pose.frame is not None:
        h,w = pose.frame.shape[:2]
        if np.any(p[:,0]<0) or np.any(p[:,0]>=w) or np.any(p[:,1]<0) or np.any(p[:,1]>=h):
            return None
    left,right = sorted(p[:2,:2], key=lambda pt: pt[0])
    S,H = p[:2,:2].mean(axis=0),p[2:,:2].mean(axis=0)
    if right[0]-left[0] < 8 or H[1]-S[1] < 8:
        return None
    return np.degrees([math.atan2(right[1]-left[1],right[0]-left[0]),
                       math.atan2(S[0]-H[0],H[1]-S[1])])

# Head direction (2D estimate from nose and eyes, not an angle in degrees or gaze)
HEAD_YAW_ON, HEAD_YAW_OFF = .25, .18
HEAD_DOWN_ON, HEAD_DOWN_OFF = .15, .10
HEAD_HOLD_SEC = 1.0

def head_measure(pose):
    if pose.keypoints is None:
        return None
    k = np.asarray(pose.keypoints)
    p = k[[0,1,2,5,6]]
    if not np.isfinite(p).all() or np.any(p[:,2] < CFG.keypoint_confidence):
        return None
    eyes = np.linalg.norm(k[1,:2]-k[2,:2]); width = abs(k[5,0]-k[6,0])
    if eyes < 6 or width < 8:
        return None
    return np.array([(k[0,0]-k[[1,2],0].mean())/eyes, (k[[5,6],1].mean()-k[0,1])/width])

class Analyzer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.baseline=None
        self.samples=[]
        self.cal_start=None
        self.cal_last=None
        self.last_t=None
        self.last_valid=False
        self.valid_sec=0.0
        self.events=[]
        self.pending={"shoulder":None,"torso":None}
        self.active={}
        self.await_recovery={}
        self.recovery_start=None
        self.stable_start=None
        self.head_samples=[]
        self.head_base=None
        self.head_state="front"
        self.head_cand=None
        self.head_since=None

    def calibrate(self, pose):
        a=angles(pose); t=pose.timestamp_sec
        if a is None or (self.cal_last is not None and t-self.cal_last>CFG.max_observation_gap_sec):
            self.samples=[]; self.cal_start=None; self.head_samples=[]
        self.cal_last=t
        if a is None:
            return False
        if self.cal_start is None: self.cal_start=t
        self.samples.append(a)
        h=head_measure(pose)
        if h is not None: self.head_samples.append(h)
        if t-self.cal_start >= CFG.calibration_duration_sec-1e-8:
            self.baseline=np.median(self.samples,axis=0)
            if len(self.head_samples)*2>=len(self.samples):
                self.head_base=np.median(self.head_samples,axis=0)
            return True
        return False

    def _finish(self, key, t, reason):
        e=self.active.pop(key)
        e.end_sec=max(e.start_sec,t)
        e.end_reason=reason
        return e

    def _head(self, pose, t):
        h = head_measure(pose)
        if h is None or self.head_base is None:
            self.head_state = "front"; self.head_cand = None
            return {"direction": "unknown", "yaw": None, "down": None}
        yaw = float(h[0]-self.head_base[0])
        down = float(1-h[1]/self.head_base[1]) if self.head_base[1] > 0 else 0.0
        s = self.head_state
        if down >= (HEAD_DOWN_OFF if s == "down" else HEAD_DOWN_ON):
            raw = "down"
        elif abs(yaw) >= (HEAD_YAW_OFF if s.startswith("image") else HEAD_YAW_ON):
            raw = "image_right" if yaw > 0 else "image_left"
        else:
            raw = "front"
        if raw == "front" or raw == s:
            self.head_state = raw; self.head_cand = None
        else:
            if self.head_cand != raw:
                self.head_cand = raw; self.head_since = t
            if t-self.head_since >= HEAD_HOLD_SEC-1e-8:
                self.head_state = raw; self.head_cand = None
        return {"direction": self.head_state, "yaw": round(yaw,3), "down": round(down,3)}

    def update(self, pose, t):
        a=angles(pose); ended=[]; started=[]; recovered=[]
        gap=self.last_t is not None and (t-self.last_t>CFG.max_observation_gap_sec or t<self.last_t)
        valid=a is not None and self.baseline is not None
        prev_t=self.last_t
        if valid and self.last_valid and not gap and prev_t is not None:
            self.valid_sec += max(0,t-prev_t)
        if not valid or gap:
            for k in list(self.active):
                ended.append(self._finish(k, prev_t if prev_t is not None else t, "observation_lost"))
            self.pending={k:None for k in self.pending}
            self.await_recovery.clear(); self.recovery_start=None; self.stable_start=None
            self.head_state="front"; self.head_cand=None
        self.last_t=t; self.last_valid=valid
        if not valid:
            return AnalysisResult(t,False,"OBSERVATION_LOST",events_ended=ended,
                                  feedback_message="Show both shoulders and hips.")
        ds,dt=map(float,a-self.baseline)
        for k,delta,threshold in (("shoulder",ds,CFG.shoulder_threshold_deg),("torso",dt,CFG.torso_threshold_deg)):
            x=abs(delta)
            if k in self.active:
                if x<CFG.release_threshold_deg:
                    e=self._finish(k,t,"normal_return")
                    ended.append(e); self.await_recovery[e.event_id]=e
            elif x>=threshold:
                if self.pending[k] is None: self.pending[k]=t
                if t-self.pending[k]>=CFG.event_duration_sec-1e-8:
                    e=PostureEvent(len(self.events)+1,k,self.pending[k])
                    self.events.append(e); self.active[k]=e; started.append(e); self.pending[k]=None
            else:
                self.pending[k]=None
        stable=abs(ds)<CFG.release_threshold_deg and abs(dt)<CFG.release_threshold_deg and not self.active
        if stable:
            if self.stable_start is None: self.stable_start=t
            if self.await_recovery:
                if self.recovery_start is None: self.recovery_start=t
                if t-self.recovery_start>=CFG.recovery_stable_sec-1e-8:
                    for e in self.await_recovery.values():
                        e.recovered=True; e.end_reason="recovered"; recovered.append(e)
                    self.await_recovery.clear(); self.recovery_start=None
        else:
            self.stable_start=None; self.recovery_start=None
            # only a recurrence of the same type cancels a pending recovery
            for k in self.active:
                self.await_recovery={i:e for i,e in self.await_recovery.items() if e.type!=k}
        head=self._head(pose,t)
        state="CORRECTION" if self.active else "PENDING" if any(v is not None for v in self.pending.values()) else "NORMAL"
        if self.active:
            msg="Balance shoulders and straighten torso." if len(self.active)==2 else (
                "Balance your shoulders." if "shoulder" in self.active else "Return torso toward neutral.")
        elif recovered: msg="Nice recovery!"
        elif state=="PENDING": msg="Keep your posture steady."
        elif head["direction"]=="down": msg="Lift your head."
        elif head["direction"].startswith("image"): msg="Face the audience."
        else: msg="Within your calibrated range."
        return AnalysisResult(t,True,state,ds,dt,list(self.active.values()),started,ended,recovered,
                              {"stable_sec":0.0 if self.stable_start is None else t-self.stable_start,"head":head},msg)

    def finalize(self,t):
        for k in list(self.active):
            self._finish(k,min(t,self.last_t) if self.last_t is not None else t,"session_ended")
        self.await_recovery.clear()
