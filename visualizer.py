"""C: starter OpenCV UI; graphical smoke requires cv2 + an actual display."""
import math
from audience import base_scene,overlay_reaction
from config import CFG

def mmss(sec,ceil=False):
    v=max(0,math.ceil(sec) if ceil else int(sec))
    return f"{v//60:02d}:{v%60:02d}"

class Visualizer:
    def __init__(self):
        import cv2
        self.cv2=cv2; self.bg=base_scene()

    def render(self,pose,analysis,reaction,session,now,report=None,entry=None,entry_error=""):
        c=self.cv2; img=self.bg.copy()
        def txt(s,x,y,scale=.56,color=(235,235,235)):
            c.putText(img,str(s),(x,y),c.FONT_HERSHEY_SIMPLEX,scale,color,1,c.LINE_AA)
        t=session.snapshot(now)
        txt("POSECOACH",30,36,.8)
        txt("MOCK / PROTOTYPE" if pose is None or pose.frame is None else "PROTOTYPE",650,36,.5)
        if pose is not None and pose.frame is not None:
            f=pose.frame.copy()
            if pose.keypoints is not None:
                k=pose.keypoints
                for a,b in [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]:
                    if min(k[a,2],k[b,2])>=CFG.keypoint_confidence:
                        c.line(f,tuple(k[a,:2].astype(int)),tuple(k[b,:2].astype(int)),(100,235,110),2)
                for x,y,p in k:
                    if p>=CFG.keypoint_confidence: c.circle(f,(int(x),int(y)),4,(100,235,110),-1)
            img[100:375,315:645]=c.resize(f,(330,275))
        txt(session.state,60,120,.65)
        if session.state=="READY":
            txt("Target: "+(entry if entry is not None else mmss(session.target_sec)),60,155,.7)
            txt("Type MMSS then SPACE",60,185,.52)
            if entry_error: txt(entry_error,60,215,.42,(100,130,250))
        else:
            txt("Target "+mmss(session.target_sec),60,155)
            txt(("OVER +" + mmss(t["overtime_sec"])) if t["evaluation_duration_sec"]>=session.target_sec else
                ("Left "+mmss(t["remaining_sec"],True)),60,185,.65,(80,160,255) if t["evaluation_duration_sec"]>=session.target_sec else (235,235,235))
            txt("Elapsed "+mmss(t["evaluation_duration_sec"]),60,215)
        if analysis:
            def angle(x): return "--" if x is None else f"{x:+.1f} deg"
            txt("Shoulder "+angle(analysis.shoulder_delta_deg),670,145,.49)
            txt("Torso "+angle(analysis.torso_delta_deg),670,175,.49)
            txt(analysis.feedback_message,40,410,.55)
        if t["time_feedback_active"]: txt("TIME UP - finish with key points.",40,435,.62,(100,180,255))
        overlay_reaction(img,reaction)
        if report is not None and session.state=="RESULT":
            c.rectangle(img,(220,100),(740,385),(36,23,36),-1)
            txt("SESSION RESULT",245,144,.8)
            txt("Target "+mmss(report["target_duration_sec"])+" / Actual "+mmss(report["evaluation_duration_sec"]),245,180)
            txt("Overtime "+mmss(report["overtime_sec"]),245,210)
            txt("Shoulder events: "+str(report["shoulder"]["event_count"]),245,250)
            txt("Torso events: "+str(report["torso"]["event_count"]),245,280)
            txt("R: Retry   ESC: Exit",245,340)
        txt("SPACE: Start / Finish    R: Retry    ESC: Exit",25,626,.48)
        return img
