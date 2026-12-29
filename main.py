"""PoseCoach starter. --smoke is deterministic, never runs hardware."""
import argparse, math, time
from pathlib import Path
from config import CFG
from session import Session
from analyzer import Analyzer
from feedback import Feedback
from report import build_report,save_report
from inference import mock_pose

def smoke(path,target=8):
    s=Session(target); a=Analyzer(); f=Feedback(); s.space(0.0)
    last=None; reactions=[]; started=0; recovered=0
    for i in range(260):
        now=i/20
        if s.state=="CALIBRATING":
            if a.calibrate(mock_pose(now,-1,i)):
                s.calibrated(now)
        elif s.state=="RUNNING":
            rel=s.elapsed(now)
            last=a.update(mock_pose(now,rel,i),rel)
            started+=len(last.events_started); recovered+=len(last.events_recovered)
            ev=f.update(last)
            if ev and ev.reaction_id not in reactions:
                reactions.append(ev.reaction_id)
                print(f"[MOCK] {rel:.2f}s reaction={ev.type}")
            s.tick(now)
            if rel>=14.9: break
    # Run to 15 seconds of evaluation, independent of synthetic frame-loop count.
    while s.elapsed(now)<15.0:
        now+=.05; rel=s.elapsed(now)
        last=a.update(mock_pose(now,rel,int(now*20)),rel)
        started+=len(last.events_started); recovered+=len(last.events_recovered)
        ev=f.update(last)
        if ev and ev.reaction_id not in reactions:
            reactions.append(ev.reaction_id); print(f"[MOCK] {rel:.2f}s reaction={ev.type}")
        s.tick(now)
    s.space(now); a.finalize(s.elapsed(now))
    result=build_report(s,a,f,now,"mock")
    save_report(path,result)
    assert result["shoulder"]["event_count"]>=1 and result["torso"]["event_count"]>=1
    assert f.counts["smile"]>=1 and f.counts["yawn"]>=1 and f.counts["clap"]>=1
    if target<15: assert result["time_feedback_count"]>=1
    print(f"SMOKE PASS | events={started} recovered={recovered} reactions={f.counts}")
    print(f"MOCK ONLY / target={target}s elapsed={result['evaluation_duration_sec']}s report={path}")
    return result

def interactive(args):
    from visualizer import Visualizer
    from postprocess import decode
    import cv2
    from inference import DXSource
    source=None
    if args.source=="camera":
        if not args.experimental_camera: raise SystemExit("Real camera decoder requires --experimental-camera after model verification.")
        source=DXSource(args.model.resolve(),args.camera)
    vis=Visualizer(); s=Session(args.target); a=Analyzer(); f=Feedback()
    digits=f"{args.target//60:02d}{args.target%60:02d}"; edited=False; error=""
    pose=None; analysis=None; reaction=None; result=None; seq=0; last_save=0; failures=0
    save_path=args.output
    last_space_seen=float("-inf")
    try:
        while True:
            now=time.monotonic()
            try:
                if source:
                    pose=decode(source.read())
                else:
                    pose=mock_pose(now,s.elapsed(now) if s.state=="RUNNING" else -1,seq,True)
                failures=0
            except (OSError,RuntimeError,ValueError) as exc:
                from contracts import PoseResult
                pose=PoseResult(seq,now,None,0,False,invalid_reason=str(exc))
                failures+=1; print("Camera/model failure:",exc)
                if failures>=3:
                    s.stop(now); a.finalize(s.elapsed(now)); save_report(save_path,build_report(s,a,f,now,args.source)); break
            seq+=1
            if s.state=="CALIBRATING" and a.calibrate(pose):
                s.calibrated(now); last_save=now
            if s.state=="RUNNING":
                analysis=a.update(pose,s.elapsed(now)); reaction=f.update(analysis); s.tick(now)
                if now-last_save>=CFG.report_interval_sec:
                    save_report(save_path,build_report(s,a,f,now,args.source)); last_save=now
            shown=vis.render(pose,analysis,reaction,s,now,result,digits[:2]+":"+digits[2:],error)
            if args.source=="mock": cv2.putText(shown,"SYNTHETIC POSE - NOT NPU",(28,60),cv2.FONT_HERSHEY_SIMPLEX,.52,(80,200,250),1)
            cv2.imshow("PoseCoach Starter",shown)
            key=cv2.waitKey(20)&0xff
            if key==27:
                if s.state=="CALIBRATING":
                    s.reset(); a.reset(); f.reset(); continue
                if s.state=="RUNNING":
                    s.stop(now); a.finalize(s.elapsed(now)); save_report(save_path,build_report(s,a,f,now,args.source))
                break
            if key==ord('r') and s.state=="RESULT":
                s.reset(); a.reset(); f.reset(); result=None; reaction=None; analysis=None; edited=False
                save_path=args.output.with_name(args.output.stem+"_"+str(int(time.time()*1000))+args.output.suffix)
            if s.state=="READY" and (48<=key<=57 or key==8):
                if not edited: digits="0000"; edited=True
                digits=(digits+chr(key))[-4:] if key!=8 else ("0"+digits[:-1])
                error=""
            if key==32:
                fresh_press=now-last_space_seen>0.35
                last_space_seen=now
                if not fresh_press: continue
                if s.state=="READY":
                    m,sec=int(digits[:2]),int(digits[2:])
                    if sec>=60 or m*60+sec==0:
                        error="Enter valid MMSS, nonzero."; continue
                    s.reset(m*60+sec)
                prev=s.state; s.space(now)
                if prev=="RUNNING" and s.state=="RESULT":
                    a.finalize(s.elapsed(now)); reaction=None
                    result=build_report(s,a,f,now,args.source); save_report(save_path,result)
    finally:
        if source: source.close()
        cv2.destroyAllWindows()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true",help="headless deterministic synthetic test")
    p.add_argument("--source",choices=["mock","camera"],default="mock")
    p.add_argument("--experimental-camera",action="store_true",help="explicitly opt in to unverified real adapter")
    p.add_argument("--target",type=int,default=None)
    p.add_argument("--camera",type=int,default=CFG.camera_index)
    p.add_argument("--model",type=Path,default=CFG.model_path)
    p.add_argument("--output",type=Path,default=Path("results/session.json"))
    args=p.parse_args()
    args.target=args.target if args.target is not None else (8 if args.smoke else CFG.default_target_sec)
    if not 1<=args.target<=5999: p.error("target must be 1..5999 sec")
    if args.smoke:
        if args.source!="mock": p.error("--smoke is mock only")
        smoke(args.output,args.target)
    else: interactive(args)

if __name__=="__main__": main()
