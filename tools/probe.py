"""Headless kit checks. Raw inference uses zeros (not accuracy benchmark)."""
import argparse, importlib, pathlib, shutil, subprocess, sys, time
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from config import CFG

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=pathlib.Path,default=CFG.model_path)
    p.add_argument("--npu",action="store_true")
    p.add_argument("--camera",type=int,default=None)
    p.add_argument("--decode",action="store_true",help="experimental coordinate decode on captured frame")
    args=p.parse_args()
    if args.decode and (not args.npu or args.camera is None): p.error("--decode needs --npu --camera")
    frame=None
    print("Python:",sys.version.split()[0],"numpy:",np.__version__)
    for name in ("cv2","dx_engine"):
        try:
            m=importlib.import_module(name); print(name, getattr(m,"__version__","installed"),m.__file__)
        except ImportError as e: print(name,"UNAVAILABLE",e)
    for name in ("parse_model","run_model","dxrt-cli","dxcli"):
        print(name,shutil.which(name))
    print("MODEL:",args.model,args.model.is_file())
    if shutil.which("lspci"):
        for line in subprocess.run(["lspci"],capture_output=True,text=True).stdout.splitlines():
            if "deepx" in line.lower(): print("PCIe:",line)
    if args.camera is not None:
        import cv2
        c=cv2.VideoCapture(args.camera)
        try:
            ok,frame=c.read()
            if not ok: raise RuntimeError("camera capture failed")
            print("CAMERA PASS",frame.shape,frame.dtype)
        finally: c.release()
    if args.npu:
        if not args.model.is_file(): raise FileNotFoundError(args.model)
        from dx_engine import InferenceEngine
        engine=InferenceEngine(str(args.model))
        if frame is not None:
            from inference import letterbox
            tensor,scale,pad=letterbox(frame)
            inp=tensor.reshape(-1)
            print("NPU input: real camera frame (no recording)")
        else:
            inp=np.zeros(640*640*3,dtype=np.uint8)
            print("NPU input: synthetic zero buffer (not accuracy test)")
        if hasattr(engine,"get_input_size"):
            shape=engine.get_input_size()
            print("engine input size:",shape)
            if isinstance(shape,(int,np.integer)) and shape!=inp.nbytes:
                raise RuntimeError("expected one 640x640 RGB uint8 input; check parse_model first")
        start=time.monotonic()
        outputs=engine.run([inp])
        print("NPU RAW CALL PASS",round((time.monotonic()-start)*1000,2),"ms (one invocation, not FPS)")
        for i,o in enumerate(outputs):
            a=np.asarray(o)
            print("OUTPUT",i,"shape",a.shape,"dtype",a.dtype,"min/max",float(a.min()),float(a.max()))
        if args.decode:
            from contracts import InferenceResult
            from postprocess import decode
            raw=InferenceResult(1,start,frame,[np.asarray(o) for o in outputs],args.model.name,frame.shape[:2],(640,640),scale,pad,(time.monotonic()-start)*1000)
            pose=decode(raw)
            print("EXPERIMENTAL DECODE", "person_count=",pose.person_count,"detected=",pose.detected,"reason=",pose.invalid_reason)
            if pose.keypoints is not None:
                print("bbox:",pose.bbox.tolist(),"shoulder/hip:",pose.keypoints[[5,6,11,12]].tolist())
if __name__=="__main__": main()
