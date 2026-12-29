"""A owns camera / preprocessing / DX engine. Real path is experimental until kit validation."""
import time
import numpy as np
from config import CFG
from contracts import InferenceResult, PoseResult

def letterbox(frame,size=640):
    import cv2
    h,w=frame.shape[:2]
    ratio=min(size/w,size/h)
    nw,nh=max(1,round(w*ratio)),max(1,round(h*ratio))
    resized=cv2.resize(frame,(nw,nh))
    left,top=(size-nw)//2,(size-nh)//2
    canvas=np.full((size,size,3),114,np.uint8)
    canvas[top:top+nh,left:left+nw]=resized
    rgb=cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb[None]),(ratio,ratio),(left,top)

class DXSource:

    def __init__(self,model_path=None,camera=0):
        import cv2
        import os
        from pathlib import Path
        from dx_engine import InferenceEngine
        from latest_camera import LatestCamera

        self.cv2=cv2
        self.model_path=Path(model_path or CFG.model_path)

        self.engine=InferenceEngine(str(self.model_path))

        self.cap=cv2.VideoCapture(camera,cv2.CAP_V4L2)

        self.cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG")
        )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
        self.cap.set(cv2.CAP_PROP_FPS,30)

        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError("Camera open failed")

        self.seq=0

        # 0: synchronous / 1: asynchronous camera capture
        self.async_capture=(
            os.environ.get("POSE_ASYNC_CAPTURE","0")=="1"
        )

        self.camera_thread=(
            LatestCamera(self.cap)
            if self.async_capture else None
        )

        mode="ASYNC CAMERA" if self.async_capture else "SYNC CAMERA"
        print("Capture mode:",mode)

    def read(self):
        capture_start=time.monotonic()

        if self.camera_thread is not None:
            frame,timestamp=self.camera_thread.read()

        else:
            ok,frame=self.cap.read()
            timestamp=time.monotonic()

            if not ok:
                raise RuntimeError("Camera read failed")

        prep_start=time.monotonic()

        inp,scale,pad=letterbox(frame,CFG.input_size)

        start=time.monotonic()

        outputs=self.engine.run([inp.reshape(-1)])

        ms=(time.monotonic()-start)*1000

        self.last_timing={
            "capture_ms":(prep_start-capture_start)*1000,
            "preprocess_ms":(start-prep_start)*1000,
            "inference_ms":ms
        }

        self.seq+=1

        return InferenceResult(
            self.seq,
            timestamp,
            frame,
            [np.asarray(o) for o in outputs],
            self.model_path.name,
            frame.shape[:2],
            (CFG.input_size,CFG.input_size),
            scale,
            pad,
            ms
        )

    def capture_stats(self):
        if self.camera_thread is not None:
            return self.camera_thread.stats()

        return {
            "captured":self.seq,
            "consumed":self.seq,
            "skipped":0
        }

    def close(self):
        if self.camera_thread is not None:
            self.camera_thread.close()
        else:
            self.cap.release()


def mock_pose(timestamp,relative_sec,frame_id=0,with_frame=False):
    """Synthetic original-pixel joints; NOT NPU output."""
    k=np.zeros((17,3),np.float32)
    k[:]=[320,160,0.95]
    k[0]=[320,88,.95]; k[1]=[307,80,.95]; k[2]=[333,80,.95]
    k[3]=[295,87,.95]; k[4]=[345,87,.95]
    k[5]=[260,160,.95]; k[6]=[380,160,.95]
    k[7]=[240,215,.95]; k[8]=[400,215,.95]
    k[9]=[210,195,.95]; k[10]=[430,195,.95]
    k[11]=[280,290,.95]; k[12]=[360,290,.95]
    k[13]=[280,380,.95]; k[14]=[360,380,.95]
    k[15]=[270,450,.95]; k[16]=[370,450,.95]
    if 5.6<=relative_sec<8.0:
        k[6,1]+=34
    if 10.5<=relative_sec<12.6:
        k[:11,0]+=42
    frame=np.full((480,640,3),26,np.uint8) if with_frame else None
    return PoseResult(frame_id,timestamp,frame,1,True,np.array([170,55,470,465],np.float32),k)
