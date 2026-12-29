import cv2
import time
import json
from pathlib import Path

configs = [
    ("default_720p",1280,720,None,None),
    ("MJPG_720p_30",1280,720,"MJPG",30),
    ("MJPG_480p_30",640,480,"MJPG",30)
]

results=[]

for name,w,h,codec,fps in configs:
    print("\n====",name,"====",flush=True)

    backend=cv2.CAP_V4L2 if codec else cv2.CAP_ANY
    cap=cv2.VideoCapture(0,backend)

    try:
        if codec:
            cap.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*codec)
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,h)

        if fps:
            cap.set(cv2.CAP_PROP_FPS,fps)

        if not cap.isOpened():
            print("Camera open failed")
            continue

        for _ in range(5):
            cap.read()

        count=0
        shape=None
        start=time.monotonic()

        for _ in range(60):
            ok,frame=cap.read()

            if not ok:
                break

            count+=1
            shape=list(frame.shape)

        elapsed=time.monotonic()-start

        result={
            "mode":name,
            "actual_shape":shape,
            "reported_fps":cap.get(cv2.CAP_PROP_FPS),
            "frames":count,
            "measured_fps":count/elapsed
        }

        results.append(result)
        print(json.dumps(result,indent=2),flush=True)

    finally:
        cap.release()

    time.sleep(1)

out=Path("results/benchmark/camera_benchmark.json")
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(results,indent=2))
print("SAVED:",out)
