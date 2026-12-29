import sys
import time
import cv2
import numpy as np
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(
    0,str(Path(__file__).resolve().parents[1])
)

from inference import DXSource
from presenter_tracker import PresenterTracker
from postprocess import decode_candidates, select_presenter

EDGES = [
    (0,1),(0,2),(1,3),(2,4),
    (5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16)
]

source = DXSource(camera=0)
tracker = PresenterTracker()


def render():
    start=time.monotonic()

    raw=source.read()
    candidates=decode_candidates(raw)

    img=raw.frame.copy()
    h,w=img.shape[:2]

    selected=tracker.select(candidates,w,raw.timestamp_sec,raw.frame)

    for i,c in enumerate(candidates):
        chosen=i==selected

        color=(
            (60,240,80) if chosen
            else (0,220,255) if c["full_body"]
            else (0,140,255)
        )

        x1,y1,x2,y2=c["bbox"].astype(int)
        k=c["evaluation_keypoints"]

        label=(
            "PRESENTER" if chosen
            else "FULL BODY" if c["full_body"]
            else "PARTIAL"
        )

        cv2.rectangle(
            img,(x1,y1),(x2,y2),color,3
        )

        cv2.putText(
            img,f"{label} {c['visible_count']}/17" ,
            (x1,max(25,y1-10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            .8,color,2
        )

        for a,b in EDGES:
            if (
                np.isfinite(k[[a,b]]).all()
                and min(k[a,2],k[b,2])>=.5
            ):
                cv2.line(
                    img,
                    tuple(k[a,:2].astype(int)),
                    tuple(k[b,:2].astype(int)),
                    color,3
                )

        for x,y,conf in k:
            if np.isfinite([x,y,conf]).all() and conf>=.5:
                cv2.circle(
                    img,(int(x),int(y)),5,color,-1
                )

    elapsed=time.monotonic()-start
    fps=1/max(elapsed,1e-6)

    img=cv2.resize(
        img,(960,int(h*960/w))
    )

    texts=[
        f"People: {len(candidates)}",
        f"Full body: {sum(c['full_body'] for c in candidates)}",
        f"Selected: {selected is not None}",
        f"Tracking: {tracker.state}",
        f"Pipeline + draw: {fps:.1f} FPS",
        f"DX inference: {raw.inference_ms:.1f} ms"
    ]

    for i,text in enumerate(texts):
        cv2.putText(
            img,text,(15,25+i*25),
            cv2.FONT_HERSHEY_SIMPLEX,
            .6,(255,255,255),2
        )

    ok,jpg=cv2.imencode(
        ".jpg",img,
        [cv2.IMWRITE_JPEG_QUALITY,75]
    )

    return jpg.tobytes() if ok else None


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0]=="/":
            self.send_response(200)
            self.send_header("Content-Type","text/html")
            self.end_headers()

            self.wfile.write(b"""
            <html>
            <body style="background:#161b22;color:white;
                         font-family:Arial;text-align:center">
            <h2>PoseCoach - Live NPU Debug</h2>
            <img src="/stream"
                 style="max-width:95%;border-radius:12px">
            <p>Green: Presenter | Yellow: Full body |
               Orange: Partial</p>
            </body>
            </html>
            """)
            return

        if self.path!="/stream":
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header(
            "Content-Type",
            "multipart/x-mixed-replace; boundary=frame"
        )
        self.end_headers()

        try:
            while True:
                frame=render()

                if frame is None:
                    continue

                self.wfile.write(
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    +frame+b"\r\n"
                )

        except (
            BrokenPipeError,
            ConnectionResetError
        ):
            pass


server=HTTPServer(("127.0.0.1",8765),Handler)

try:
    print("PoseCoach preview: port 8765",flush=True)
    server.serve_forever()

finally:
    server.server_close()
    source.close()
