"""B: browser view of the guided live check. Localhost only, no images saved."""
import json, pathlib, sys, threading, time
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2
from analyzer import Analyzer
from inference import DXSource
from postprocess import decode

STEPS = [("정면 보기", 5), ("고개를 왼쪽으로 돌리고 유지", 5), ("정면 보기", 4), ("고개를 오른쪽으로 돌리고 유지", 5),
         ("정면 보기", 4), ("고개를 숙이고 유지", 5), ("정면 보기", 4)]
LINKS = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
S = {"phase": "대기", "instr": "시작 버튼을 누르세요", "left": "", "state": "", "shoulder": None, "torso": None,
     "fps": 0, "visible": "", "head": "", "log": [], "summary": []}
frame_jpg, start_req = [None], threading.Event()

def draw(pose):
    if pose.frame is None: return
    f, k = pose.frame.copy(), pose.keypoints
    if k is not None:
        for i, j in LINKS:
            if min(k[i,2], k[j,2]) >= .5:
                cv2.line(f, (int(k[i,0]), int(k[i,1])), (int(k[j,0]), int(k[j,1])), (90,230,110), 3)
        for x, y, c in k:
            if c >= .5: cv2.circle(f, (int(x), int(y)), 6, (90,230,110), -1)
    frame_jpg[0] = cv2.imencode(".jpg", cv2.resize(f, (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()

def worker():
    try:
        src = DXSource(); a = Analyzer(); phase = "idle"; times = []
        while True:
            pose = decode(src.read()); now = time.monotonic(); draw(pose)
            times = [t for t in times if now - t < 2] + [now]; S["fps"] = round(len(times) / 2, 1)
            k = pose.keypoints
            S["visible"] = "어깨 %s / 골반 %s" % tuple("보임" if k is not None and min(k[i,2], k[j,2]) >= .5 else "안 보임" for i, j in ((5,6),(11,12)))
            if start_req.is_set():
                start_req.clear(); a.reset(); phase = "wait"; go = now + 5
                S.update(phase="준비", instr="카메라 앞에 똑바로 서세요", log=[], summary=[], state="")
            if phase == "wait":
                S["left"] = "%d초" % max(0, go - now + 1)
                if now >= go:
                    phase = "cal"; S.update(phase="보정", instr="움직이지 말고 똑바로 (3초 보정)", left="")
            elif phase == "cal":
                if a.calibrate(pose):
                    phase = "run"; t0 = now; idx = 0; end = now + STEPS[0][1]; n = valid = 0; got = []
                    S.update(phase="점검", instr=STEPS[0][0])
            elif phase == "run":
                r = a.update(pose, now - t0); n += 1; valid += r.valid_observation
                S.update(state=r.state, shoulder=r.shoulder_delta_deg, torso=r.torso_delta_deg, left="%d초" % max(0, end - now + 1))
                h = r.session_summary.get("head", {}); S["head"] = {"front": "정면", "down": "숙임", "image_left": "화면 왼쪽", "image_right": "화면 오른쪽"}.get(h.get("direction"), "판단 불가")
                if h.get("yaw") is not None: S["head"] += " (좌우 %.2f, 숙임 %.2f)" % (h["yaw"], h["down"])
                tag = "고개:" + S["head"].split(" (")[0]
                if tag not in got: got.append(tag)
                for label, evs in (("시작", r.events_started), ("종료", r.events_ended), ("교정성공", r.events_recovered)):
                    for e in evs:
                        got.append(label + ":" + e.type); S["log"].append("%.1f초 %s %s" % (now - t0, label, e.type))
                if now >= end:
                    S["summary"].append("%s | 관찰 %d%% | %s" % (STEPS[idx][0], 100 * valid // max(n, 1), ", ".join(got) or "이벤트 없음"))
                    idx += 1; n = valid = 0; got = []
                    if idx == len(STEPS):
                        phase = "idle"; S.update(phase="완료", instr="점검 끝. 다시 하려면 시작", left="")
                        (ROOT / "results" / "live_check.txt").write_text("\n".join(S["summary"] + S["log"] + ["fps %s" % S["fps"]]), encoding="utf-8")
                    else:
                        end = now + STEPS[idx][1]; S["instr"] = STEPS[idx][0]
    except Exception as e:
        S.update(phase="오류", instr=repr(e))

PAGE = """<!doctype html><meta charset="utf-8"><title>B 판정 점검</title>
<body style="font-family:sans-serif;background:#181622;color:#eee;text-align:center">
<h1 id="i" style="margin:8px"></h1><div id="s" style="font-size:20px"></div>
<img src="/stream" style="max-width:95%;max-height:60vh"><br>
<button onclick="fetch('/start',{method:'POST'})" style="font-size:22px;padding:8px 30px;margin:8px">시작</button>
<pre id="l" style="font-size:16px"></pre>
<script>setInterval(async()=>{const d=await(await fetch('/status')).json();
const n=v=>v===null?'--':v.toFixed(1);
i.textContent=d.instr+' '+d.left;
s.textContent='고개: '+d.head+' | '+d.phase+' | '+d.visible+' | '+d.state+' | 어깨 '+n(d.shoulder)+' 몸통 '+n(d.torso)+' | '+d.fps+' FPS';
l.textContent=d.summary.concat(d.log.slice(-6)).join(String.fromCharCode(10));},300)</script>"""

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, ctype, body):
        self.send_response(200); self.send_header("Content-Type", ctype); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        if self.path == "/start": start_req.set()
        self.send("text/plain", b"ok")
    def do_GET(self):
        if self.path == "/status": return self.send("application/json", json.dumps(S, default=float).encode())
        if self.path != "/stream": return self.send("text/html; charset=utf-8", PAGE.encode())
        self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
        try:
            while True:
                if frame_jpg[0]: self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + frame_jpg[0] + b"\r\n")
                time.sleep(.1)
        except OSError: pass

threading.Thread(target=worker, daemon=True).start()
ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
