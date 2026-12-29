"""B demo: posture judgement in the browser. Localhost only, no images saved."""
import json, pathlib, sys, threading, time
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2
from analyzer import Analyzer
from inference import DXSource
from postprocess import decode

LINKS = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
S = {"top": "시작을 누르고 똑바로 서세요", "cards": []}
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
    f = cv2.flip(cv2.resize(f, (960, 540)), 1)  # mirror view for the presenter
    frame_jpg[0] = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()

def card(name, delta, bad, plus, minus):
    side = plus if delta > 0 else minus
    detail = "%.1f도 (%s)" % (abs(delta), side) if abs(delta) >= 1 else "%.1f도" % abs(delta)
    level = "bad" if bad else "warn" if abs(delta) >= 10 else "ok"
    verdict = {"bad": "교정 필요", "warn": "확인 중", "ok": "정상"}[level]
    return [name, detail, verdict, level]

def judge(r):
    if not r.valid_observation:
        return "판정 불가: 어깨와 골반이 모두 보이게 서세요", []
    bad = {e.type for e in r.active_events}
    cards = [card("어깨 기울기", r.shoulder_delta_deg, "shoulder" in bad, "왼쪽 어깨가 내려감", "오른쪽 어깨가 내려감"),
             card("몸통 기울기", r.torso_delta_deg, "torso" in bad, "왼쪽으로 기울어짐", "오른쪽으로 기울어짐")]
    d = r.session_summary["head"]["direction"]
    text, verdict, level = {"front": ("정면", "정상", "ok"), "down": ("고개 숙임", "교정 필요", "bad"),
        "image_left": ("오른쪽을 봄", "교정 필요", "bad"), "image_right": ("왼쪽을 봄", "교정 필요", "bad"),
        "unknown": ("알 수 없음", "판단 불가", "none")}[d]
    cards.append(["고개 방향", text, verdict, level])
    top = "교정 필요" if any(c[3] == "bad" for c in cards) else "좋은 자세를 유지하고 있어요"
    if r.events_recovered: top = "교정 성공!"
    return top, cards

def worker():
    try:
        src = DXSource(); a = Analyzer(); phase = "idle"; hold = 0
        while True:
            pose = decode(src.read()); now = time.monotonic(); draw(pose)
            if start_req.is_set():
                start_req.clear(); a.reset(); phase = "wait"; go = now + 5; S["cards"] = []
            if phase == "wait":
                S["top"] = "똑바로 서세요: %d초" % max(0, go - now + 1)
                if now >= go: phase = "cal"
            elif phase == "cal":
                S["top"] = "기준 자세 측정 중 (움직이지 마세요, 골반까지 보여야 함)"
                if a.calibrate(pose): phase = "run"; t0 = now
            elif phase == "run":
                r = a.update(pose, now - t0); top, cards = judge(r)
                if r.events_recovered: hold = now + 2
                S["top"], S["cards"] = ("교정 성공!" if now < hold else top), cards
    except Exception as e:
        S["top"] = "오류: " + repr(e)

PAGE = """<!doctype html><meta charset="utf-8"><title>PoseCoach 자세 판정</title>
<style>body{font-family:sans-serif;background:#181622;color:#eee;text-align:center;margin:8px}
.c{display:inline-block;width:30%;margin:5px;padding:8px;border-radius:12px;background:#333}
.ok{background:#1d5c36}.warn{background:#7a6212}.bad{background:#9c3b12}.c b{display:block;font-size:26px}</style>
<h1 id="t" style="margin:6px"></h1><img src="/stream" style="max-width:95%;max-height:55vh"><div id="k"></div>
<button onclick="fetch('/start',{method:'POST'})" style="font-size:20px;padding:6px 26px">시작 / 다시 보정</button>
<script>setInterval(async()=>{const d=await(await fetch('/status')).json();t.textContent=d.top;
k.innerHTML=d.cards.map(c=>`<div class="c ${c[3]}">${c[0]}<b>${c[1]}</b>${c[2]}</div>`).join('')},250)</script>"""

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, ctype, body):
        self.send_response(200); self.send_header("Content-Type", ctype); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        if self.path == "/start": start_req.set()
        self.send("text/plain", b"ok")
    def do_GET(self):
        if self.path == "/status": return self.send("application/json", json.dumps(S).encode())
        if self.path != "/stream": return self.send("text/html; charset=utf-8", PAGE.encode())
        self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
        try:
            while True:
                if frame_jpg[0]: self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + frame_jpg[0] + b"\r\n")
                time.sleep(.1)
        except OSError: pass

threading.Thread(target=worker, daemon=True).start()
ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
