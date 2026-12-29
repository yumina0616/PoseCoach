"""B: guided live check of Analyzer with real camera + NPU. Stores no images."""
import pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from analyzer import Analyzer
from inference import DXSource
from postprocess import decode

STEPS = [("똑바로 서 있기", 10), ("한쪽 어깨를 크게 내리고 유지", 6), ("똑바로 서기", 6),
         ("상체를 옆으로 기울이고 유지", 6), ("똑바로 서기", 6), ("화면 밖으로 나가기", 6)]

def fmt(x): return "  --" if x is None else "%+5.1f" % x

def main():
    cal_timeout = float(sys.argv[1]) if len(sys.argv) > 1 else 40
    src, a = DXSource(), Analyzer()
    try:
        print("카메라 1.5~2m 앞에 어깨와 골반이 보이게 똑바로 서세요 (3초 보정)", flush=True)
        t0 = last = time.monotonic()
        while not a.calibrate(decode(src.read())):
            now = time.monotonic()
            if now - t0 > cal_timeout:
                print("보정 실패: 어깨와 골반이 3초 연속 보이지 않았습니다."); return
            if now - last >= 2:
                print("  보정 중... 어깨·골반이 보이는지 확인", flush=True); last = now
        print("보정 완료", flush=True)
        start = time.monotonic(); summary = []; frames = 0
        for name, sec in STEPS:
            print("\n>>> %s (%d초)" % (name, sec), flush=True)
            end = time.monotonic() + sec; shown = 0; n = valid = 0; got = []
            while time.monotonic() < end:
                pose = decode(src.read()); now = time.monotonic()
                r = a.update(pose, now - start); n += 1; frames += 1; valid += r.valid_observation
                for label, evs in (("시작", r.events_started), ("종료", r.events_ended), ("교정성공", r.events_recovered)):
                    for e in evs:
                        got.append(label + ":" + e.type); print("    ** %s %s" % (label, e.type), flush=True)
                if now - shown >= 1:
                    print("    %-16s 어깨 %s  몸통 %s" % (r.state, fmt(r.shoulder_delta_deg), fmt(r.torso_delta_deg)), flush=True); shown = now
            summary.append((name, 100 * valid // max(n, 1), got))
        print("\n===== 요약 =====")
        for name, ratio, got in summary:
            print("%s | 관찰 %d%% | %s" % (name, ratio, ", ".join(got) or "이벤트 없음"))
        print("평균 %.1f FPS" % (frames / (time.monotonic() - start)))
    finally:
        src.close()

main()
