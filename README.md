# PoseCoach Starter — 공통 개발 기초 틀

기준: PoseCoach 요구사항 v3.2 FINAL. Orange Pi 5 Plus + DEEPX DX-M1 / DX-RT 3.3.0. 이 ZIP은 팀 역할 분담 전에 사용할 독립 실행 가능한 새 시작점이다. 기존 팀 저장소나 SDK를 수정하지 않는다.

## 무엇이 구현되어 있나

- 공통 설정 / A→B→C 데이터 계약 / 세션 상태 및 목표 시간 / Space 시작·종료
- P0 어깨·몸통 중립 보정, 각도, 지속 이벤트, 회복의 기초 구현
- 가상 관중 6명, 미소·하품·박수 상태의 기초 규칙 및 OpenCV 도형 UI
- JSON 리포트, 5초 중간 저장 및 시간 초과 안내
- 합성 관절(Mock)로 실제 시간 대기 없이 headless 전체 흐름 테스트
- 실제 키트 환경 확인, 카메라 확인, Raw DXNN 추론 점검, SDK 명령 벤치마크
- 문서에 명시된 두 가지 Pose Tensor 레이아웃의 **검증 전** 디코더 및 실험 카메라 연결부

**미완료·검증 전 사항:** 실제 DX-M1 추론/카메라/GUI는 이 파일을 만든 환경에서 실행하지 못했다. 로컬에서는 NumPy 합성 데이터 기반 테스트만 검증했다. 실제 모델 디코더와 NMS/score encoding은 공식 예제와 비교하기 전까지 정확성을 보증하지 않는다. 실제 추론 재시작(엔진 재생성), 장치 장애의 완전한 처리, 자세 이벤트 타임라인 UI, 정확한 FPS/p95 실측, 머리 숙임/제스처 반복/SCRFD/정식 그래픽 자산 등은 담당자 구현 항목이다. 합성 테스트 결과는 NPU 성능이나 자세 정확도를 증명하지 않는다.

## 1. Orange Pi로 복사 (Windows PowerShell, SSH 밖)

다운로드한 PoseCoach_Starter.zip의 실제 위치에서 실행한다. IP는 지금 SSH에 성공한 Orange Pi 주소를 사용한다.

```powershell
scp "$HOME\Downloads\PoseCoach_Starter.zip" orangepi@<ORANGE_PI_IP>:~/Workspace/
```

IP를 모르면 이미 연결된 Orange Pi 터미널에서 `hostname -I` 또는 `echo $SSH_CONNECTION`을 확인한다. 이미 같은 이름 폴더가 있다면 덮어쓰지 않고 다른 새 폴더에서 압축을 풀어 비교한다.

## 2. SSH에서 압축 해제 및 첫 테스트

```bash
cd ~/Workspace
python3 -m zipfile -e PoseCoach_Starter.zip .
cd PoseCoach_Starter
python3 -m unittest discover -s tests -v
python3 main.py --smoke --output results/mock_session.json
cat results/mock_session.json
```

필수는 Python 3.10 이상과 NumPy뿐. 실제 교육키트에 NumPy 1.21.5가 이미 설치되어 확인된 이력이 있으므로 패키지를 업데이트하지 말고 먼저 테스트한다. 스모크는 카메라, GUI, NPU 없이 실행되며 짧은 모의 세션에서 미소 → 하품 → 박수, 시간 초과 및 리포트 저장이 나타난다. 결과는 **MOCK ONLY** 로 표시한다. 실제 발표 시간은 모의 시간이며 실행 소요시간과 다르다.

기대 출력:

```text
[MOCK] ... reaction=smile
[MOCK] ... reaction=yawn
[MOCK] ... reaction=clap
SMOKE PASS | events=2 recovered=2 ...
MOCK ONLY / target=8s elapsed=... report=results/mock_session.json
```

## 3. 실제 교육키트 점검 (SSH에서 실행)

SDK 업그레이드나 설치 없이 아래를 하나씩 실행. 모델 파일은 설치 확인된 교육키트 경로를 기본 사용한다.

```bash
python3 tools/probe.py
bash tools/kit_check.sh
python3 tools/probe.py --camera 0
python3 tools/probe.py --npu
```

- kit_check.sh는 parse_model -v와 run_model -l 100 결과를 results/에 저장한다.
- NPU probe는 문서의 640×640 RGB uint8 단일 입력 전제의 zero-buffer 1회 실행이다. 먼저 parse_model 결과로 이 입력 규격을 확인할 것. 출력 shape/dtype/min/max을 기록하고 정확도 또는 지속 FPS를 주장하지 않는다.
- 실제 카메라 프레임으로 NPU Raw Tensor까지 점검:

```bash
python3 tools/probe.py --camera 0 --npu
```

- A/B 담당자가 모델 계약 및 공식 예제와 비교한 후에만 임시 디코더 테스트:

```bash
python3 tools/probe.py --camera 0 --npu --decode
```

decode는 화면에 정면 발표자 한 명이 있어야 결과를 확인할 수 있다. 예상과 다른 출력 shape, score range 등은 추측으로 변환하지 말고 실제 예제를 확인한다. `--camera 1`은 0번이 실제 영상 캡처 장치가 아닐 때 시도한다. 장치가 바쁘면 기존 카메라 앱을 먼저 종료한다. 이미지/영상 파일은 저장하지 않는다.

## 4. 무대 UI 확인 (Orange Pi 모니터에서)

OpenCV가 설치된 Python 및 실제 그래픽 세션에서 실행한다. SSH 일반 터미널은 GUI가 없을 수 있으므로 첫 테스트는 --smoke 사용. 화면이 없거나 OpenCV가 import되지 않으면 현재 교육용 venv를 확인하고 담당자와 합의 없이 SDK를 변경하지 않는다.

```bash
cd ~/Workspace/PoseCoach_Starter
python3 -c "import cv2; print(cv2.__version__)"
python3 main.py --source mock
```

READY에서 숫자 4자리 MMSS를 입력하고 Space: 3초 보정→자동 발표 시작. 다시 Space: 결과. R: 다시 연습, Esc: 종료.
Mock GUI는 화면의 SYNTHETIC POSE - NOT NPU 경고가 표시된다.

실제 카메라 GUI는 **검증 전 기능**으로 A/B가 실제 Tensor 및 디코더를 비교한 후 명시적으로 실행한다.

```bash
python3 main.py --source camera --experimental-camera --camera 0
```

## 5. 역할 분담 기준 및 다음 작업

| 담당 | 파일 | 우선 작업 및 완료 조건 |
|---|---|---|
| A 입력·추론 | inference.py, tools/probe.py, tools/kit_check.sh | 실제 raw 결과, 정확한 Letterbox, 오류 처리/엔진 재시작, FPS 및 latency 기록 |
| B 후처리·검증 | postprocess.py, contracts.py | 실제 parse_model, 공식 예제와 비교한 Decode/NMS/좌표 복원, Raw→관절 추적 |
| C 평가·출력 | analyzer.py, feedback.py, audience.py, visualizer.py, report.py | 초기 휴리스틱 검증 및 보강, 관중 그래픽, 결과 타임라인, 필요 시 P1 고개/제스처 |
| 공통 | config.py, session.py, main.py, tests/ | 인터페이스 동결, Space/타이머 상태, 시연 통합, README/평가 증거 |

A→B→C는 contracts.py의 dataclass를 사용한다. 기존 명세와 각 필드 의미를 유지하고 변경 시 세 명 모두에게 공유한다. 모의 관절 생성은 inference.mock_pose, 실제 카메라 경로는 DXSource. P1은 config에서 기본 OFF이며 미구현 상태.

## 6. 참고

- 명세: PoseCoach_Requirements_v3.2_FINAL.md (본 ZIP에는 스냅샷 포함)
- DX-RT 공식 Python 예시: https://github.com/DEEPX-AI/dx_rt
- 기존 교육판 모델 예제: https://dxs-edu.github.io/edu_dx-app-examples/dxs_2.0/14_Human_Pose_yolov8s_pose.html
- 실제 키트 설치본의 DX-RT 3.3.0 및 DX-APP 코드가 우선이며 최신 upstream API/모델을 무작정 섞지 않는다.

## Contributors
- @justpastmarch
- gpdls0411
