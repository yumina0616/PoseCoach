# PoseCoach - AI Pipeline (Part A)

## Environment

- Orange Pi 5 Plus
- DEEPX DX-M1
- DX-RT 3.3.0
- Python 3.10
- OpenCV 4.5.4
- YOLO26s-Pose DXNN v8
- Camera: MJPG 1280x720, requested 30 FPS

## Implementation

- Camera Capture
- Letterbox Preprocessing
- DX-M1 Inference
- Tensor Decoding and NMS
- Original Coordinate Restoration
- Presenter Selection
- Out-of-frame Keypoint Rejection
- Latest Frame Buffer
- Multi-thread Camera Capture

## Execution

Synchronous camera:

    POSE_ASYNC_CAPTURE=0 python3 tools/preview_pose.py

Asynchronous camera:

    POSE_ASYNC_CAPTURE=1 python3 tools/preview_pose.py

Benchmark:

    POSE_ASYNC_CAPTURE=1 python3 tools/verify_pipeline.py \
      --model "$HOME/Workspace/dx-all-suite/workspace/res/models/yolo26s-pose.dxnn"

Unit Tests:

    python3 -m unittest discover -s tests -v

## Benchmark Results

| Configuration | Pipeline FPS |
|---|---:|
| Initial Camera | 9.61 |
| MJPG + Sync | 14.99 |
| MJPG + Async | 22.69 |

Paired comparison:
- Sync: 14.43 FPS
- Async: 22.69 FPS
- Improvement: 57.2%

Other measurements:
- NPU benchmark: 131.82 FPS
- Async pipeline p95: 50.79 ms
- Async capture-to-done p95: 83.86 ms
- Official reference coordinate comparison: PASS
- Async measured frames: 100
- Intentionally skipped camera frames: 6

These results exclude final UI rendering.

## Interface

PoseResult:
- frame_id
- timestamp_sec
- frame
- bbox
- keypoints: float32 [17,3]
- detected
- person_count
- invalid_reason

Out-of-frame keypoints retain original coordinates
and receive zero evaluation confidence.

## Limitations

- Presenter tracking may switch targets during overlap.
- Tracking is not a validated identity recognition system.
- Viewpoint and occlusion affect pose estimation.
- Inference engine automatic recovery is not complete.
- Final integrated application performance requires testing.

## Validation Files

- results/benchmark/
- results/tensor_trace/
- results/final/

No original camera video is recorded by default.
