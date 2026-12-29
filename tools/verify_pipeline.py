import sys
import time
import json
import numpy as np
from pathlib import Path

sys.path.insert(
    0,str(Path(__file__).resolve().parents[1])
)

sys.path.append(str(Path.home() /
    "Workspace/dx-all-suite/dx-runtime/dx_app/src/python_example"
))

from inference import DXSource, letterbox
from postprocess import decode_candidates, select_presenter
from common.processors import (
    LetterboxPreprocessor,
    YOLOv8PosePostprocessor
)

import argparse

parser=argparse.ArgumentParser()
parser.add_argument("--model",type=Path,required=True)
args=parser.parse_args()

source=DXSource(model_path=args.model,camera=0)

try:
    # 공식 예제와 동일 프레임 비교
    raw=source.read()

    pre=LetterboxPreprocessor(640,640)
    post=YOLOv8PosePostprocessor(640,640)

    official_input,ctx=pre.process(raw.frame)
    our_input,_,_=letterbox(raw.frame)

    same_input=bool(np.array_equal(
        official_input,our_input[0]
    ))

    official=post.process(raw.raw_outputs,ctx)
    ours=decode_candidates(raw)

    comparison=[]

    if len(official)==len(ours):
        remaining=list(official)

        for candidate in ours:
            idx=min(
                range(len(remaining)),
                key=lambda i:np.linalg.norm(
                    np.array(remaining[i].box)-candidate["bbox"]
                )
            )

            ref=remaining.pop(idx)

            ref_k=np.array([
                [p.x,p.y,p.confidence]
                for p in ref.keypoints
            ])

            comparison.append({
                "bbox_error_px":float(np.max(np.abs(
                    np.array(ref.box)-candidate["bbox"]
                ))),
                "keypoint_error_px":float(np.max(
                    np.linalg.norm(
                        ref_k[:,:2]-candidate["keypoints"][:,:2],
                        axis=1
                    )
                )),
                "confidence_error":float(np.max(np.abs(
                    ref_k[:,2]-candidate["keypoints"][:,2]
                )))
            })

    passed=(
        same_input
        and len(official)==len(ours)
        and len(ours)>0
        and all(
            c["bbox_error_px"]<=2
            and c["keypoint_error_px"]<=2
            and c["confidence_error"]<=1e-6
            for c in comparison
        )
    )

    validation={
        "preprocess_identical":same_input,
        "official_count":len(official),
        "our_count":len(ours),
        "output_shape":list(raw.raw_outputs[0].shape),
        "comparison":comparison,
        "pass":passed
    }

    print("VALIDATION")
    print(json.dumps(validation,indent=2))

    # 워밍업
    for _ in range(5):
        decode_candidates(source.read())

    stages={
        "capture_ms":[],
        "preprocess_ms":[],
        "inference_ms":[],
        "postprocess_ms":[],
        "pipeline_ms":[],
        "capture_to_done_ms":[]
    }

    selected_count=0
    n=100

    capture_before=source.capture_stats()
    start=time.monotonic()

    for _ in range(n):
        t0=time.monotonic()

        raw=source.read()
        t1=time.monotonic()

        candidates=decode_candidates(raw)
        selected=select_presenter(
            candidates,raw.original_shape[1]
        )

        t2=time.monotonic()

        for key,value in source.last_timing.items():
            stages[key].append(value)

        stages["postprocess_ms"].append((t2-t1)*1000)
        stages["pipeline_ms"].append((t2-t0)*1000)
        stages["capture_to_done_ms"].append(
            (t2-raw.timestamp_sec)*1000
        )

        if selected is not None:
            selected_count+=1

    elapsed=time.monotonic()-start

    capture_after=source.capture_stats()

    capture_stats={
        key:capture_after[key]-capture_before[key]
        for key in capture_after
    }


    performance={
        "frames":n,
    "async_capture":source.async_capture,
    "capture_stats":capture_stats,
        "camera_shape":list(raw.original_shape),
        "pipeline_fps":n/elapsed,
        "presenter_selected_ratio":selected_count/n,
        "stages":{
            key:{
                "mean":float(np.mean(values)),
                "p50":float(np.percentile(values,50)),
                "p95":float(np.percentile(values,95))
            }
            for key,values in stages.items()
        }
    }

    report={
        "validation":validation,
        "performance":performance
    }

    out=Path("results/benchmark") / (args.model.stem+"_pipeline.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2))

    print("PERFORMANCE")
    print(json.dumps(performance,indent=2))
    print("SAVED:",out)

finally:
    source.close()
