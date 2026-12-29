import sys
import json
import numpy as np
from pathlib import Path

sys.path.insert(
    0,str(Path(__file__).resolve().parents[1])
)

from inference import DXSource
from postprocess import decode_candidates, select_presenter

source=DXSource(camera=0)

try:
    for _ in range(30):
        result=source.read()
        candidates=decode_candidates(result)

        selected=select_presenter(
            candidates,result.original_shape[1]
        )

        if selected is not None:
            break
    else:
        raise RuntimeError("No presenter detected")

    candidate=candidates[selected]

    raw=result.raw_outputs[0]
    rows=raw[0]

    sx,sy=result.scale_xy
    px,py=result.pad_xy
    h,w=result.original_shape

    # Restore all boxes to match the selected candidate
    boxes=rows[:,:4].copy()

    boxes[:,[0,2]]=(boxes[:,[0,2]]-px)/sx
    boxes[:,[1,3]]=(boxes[:,[1,3]]-py)/sy

    boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,w-1)
    boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,h-1)

    valid=np.flatnonzero(
        np.isclose(rows[:,4],candidate["confidence"])
    )

    if len(valid)==0:
        raise RuntimeError("Raw candidate not found")

    idx=int(valid[np.argmin(np.linalg.norm(
        boxes[valid]-candidate["bbox"],axis=1
    ))])

    raw_joints=rows[idx,6:].reshape(17,3)
    final_joints=candidate["evaluation_keypoints"]

    names={
        0:"nose",
        5:"left_shoulder",
        6:"right_shoulder",
        11:"left_hip",
        12:"right_hip"
    }

    report={
        "model":result.model_name,
        "output_shape":list(raw.shape),
        "dtype":str(raw.dtype),
        "original_shape":list(result.original_shape),
        "scale_xy":list(result.scale_xy),
        "padding_xy":list(result.pad_xy),
        "candidate_index":idx,
        "raw_57_values":rows[idx].tolist(),
        "final_bbox":candidate["bbox"].tolist(),
        "keypoint_trace":[
            {
                "index":i,
                "name":name,
                "raw":raw_joints[i].tolist(),
                "final":final_joints[i].tolist()
            }
            for i,name in names.items()
        ]
    }

    out=Path("results/tensor_trace/raw_trace.json")
    out.write_text(json.dumps(report,indent=2))

    print(json.dumps(report,indent=2))
    print("SAVED:",out)

finally:
    source.close()
