"""B: provisional decoder for documented outputs ONLY. Verify against kit's official runner."""
import numpy as np
from config import CFG
from contracts import PoseResult

def decode_candidates(result):
    if len(result.raw_outputs)!=1:
        raise ValueError("expected exactly one documented pose tensor; inspect actual output")
    a=np.asarray(result.raw_outputs[0])
    model=result.model_name.lower()
    if "yolo26" in model and a.shape==(1,300,57):
        rows=a[0]; boxes=rows[:,:4].copy(); scores=rows[:,4]
        keep=(scores>=CFG.person_confidence)&(np.rint(rows[:,5])==0)
        joints=rows[:,6:57].reshape(-1,17,3).copy()
    elif "yolov8" in model and a.shape==(1,56,8400):
        rows=a[0].T; b=rows[:,:4]
        boxes=np.column_stack((b[:,0]-b[:,2]/2,b[:,1]-b[:,3]/2,b[:,0]+b[:,2]/2,b[:,1]+b[:,3]/2))
        scores=rows[:,4]; keep=scores>=CFG.person_confidence
        joints=rows[:,5:56].reshape(-1,17,3).copy()
    else: raise ValueError(f"unverified tensor layout for {model}: {a.shape}")
    if not np.isfinite(scores).all() or np.any(scores<0) or np.any(scores>1.01):
        raise ValueError("unexpected score encoding; inspect official example")
    indices=np.flatnonzero(keep & np.isfinite(boxes).all(axis=1) & (boxes[:,2]>boxes[:,0]) & (boxes[:,3]>boxes[:,1]))
    # Provisional class-agnostic NMS; verify whether model already performs it.
    ids=nms(boxes,scores,indices,.45)
    candidates=[]
    h,w=result.original_shape
    sx,sy=result.scale_xy
    px,py=result.pad_xy

    for i in ids:
        b=boxes[i].copy()
        k=joints[i].copy()

        b[[0,2]]=(b[[0,2]]-px)/sx
        b[[1,3]]=(b[[1,3]]-py)/sy
        k[:,0]=(k[:,0]-px)/sx
        k[:,1]=(k[:,1]-py)/sy

        visible=(
            np.isfinite(k).all(axis=1)
            & (k[:,2]>=CFG.keypoint_confidence)
            & (k[:,0]>=0)
            & (k[:,0]<w)
            & (k[:,1]>=0)
            & (k[:,1]<h)
        )

        visible_count=int(visible.sum())
        visible_mean=float(k[visible,2].mean()) if visible_count else 0.0

        required=k[[0,5,6,11,12,13,14,15,16]]

        full_body=bool(
            np.isfinite(required).all()
            and np.all(required[:,2]>=CFG.keypoint_confidence)
            and np.all(required[:,0]>=0)
            and np.all(required[:,0]<w)
            and np.all(required[:,1]>=0)
            and np.all(required[:,1]<h)
        )

        b[[0,2]]=np.clip(b[[0,2]],0,w-1)
        b[[1,3]]=np.clip(b[[1,3]],0,h-1)
        # Preserve original coordinates for pose evaluation
        evaluation_k=k.copy()

        inside=(
            np.isfinite(evaluation_k).all(axis=1)
            & (evaluation_k[:,0]>=0)
            & (evaluation_k[:,0]<w)
            & (evaluation_k[:,1]>=0)
            & (evaluation_k[:,1]<h)
        )

        # Invalid joints must not participate in evaluation
        evaluation_k[~inside,2]=0.0

        # Clipped coordinates for official reference comparison
        k[:,0]=np.clip(k[:,0],0,w-1)
        k[:,1]=np.clip(k[:,1],0,h-1)

        candidates.append({
            "bbox":b.astype(np.float32),
            "keypoints":k.astype(np.float32),
            "evaluation_keypoints":evaluation_k.astype(np.float32),
            "confidence":float(scores[i]),
            "full_body":full_body,
            "visible_count":visible_count,
            "visible_mean":visible_mean
        })

    return candidates


def select_presenter(candidates,width):
    eligible=[
        i for i,c in enumerate(candidates)
        if c["visible_count"]>0
    ]

    if not eligible:
        return None

    return max(
        eligible,
        key=lambda i:(
            candidates[i]["visible_count"],
            candidates[i]["visible_mean"],
            -abs(
                candidates[i]["bbox"][[0,2]].mean()-width/2
            )
        )
    )


def decode(result,tracker=None):
    candidates=decode_candidates(result)
    if tracker is None:
        selected=select_presenter(
            candidates,result.original_shape[1]
        )
    else:
        selected=tracker.select(
            candidates,
            result.original_shape[1],
            result.timestamp_sec,
            result.frame
        )

    if selected is None:
        return PoseResult(
            result.frame_id,result.timestamp_sec,result.frame,
            sum(c["full_body"] for c in candidates),False,
            invalid_reason="no_visible_joints"
        )

    c=candidates[selected]

    return PoseResult(
        result.frame_id,result.timestamp_sec,result.frame,
        1,True,c["bbox"],c["evaluation_keypoints"]
    )


def nms(boxes,scores,ids,threshold):
    import cv2
    if len(ids)==0:
        return []
    b=boxes[ids].copy()
    b[:,2]-=b[:,0]
    b[:,3]-=b[:,1]

    selected=cv2.dnn.NMSBoxes(
        b.tolist(),
        scores[ids].tolist(),
        CFG.person_confidence,
        threshold
    )

    if len(selected)==0:
        return []

    return ids[np.asarray(selected).reshape(-1)].tolist()
