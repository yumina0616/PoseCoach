"""B: provisional decoder for documented outputs ONLY. Verify against kit's official runner."""
import numpy as np
from config import CFG
from contracts import PoseResult

def decode(result):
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
    if len(ids)!=1:
        return PoseResult(result.frame_id,result.timestamp_sec,result.frame,len(ids),False,invalid_reason="no_or_multiple_people")
    i=ids[0]; b=boxes[i]; k=joints[i]
    sx,sy=result.scale_xy; px,py=result.pad_xy
    b[[0,2]]=(b[[0,2]]-px)/sx; b[[1,3]]=(b[[1,3]]-py)/sy
    k[:,0]=(k[:,0]-px)/sx; k[:,1]=(k[:,1]-py)/sy
    h,w=result.original_shape
    b[[0,2]]=np.clip(b[[0,2]],0,w-1); b[[1,3]]=np.clip(b[[1,3]],0,h-1)
    return PoseResult(result.frame_id,result.timestamp_sec,result.frame,1,True,b.astype(np.float32),k.astype(np.float32))

def nms(boxes,scores,ids,threshold):
    ids=ids[np.argsort(scores[ids])[::-1]]
    kept=[]
    while len(ids):
        i=int(ids[0]); kept.append(i); ids=ids[1:]
        if not len(ids): break
        b=boxes[ids]; a=boxes[i]
        inter=np.maximum(0,np.minimum(b[:,2],a[2])-np.maximum(b[:,0],a[0]))*np.maximum(0,np.minimum(b[:,3],a[3])-np.maximum(b[:,1],a[1]))
        area=(a[2]-a[0])*(a[3]-a[1]); union=area+(b[:,2]-b[:,0])*(b[:,3]-b[:,1])-inter
        ids=ids[inter/np.maximum(union,1e-9)<=threshold]
    return kept
