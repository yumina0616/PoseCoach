import cv2
import numpy as np


def bbox_iou(a,b):
    x1=max(a[0],b[0])
    y1=max(a[1],b[1])
    x2=min(a[2],b[2])
    y2=min(a[3],b[3])

    inter=max(0,x2-x1)*max(0,y2-y1)
    area_a=max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])

    return inter/max(area_a+area_b-inter,1e-6)


def appearance(frame,candidate):
    if frame is None:
        return None

    x1,y1,x2,y2=candidate["bbox"]
    w=x2-x1
    h=y2-y1

    # Central torso crop
    xa=int(x1+w*.30)
    xb=int(x1+w*.70)
    ya=int(y1+h*.25)
    yb=int(y1+h*.55)

    fh,fw=frame.shape[:2]

    crop=frame[
        max(0,ya):min(fh,yb),
        max(0,xa):min(fw,xb)
    ]

    if crop.size==0 or min(crop.shape[:2])<12:
        return None

    crop=cv2.resize(crop,(48,48))
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)

    hs=cv2.calcHist(
        [hsv],[0,1],None,[18,8],[0,180,0,256]
    )

    v=cv2.calcHist(
        [hsv],[2],None,[16],[0,256]
    )

    hs=cv2.normalize(hs,None,alpha=1,norm_type=cv2.NORM_L1)
    v=cv2.normalize(v,None,alpha=1,norm_type=cv2.NORM_L1)

    return hs,v


def appearance_distance(a,b):
    hs=cv2.compareHist(
        a[0],b[0],cv2.HISTCMP_BHATTACHARYYA
    )

    v=cv2.compareHist(
        a[1],b[1],cv2.HISTCMP_BHATTACHARYYA
    )

    return .65*hs+.35*v


class PresenterTracker:

    def __init__(self,max_lost_sec=1.0):
        self.max_lost_sec=max_lost_sec
        self.reset()

    def reset(self):
        self.last_bbox=None
        self.last_seen=None
        self.reference=None
        self.state="SEARCHING"

    def select(self,candidates,width,timestamp,frame=None):
        from postprocess import select_presenter

        if self.state=="LOST":
            return None

        # Initial presenter enrollment
        if self.last_bbox is None:
            selected=select_presenter(candidates,width)

            if selected is None:
                return None

            feature=appearance(frame,candidates[selected])

            if frame is not None and feature is None:
                return None

            # Fixed reference, never updated by another person
            self.reference=feature

        elif timestamp-self.last_seen>self.max_lost_sec:
            self.state="LOST"
            return None

        else:
            old=self.last_bbox
            center_old=(old[:2]+old[2:])/2
            diagonal=max(
                np.linalg.norm(old[2:]-old[:2]),1.0
            )

            matches=[]

            for i,c in enumerate(candidates):
                if c["visible_count"]==0:
                    continue

                box=c["bbox"]
                center=(box[:2]+box[2:])/2

                iou=bbox_iou(old,box)

                distance=np.linalg.norm(
                    center-center_old
                )/diagonal

                if iou<.20 or distance>.40:
                    continue

                diff=0.0

                if self.reference is not None:
                    feature=appearance(frame,c)

                    if feature is None:
                        continue

                    diff=appearance_distance(
                        self.reference,feature
                    )

                    # Reject different appearance
                    if diff>.40:
                        continue

                score=(
                    .45*iou
                    +.45*(1-diff)
                    -.10*distance
                )

                matches.append((score,i))

            if not matches:
                self.state="OCCLUDED"
                return None

            matches.sort(reverse=True)

            if (
                len(matches)>1
                and matches[0][0]-matches[1][0]<.10
            ):
                self.state="OCCLUDED"
                return None

            selected=matches[0][1]

            # Reject ambiguous overlapping people
            target=candidates[selected]["bbox"]

            for i,c in enumerate(candidates):
                if i==selected:
                    continue

                if bbox_iou(target,c["bbox"])>.25:
                    self.state="OCCLUDED"
                    return None

        self.last_bbox=candidates[selected]["bbox"].copy()
        self.last_seen=timestamp
        self.state="TRACKING"

        return selected
