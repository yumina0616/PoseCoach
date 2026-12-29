"""C: original 2D audience fallback; no emoji font or external assets required."""
import numpy as np

ANCHORS=[(170,475),(365,475),(560,475),(270,565),(465,565),(660,565)]
def base_scene(width=960,height=640):
    import cv2
    img=np.full((height,width,3),(36,23,36),np.uint8)
    cv2.rectangle(img,(38,53),(width-38,420),(65,39,78),-1)
    cv2.rectangle(img,(60,74),(width-60,92),(177,100,143),-1)
    cv2.fillPoly(img,[np.array([[110,385],[850,385],[920,443],[40,443]],np.int32)],(128,69,131))
    for i,(x,y) in enumerate(ANCHORS):
        cv2.ellipse(img,(x,y+48),(60,36),0,0,360,[(95,104,181),(115,150,88),(145,95,68)][i%3],-1)
        cv2.circle(img,(x,y+12),32,[(65,49,42),(55,43,74),(38,51,76)][i%3],-1,cv2.LINE_AA)
    return img

def overlay_reaction(img,event):
    import cv2
    if event is None:return
    for i in event.audience_ids:
        x,y=ANCHORS[i]; y-=45
        cv2.rectangle(img,(x-24,y-20),(x+24,y+20),(238,234,211),-1)
        cv2.circle(img,(x-7,y-4),2,(50,42,45),-1); cv2.circle(img,(x+7,y-4),2,(50,42,45),-1)
        if event.type=="smile":
            cv2.ellipse(img,(x,y+1),(10,7),0,0,180,(47,111,40),2)
        elif event.type=="yawn": cv2.ellipse(img,(x,y+8),(6,8),0,0,360,(48,43,91),-1)
        else: cv2.putText(img,"CLAP",(x-20,y+11),cv2.FONT_HERSHEY_SIMPLEX,.37,(55,70,35),1,cv2.LINE_AA)
