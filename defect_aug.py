import cv2, numpy as np

def _poly(im,r):
    """Add a polygonal defect to the image."""
    h,w=im.shape[:2]; k=r.randint(5,10); pts=np.stack([r.uniform(0,w,k),r.uniform(0,h,k)],1).astype(np.int32)
    v=int(r.randint(0,35)); col=(v,v,v); cv2.fillPoly(im,[pts],col); return im

def _streaks(im,r):
    """Add streaks to the image."""
    h,w=im.shape[:2]; o=im.copy()
    for _ in range(r.randint(4,13)):
        x,y=r.uniform(0,w),r.uniform(0,h); a=r.uniform(0,np.pi); L=r.uniform(.1,.3)*max(h,w)
        cv2.line(o,(int(x),int(y)),(int(x+L*np.cos(a)),int(y+L*np.sin(a))),(255,255,255),r.randint(1,3))
    return cv2.addWeighted(o,.85,im,.15,0)

def _glare(im,r):
    """Add a glare to the image."""
    h,w=im.shape[:2]; ov=im.copy(); cx,cy=r.uniform(.2,.8)*w,r.uniform(.2,.8)*h
    for _ in range(r.randint(2,4)):
        cv2.circle(ov,(int(cx+r.uniform(-.1,.1)*w),int(cy+r.uniform(-.1,.1)*h)),int(r.uniform(.2,.7)*min(h,w)),(255,255,255),-1)
        im=cv2.addWeighted(ov,.2,im,.8,0); ov=im.copy()
    return im

def _dark(im,r): 
    """Add a dark effect to the image."""
    g=r.uniform(1.8,3.5); return np.clip(255*(im/255.0)**g*r.uniform(.5,1.0),0,255).astype(np.uint8)

def _bright(im,r): 
    """Add a bright effect to the image."""
    return np.clip(im.astype(np.float32)*r.uniform(1.2,1.7)+r.uniform(20,60),0,255).astype(np.uint8)

def _blur(im,r): 
    """Add a blur effect to the image."""
    return cv2.GaussianBlur(im,(0,0),r.uniform(.8,2.2))

def _pix(im,r):
    """Add a pixelation effect to the image."""
    h,w=im.shape[:2]; f=r.uniform(.35,.6); s=cv2.resize(im,(max(4,int(w*f)),max(4,int(h*f))),interpolation=cv2.INTER_AREA); return cv2.resize(s,(w,h),interpolation=cv2.INTER_NEAREST)

DEFECTS=[_poly,_streaks,_glare,_dark,_bright,_blur,_pix]

def geom(im,r):
    """Apply a geometric transformation to the image."""
    h,w=im.shape[:2]; M=cv2.getRotationMatrix2D((w/2,h/2),r.uniform(-8,8),r.uniform(.92,1.08)); M[:,2]+=r.uniform(-.05,.05,2)*[w,h]
    return cv2.warpAffine(im,M,(w,h),borderMode=cv2.BORDER_REPLICATE)

def augment(im,seed,defects=True,geometry=True,n_defects=None):
    r=np.random.RandomState(seed); o=im.copy()
    if geometry: o=geom(o,r)
    if defects:
        k=r.randint(1,3) if n_defects is None else n_defects
        for i in r.choice(len(DEFECTS),k,replace=False): o=DEFECTS[i](o,r)
    return o
