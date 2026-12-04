"""Teacher-only augmentation preserving unknown destination semantics."""
import numpy as np
import cv2

def wrist_augment(image: np.ndarray,rng: np.random.Generator,gray_probability: float=.3) -> np.ndarray:
    x=image.astype(np.float32);gain=rng.uniform(.85,1.15,3);x=np.clip(x*gain+rng.uniform(-12,12),0,255).astype(np.uint8)
    if rng.random()<gray_probability:x=np.repeat(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)[...,None],3,axis=-1)
    return x

def jitter_coordinates(target: np.ndarray,rng: np.random.Generator,p: float=.15) -> np.ndarray:
    v=np.asarray(target,dtype=np.float32).copy()
    if v.shape!=(7,):raise ValueError('expected goal vector')
    if rng.random()<p:
        if np.any(v[:3]):v[:3]+=rng.uniform(-.005,.005,3);v[3]+=rng.uniform(-.04,.04)
        if np.any(v[4:]):v[4:]+=rng.uniform(-.005,.005,3)
    return v
