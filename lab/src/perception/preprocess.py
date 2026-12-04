"""Glare-aware ROI masks and manual camera controls."""
import cv2
import numpy as np

def glare_mask(rgb: np.ndarray, value: int=245,saturation: int=35) -> np.ndarray:
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV); return (hsv[...,2]>=value)&(hsv[...,1]<=saturation)

def lock_realsense(sensor, exposure: float, white_balance: float) -> dict:
    import pyrealsense2 as rs
    settings={rs.option.enable_auto_exposure:0,rs.option.enable_auto_white_balance:0,rs.option.exposure:exposure,rs.option.white_balance:white_balance}
    for k,v in settings.items():
        if not sensor.supports(k):raise ValueError(f'camera does not support {k}')
        bounds=sensor.get_option_range(k)
        if not bounds.min<=v<=bounds.max:raise ValueError(f'{k} outside device range')
    for k,v in settings.items():sensor.set_option(k,v)
    return {str(k):sensor.get_option(k) for k in settings}

def frame_quality(rgb: np.ndarray,mask: np.ndarray|None=None,clip_limit: float=.35,blur_limit: float=15.) -> dict:
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); valid=np.asarray(mask,dtype=bool) if mask is not None else np.any(rgb,axis=-1)
    if valid.shape!=gray.shape or valid.sum()<100:return {'accepted':False,'reason':'insufficient foreground'}
    # Erode foreground so the silhouette does not masquerade as texture sharpness.
    inner=cv2.erode(valid.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    if inner.sum()<100:inner=valid
    clip=float(np.mean((gray[inner]<=5)|(gray[inner]>=250)));blur=float(cv2.Laplacian(gray,cv2.CV_32F)[inner].var());reason='exposure' if clip>clip_limit else 'blur' if blur<blur_limit else None
    return {'accepted':reason is None,'clipping':clip,'laplacian_variance':blur,'reason':reason}
