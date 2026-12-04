"""Calibrate optical->robot-base transform with a measured ChArUco board pose."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import yaml


def board_model(squares=(7,5),square_m=.025,marker_m=.018):
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.CharucoBoard(tuple(squares),square_m,marker_m,dictionary)


def estimate(object_points,image_points,K,distortion,base_from_board,max_rms=1.5):
    obj=np.asarray(object_points,np.float64).reshape(-1,3); img=np.asarray(image_points,np.float64).reshape(-1,2)
    K=np.asarray(K,np.float64); distortion=np.asarray(distortion,np.float64); B=np.asarray(base_from_board,np.float64)
    if len(obj)<6 or len(obj)!=len(img): raise ValueError('at least six matched ChArUco corners required')
    if B.shape!=(4,4) or not np.allclose(B[3],[0,0,0,1]) or not np.allclose(B[:3,:3].T@B[:3,:3],np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(B[:3,:3]),1): raise ValueError('base_from_board must be a rigid 4x4 transform')
    ok,rvec,tvec=cv2.solvePnP(obj,img,K,distortion,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: raise RuntimeError('solvePnP failed')
    rotation=cv2.Rodrigues(rvec)[0]; optical_from_board=np.eye(4); optical_from_board[:3,:3]=rotation; optical_from_board[:3,3]=tvec.ravel()
    if np.any((obj@rotation.T+tvec.ravel())[:,2]<=0): raise ValueError('board behind camera')
    predicted=cv2.projectPoints(obj,rvec,tvec,K,distortion)[0].reshape(-1,2); rms=float(np.sqrt(np.mean(np.sum((predicted-img)**2,axis=1))))
    if rms>max_rms: raise ValueError(f'reprojection RMS {rms:.2f} px exceeds {max_rms} px')
    return B@np.linalg.inv(optical_from_board),rms


def calibrate(image,K,distortion,base_from_board,board,max_rms=1.5):
    detector=cv2.aruco.CharucoDetector(board); corners,ids,_,_=detector.detectBoard(image)
    if ids is None or len(ids)<6: raise ValueError('not enough ChArUco corners; improve lighting/framing')
    obj=board.getChessboardCorners()[ids.ravel()]; return estimate(obj,corners,K,distortion,base_from_board,max_rms)


def rectify_aligned(rgb,depth,K,distortion):
    """Use same pixel map for aligned RGB/depth; preserve invalid depth and discontinuities."""
    h,w=depth.shape; K=np.asarray(K,float); dist=np.asarray(distortion,float)
    if not dist.size or np.allclose(dist,0): return rgb,depth
    x,y=cv2.initUndistortRectifyMap(K,dist,None,K,(w,h),cv2.CV_32FC1)
    return cv2.remap(rgb,x,y,cv2.INTER_LINEAR),cv2.remap(depth,x,y,cv2.INTER_NEAREST)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--image'); p.add_argument('--intrinsics',help='YAML with K, distortion, optional width/height'); p.add_argument('--board-pose',help='YAML with base_from_board 4x4 matrix, metres'); p.add_argument('--squares',type=int,nargs=2,default=(7,5)); p.add_argument('--square-m',type=float,default=.025); p.add_argument('--marker-m',type=float,default=.018); p.add_argument('--print-board',help='write board PNG instead of calibrating'); p.add_argument('--output',default='camera_extrinsics.yaml'); p.add_argument('--max-rms',type=float,default=1.5); a=p.parse_args()
    board=board_model(a.squares,a.square_m,a.marker_m)
    if a.print_board:
        if not cv2.imwrite(a.print_board,board.generateImage((a.squares[0]*240,a.squares[1]*240))): raise OSError('could not write board')
        print('Print at actual measured square size; disable fit-to-page.'); return
    if not all((a.image,a.intrinsics,a.board_pose)): p.error('--image, --intrinsics and --board-pose are required')
    image=cv2.imread(a.image,cv2.IMREAD_GRAYSCALE)
    if image is None: raise FileNotFoundError(a.image)
    intr=yaml.safe_load(Path(a.intrinsics).read_text()); pose=yaml.safe_load(Path(a.board_pose).read_text()); K=np.asarray(intr['K']); dist=np.asarray(intr.get('distortion',[0]*5)); h,w=image.shape
    if (intr.get('width',w),intr.get('height',h))!=(w,h): raise ValueError('intrinsics resolution does not match image')
    T,rms=calibrate(image,K,dist,pose['base_from_board'],board,a.max_rms)
    result={'K':K.tolist(),'distortion':dist.tolist(),'width':w,'height':h,'base_from_optical':T.tolist(),'reprojection_rms_px':rms,'board_pose':pose['base_from_board'],'units':'metres'}
    Path(a.output).write_text(yaml.safe_dump(result,sort_keys=False)); print(f'{a.output}: reprojection RMS {rms:.3f} px')
if __name__=='__main__': main()
