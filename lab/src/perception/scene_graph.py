"""Depth geometry with explicit visibility limitations and persistent association."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from src.perception.detector import Detection
from src.common import BIN_IDS

DEFAULT_BRICK_SIZES=((0.0318,0.0318),(0.0477,0.0318),(0.0636,0.0318))

def unproject(mask,depth,K,T):
    v,u=np.nonzero(mask&np.isfinite(depth)&(depth>0)); z=depth[v,u]; rays=np.c_[u,v,np.ones(len(u))]@np.linalg.inv(K).T; return (rays*z[:,None])@T[:3,:3].T+T[:3,3]

def filter_mask(mask,min_area=12,max_gap_px=20,min_secondary_ratio=0.15):
    """Keep the dominant connected component and nearby substantial fragments; drop stray islands."""
    m=np.asarray(mask,dtype=bool)
    total=int(m.sum())
    if total<min_area:
        return m,{'components':0,'kept_pixels':total,'dropped_pixels':0}
    n_labels,labels,stats,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)
    if n_labels<=2:
        return m,{'components':max(0,n_labels-1),'kept_pixels':total,'dropped_pixels':0}
    areas=stats[1:,cv2.CC_STAT_AREA]
    main_idx=int(np.argmax(areas))+1
    main_area=int(areas[main_idx-1])
    x0,y0,w0,h0=stats[main_idx,cv2.CC_STAT_LEFT],stats[main_idx,cv2.CC_STAT_TOP],stats[main_idx,cv2.CC_STAT_WIDTH],stats[main_idx,cv2.CC_STAT_HEIGHT]
    keep=(labels==main_idx)
    for idx in range(1,n_labels):
        if idx==main_idx: continue
        area=int(stats[idx,cv2.CC_STAT_AREA])
        if area<max(min_area,int(main_area*min_secondary_ratio)): continue
        x1,y1,w1,h1=stats[idx,cv2.CC_STAT_LEFT],stats[idx,cv2.CC_STAT_TOP],stats[idx,cv2.CC_STAT_WIDTH],stats[idx,cv2.CC_STAT_HEIGHT]
        dx=max(x0-(x1+w1),x1-(x0+w0),0)
        dy=max(y0-(y1+h1),y1-(y0+h0),0)
        if np.hypot(dx,dy)<=max_gap_px:
            keep|=(labels==idx)
    kept=int(keep.sum())
    return keep,{'components':n_labels-1,'kept_pixels':kept,'dropped_pixels':total-kept}

def filter_points(points,table_z=0.,*,max_radius=None,max_height=None):
    """Reject depth/height outliers and distant XY spatial outliers via median + MAD."""
    pts=np.asarray(points,dtype=np.float64)
    if len(pts)<12: raise ValueError('insufficient valid depth')
    xy_med=np.median(pts[:,:2],axis=0)
    base_z=float(table_z(xy_med) if callable(table_z) else table_z)
    z=pts[:,2]
    z_ok=z>=base_z-0.005
    if max_height is not None:
        z_ok&=z<=base_z+max_height
    if z_ok.sum()>=12:
        pts=pts[z_ok]; z=pts[:,2]
    # Reject closer-than-object occluder points (e.g., robot arm above brick).
    z_q75=float(np.percentile(z,75)); z_med=float(np.median(z))
    z_mad=float(np.median(np.abs(z-z_med)))
    z_hi=z_q75+max(0.015,4.0*1.4826*z_mad)
    z_keep=z<=z_hi
    if z_keep.sum()>=12:
        pts=pts[z_keep]
    # Robust radial XY outlier rejection around the point-cloud median.
    xy=pts[:,:2]; center=np.median(xy,axis=0)
    dist=np.linalg.norm(xy-center,axis=1)
    med_d=float(np.median(dist)); mad_d=float(np.median(np.abs(dist-med_d)))
    cutoff=max(med_d+3.5*1.4826*mad_d,med_d*1.85,0.018)
    if max_radius is not None:
        cutoff=min(cutoff,float(max_radius))
    inliers=pts[dist<=cutoff]
    if len(inliers)<12:
        # Fallback: keep closest 75% of points if radial cutoff was too strict.
        order=np.argsort(dist)[:max(12,int(len(pts)*0.75))]
        inliers=pts[order]
    if len(inliers)<12: raise ValueError('insufficient valid depth')
    return inliers

SQUARE_ASPECT=1.3


def yaw_symmetry(size_xy) -> int:
    """Rotational symmetry order of a footprint: 4 for square (2x2), 2 for oblong (2x4)."""
    a,b=sorted(float(v) for v in np.asarray(size_xy)[:2])
    return 4 if b<=SQUARE_ASPECT*max(a,1e-9) else 2


def canonical_yaw(yaw: float, symmetry: int) -> float:
    """Wrap a footprint yaw to its symmetry period: [-pi/4, pi/4) for squares, [-pi/2, pi/2) otherwise."""
    period=np.pi/2 if symmetry==4 else np.pi
    return float((float(yaw)+period/2)%period-period/2)


def square_yaw(xy) -> float:
    """4-fold yaw of a square point footprint, in [-pi/4, pi/4).

    Second moments of a square are rotation invariant, so SVD axes are noise there. The
    4th angular harmonic is not: points far from the centre sit at the corners, so the
    r^4-weighted circular mean of 4*angle points at a corner; edges are 45 degrees away.
    Radii are clipped at the 98th percentile so stray points cannot dominate.
    """
    c=np.asarray(xy,dtype=float)-np.median(xy,axis=0)
    angle=np.arctan2(c[:,1],c[:,0]); r=np.linalg.norm(c,axis=1)
    w=np.minimum(r,np.percentile(r,98))**4
    corner=np.arctan2(np.sum(w*np.sin(4*angle)),np.sum(w*np.cos(4*angle)))/4
    return canonical_yaw(corner+np.pi/4,4)


def slope_direction(points, min_gradient: float=.25, min_rise: float=.006):
    """Down-slope yaw of a sloped top surface, or None for a flat top (bricks, plates).

    Fits z = a x + b y + c to the upper half of the points (top surfaces; studs add symmetric
    bumps only) and requires both a steep gradient and a real height difference across the part.
    """
    pts=np.asarray(points,float)
    if len(pts)<30: return None
    upper=pts[pts[:,2]>=np.percentile(pts[:,2],40)]
    A=np.c_[upper[:,:2]-upper[:,:2].mean(0),np.ones(len(upper))]
    (a,b,_),*_=np.linalg.lstsq(A,upper[:,2],rcond=None)
    rise=float(np.percentile(pts[:,2],95)-np.percentile(upper[:,2],10))
    if np.hypot(a,b)<min_gradient or rise<min_rise: return None
    return float(np.arctan2(-b,-a))


def obb(points,table_z=0.,plane_normal=None,*,expected_sizes=None,max_radius=None,max_height=None,info=None):
    """Oriented footprint; `info` (dict) receives 'oriented': True for a sloped / curved square top."""
    if len(points)<12: raise ValueError('insufficient valid depth')
    pts=filter_points(points,table_z,max_radius=max_radius,max_height=max_height)
    # Fit XY principal axes; tabletop top-view sees only upper surfaces. Infer height from support plane.
    xy=pts[:,:2]; center=np.median(xy,axis=0); _,_,V=np.linalg.svd(xy-center,full_matrices=False); R=V.T
    if np.linalg.det(R)<0: R[:,1]*=-1
    p=(xy-center)@R; lo,hi=np.percentile(p,[2,98],axis=0); size=hi-lo
    slope=None
    if expected_sizes and yaw_symmetry(size)==4:
        # Square footprint: SVD axes are arbitrary; re-estimate the 4-fold yaw.
        theta=square_yaw(xy); c,s=np.cos(theta),np.sin(theta); R=np.array([[c,-s],[s,c]])
        p=(xy-center)@R; lo,hi=np.percentile(p,[2,98],axis=0); size=hi-lo
        slope=slope_direction(pts)
        if slope is not None:
            # Sloped / curved top: the down-slope direction fixes the single grasp axis (body x).
            theta=canonical_yaw(slope,2); c,s=np.cos(theta),np.sin(theta); R=np.array([[c,-s],[s,c]])
            p=(xy-center)@R; lo,hi=np.percentile(p,[2,98],axis=0); size=hi-lo
    if expected_sizes:
        max_dim=max(max(s) for s in expected_sizes)+0.008
        if np.any(size>max_dim):
            # Re-center around the dense core if extent still exceeds physical brick bounds.
            half=np.minimum(size/2,max_dim/2)
            med_p=np.median(p,axis=0)
            lo=np.maximum(lo,med_p-half); hi=np.minimum(hi,med_p+half)
            size=hi-lo
    if info is not None: info['oriented']=slope is not None
    pos=center+R@((lo+hi)/2); yaw=float(np.arctan2(R[1,0],R[0,0])); top=float(np.percentile(pts[:,2],98)); bottom=float(table_z(pos) if callable(table_z) else table_z); height=max(top-bottom,.001)
    return np.array([*pos,bottom+height/2]),np.array([*size,height]),yaw,top,float(np.percentile(pts[:,2],2))

def corners(node):
    x,y=node['size_3d'][:2]/2; yaw=node['yaw']; R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]); return np.array([[-x,-y],[-x,y],[x,y],[x,-y]])@R.T+node['pos_3d'][:2]

def xy_gap(a,b):
    # Separating-axis lower bound on polygon clearance; zero implies overlap.
    A,B=corners(a),corners(b); gaps=[]
    for C in (A,B):
        for e in (C[1]-C[0],C[2]-C[1]):
            axis=e/max(np.linalg.norm(e),1e-9); p=A@axis; q=B@axis; gaps.append(max(p.min()-q.max(),q.min()-p.max(),0))
    return max(gaps)

class SceneGraph:
    def __init__(self,height_reject=.034,association=.065,max_missed=4,*,affordances: bool=False,expected_sizes=DEFAULT_BRICK_SIZES):
        self.affordances=affordances; self.expected_sizes=expected_sizes; self.nodes={}; self.edges=[]; self.bins={}; self.next_id=0; self.threshold=height_reject; self.association=association; self.max_missed=max_missed
    def update(self,detections,depth,K,T,table_z=0.,view='top'):
        candidates=[]
        kernel=np.ones((3,3),np.uint8)
        for d in detections:
            is_bin=d.label in BIN_IDS
            is_brick=d.label.startswith('brick')
            if not (is_bin or is_brick): continue
            mask,mask_stats=filter_mask(d.mask) if is_brick else (np.asarray(d.mask,dtype=bool),{'components':1,'kept_pixels':int(np.count_nonzero(d.mask)),'dropped_pixels':0})
            pts=unproject(mask,depth,K,T)
            if len(pts)<12: continue
            if is_bin:
                p,size,yaw,top,lowest=obb(pts,table_z)
                self.bins[d.label]={'pos_3d':np.r_[p[:2],table_z(p[:2]) if callable(table_z) else table_z],'size_3d':size,'yaw':yaw,'rim_z':top}; continue
            max_rad=max(np.hypot(s[0],s[1])/2 for s in self.expected_sizes)+0.018 if self.expected_sizes else None
            shape_info={}
            p,size,yaw,top,lowest=obb(pts,table_z,expected_sizes=self.expected_sizes,max_radius=max_rad,max_height=0.095,info=shape_info)
            # Visibility check: detect closer-depth occluders (e.g., robot arm) bordering the mask.
            valid_d=depth[mask&np.isfinite(depth)&(depth>0)]
            occluder_px=0
            if len(valid_d):
                brick_d=float(np.percentile(valid_d,10))
                border=(cv2.dilate(mask.astype(np.uint8),kernel,iterations=1)>0)&~mask
                bd=depth[border]
                occluder_px=int(np.count_nonzero(np.isfinite(bd)&(bd>0)&(bd<brick_d-0.025)))
            vis_area=float(size[0]*size[1])
            expected_areas=[s[0]*s[1] for s in self.expected_sizes] if self.expected_sizes else [vis_area]
            ref_area=min(expected_areas,key=lambda a:abs(a-vis_area)) if expected_areas else max(vis_area,1e-9)
            visibility={**mask_stats,'occluder_edge_pixels':occluder_px,'occluded':bool(occluder_px>8),'visibility_ratio':float(min(1.0,vis_area/max(ref_area,1e-9)))}
            symmetry=2 if shape_info.get('oriented') else yaw_symmetry(size); yaw=canonical_yaw(yaw,symmetry)
            candidates.append({'pos_3d':p,'size_3d':size,'yaw':yaw,'symmetry':symmetry,'top_z':top,'visible_low_z':lowest,'mask':mask,'source_id':d.source_id,'missed':0,'visibility':visibility})
        previous=list(self.nodes); matched={}; used=set()
        if candidates and previous:
            cost=np.array([[0. if n.get('source_id') is not None and self.nodes[k].get('source_id')==n['source_id'] else (1e3 if n.get('source_id') is not None and self.nodes[k].get('source_id') is not None else np.linalg.norm(self.nodes[k]['pos_3d']-n['pos_3d'])) for n in candidates] for k in previous]); rows,cols=linear_sum_assignment(cost)
            for i,j in zip(rows,cols):
                if cost[i,j]<self.association: matched[j]=previous[i]; used.add(previous[i])
        for key in previous:
            if key not in used: self.nodes[key]['missed']+=1
            if self.nodes[key]['missed']>self.max_missed: del self.nodes[key]
        for j,n in enumerate(candidates):
            key=matched.get(j)
            if key is None: key=f'object_{self.next_id}'; self.next_id+=1
            old=self.nodes.get(key,{}); n.update(anomaly_status=old.get('anomaly_status','UNKNOWN'),anomaly_reason=old.get('anomaly_reason',''),views_seen=sorted(set(old.get('views_seen',[]))|{view})); self.nodes[key]=n
        self.edges=[]; active={k:n for k,n in self.nodes.items() if not n['missed']}; supported=set()
        for ka,a in active.items():
            for kb,b in active.items():
                if ka==kb: continue
                gap=xy_gap(a,b); dz=a['top_z']-b['top_z']
                if gap<.003 and .012<dz<.055:
                    self.edges.append((ka,'ON_TOP_OF',kb)); supported.add(ka)
                elif ka<kb and gap<.015 and abs(dz)<.018: self.edges.append((ka,'TOUCHING',kb))
        for key,n in active.items():
            if key in supported:
                support=max(active[b]['top_z'] for a,e,b in self.edges if a==key and e=='ON_TOP_OF'); h=max(n['top_z']-support,.001); n['size_3d'][2]=h; n['pos_3d'][2]=support+h/2
                if n['anomaly_reason']=='height outlier / possible occluded stack': n['anomaly_status']='UNKNOWN'; n['anomaly_reason']=''
            elif n['size_3d'][2]>self.threshold:
                n['anomaly_status']='REJECT'; n['anomaly_reason']='height outlier / possible occluded stack'
        for node in active.values():
            node['in_bin']=any(np.all(abs(node['pos_3d'][:2]-b['pos_3d'][:2])<np.maximum(b['size_3d'][:2]/2-.006,.015)) for b in self.bins.values())
        if self.affordances:
            from src.perception.grasp_affordances import relations
            self.edges.extend(relations(active))
        return self.as_dict()
    def as_dict(self): return {'nodes':self.nodes,'edges':self.edges,'bins':self.bins}
