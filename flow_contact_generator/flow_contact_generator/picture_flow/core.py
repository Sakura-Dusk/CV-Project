import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.special import expit

# gym-pusht local geometry, origin at the middle of the top edge.
VERTICES = np.array([[-60,0],[60,0],[60,30],[15,30],[15,120],[-15,120],[-15,30],[-60,30]],float)

def rotation(a):
    return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])

def transform(points, pose):
    return np.asarray(points) @ rotation(pose[2]).T + pose[:2]

def boundary(n=64):
    if n < 3: raise ValueError('At least three boundary points required')
    edges = np.roll(VERTICES,-1,axis=0)-VERTICES
    length = np.linalg.norm(edges,axis=1)
    distance = np.linspace(0,length.sum(),n,endpoint=False)
    cumulative = np.r_[0,np.cumsum(length)]
    idx = np.searchsorted(cumulative[1:],distance,side='right')
    return VERTICES[idx]+edges[idx]*((distance-cumulative[idx])/length[idx])[:,None]

def read_rgb(path):
    return np.asarray(Image.open(path).convert('RGB'))

def segment(rgb, target=False):
    rgb = np.asarray(rgb,float)
    color = np.array([144,238,144] if target else [119,136,153])
    mask = np.linalg.norm(rgb-color,axis=-1)<48
    # RoyalBlue pusher is occlusion, not evidence of absent object.
    occluded = np.linalg.norm(rgb-[65,105,225],axis=-1)<65
    if mask.sum()<12: raise ValueError('Insufficient visible T pixels; provide a binary mask for custom rendering')
    if target:
        occluded |= np.linalg.norm(rgb-[119,136,153],axis=-1)<48
    return mask,occluded

def _rectangle_sdf(p, center, half):
    q=np.abs(p-center)-half
    return np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(np.max(q,axis=-1),0)

def fit_pose(rgb, mask=None, target=False):
    h,w=rgb.shape[:2]
    if h!=w: raise ValueError('PushT geometry frontend requires square, uncropped images')
    if mask is None: mask,occluded=segment(rgb,target)
    else:
        mask=np.asarray(mask,bool); occluded=np.zeros((h,w),bool)
        if mask.shape!=(h,w) or mask.sum()<12: raise ValueError('Invalid mask')
    yy,xx=np.mgrid[:h,:w]; pixels=np.stack([xx,yy],axis=-1).reshape(-1,2)
    scale=w/512
    observed=mask.ravel().astype(float)
    keep=~occluded.ravel()
    centroid=pixels[observed>0].mean(0)
    def residual(pose):
        local=(pixels-pose[:2]) @ rotation(pose[2]) / scale
        sdf=np.minimum(_rectangle_sdf(local,[0,15],[60,15]),_rectangle_sdf(local,[0,75],[15,45]))
        return (expit(-sdf*scale/0.55)-observed)[keep]
    best=None
    for a in np.linspace(-np.pi,np.pi,16,endpoint=False):
        initial=np.r_[centroid-rotation(a)@np.array([0,40.7142857])*scale,a]
        fit=least_squares(residual,initial,max_nfev=65,ftol=1e-5)
        if best is None or np.mean(fit.fun**2)<best[0]: best=(np.mean(fit.fun**2),fit.x)
    score,pose=best
    pose[2]=(pose[2]+np.pi)%(2*np.pi)-np.pi
    # Reject unsupported images instead of silently inventing a valid reference.
    predicted=np.zeros(h*w,bool); predicted[keep]=(residual(pose)+observed[keep])>0.5
    visible_mask=mask.ravel() & keep
    iou=(predicted & visible_mask).sum()/max(1,(predicted|visible_mask).sum())
    if iou<0.60: raise ValueError(f'T shape fit rejected: visible IoU={iou:.3f}')
    return pose,dict(visible_iou=float(iou),pixel_mse=float(score))

def plan(current, goal, n=64, steps=8, max_translation=20., max_rotation=0.15, current_mask=None, goal_mask=None, embedded_goal=False, local_points=None):
    if steps<2 or max_translation<=0 or max_rotation<=0: raise ValueError('Invalid horizon or local motion limits')
    if current.shape!=goal.shape: raise ValueError('Image pair must share size and camera')
    start,sd=fit_pose(current,current_mask)
    end,gd=fit_pose(goal,goal_mask,target=embedded_goal)
    delta=end-start; delta[2]=(delta[2]+np.pi)%(2*np.pi)-np.pi
    # Limits are ENVIRONMENT units per entire local horizon, not control step.
    scale=current.shape[1]/512
    fraction=min(1.,max_translation*scale/max(np.linalg.norm(delta[:2]),1e-12),max_rotation/max(abs(delta[2]),1e-12))
    progress=np.linspace(0,1,steps)
    poses=start+progress[:,None]*delta*fraction
    local=(boundary(n) if local_points is None else np.asarray(local_points,float))*scale
    if local.ndim!=2 or local.shape[1]!=2 or len(local)<3 or not np.isfinite(local).all(): raise ValueError("Invalid local points")
    tracks=np.stack([transform(local,p) for p in poses],axis=1)
    full=np.stack([transform(local,start+s*delta) for s in progress],axis=1)
    metadata=dict(backend='visual_geometry',coordinate_system='image_pixels_xy_y_down',time_axis='normalized_progress',includes_current=True,physical_feasibility='not_verified',local_goal_fraction=float(fraction),current_fit=sd,goal_fit=gd,image_size=list(current.shape[1::-1]))
    return dict(X=tracks,X_global=full,local_points=local,poses=poses,goal_pose=end,progress=progress,metadata=metadata)

def rigid_fit(source,target):
    if len(source)<3 or np.linalg.matrix_rank(source-source.mean(0))<2: raise ValueError('Insufficient non-collinear object queries')
    weights=np.ones(len(source))
    for _ in range(6):
        weights/=weights.sum(); a=(source*weights[:,None]).sum(0); b=(target*weights[:,None]).sum(0)
        u,_,vt=np.linalg.svd((source-a).T@((target-b)*weights[:,None]))
        r=vt.T@np.diag([1,np.linalg.det(vt.T@u.T)])@u.T
        c=b-r@a
        residual=np.linalg.norm(source@r.T+c-target,axis=1)
        weights=1/np.maximum(1,residual/max(0.5,np.median(residual)*1.5))
    return r,c,float(np.sqrt(np.mean(residual**2)))

def adapt_tracks(queries,raw,mask,p0):
    """All coordinates in ORIGINAL image pixels. raw is [400,8,2]. No goal snapping."""
    queries=np.asarray(queries); raw=np.asarray(raw)
    if queries.shape!=(400,2) or raw.shape!=(400,8,2) or not np.isfinite(raw).all(): raise ValueError('Invalid Track2Act output')
    h,w=mask.shape
    ij=np.rint(queries).astype(int)
    valid=(ij[:,0]>=0)&(ij[:,0]<w)&(ij[:,1]>=0)&(ij[:,1]<h)
    selected=np.zeros(400,bool); selected[valid]=mask[ij[valid,1],ij[valid,0]]
    src=queries[selected]; predicted=raw[selected]
    corrected=[]; errors=[]
    for t in range(8):
        r,c,error=rigid_fit(src,predicted[:,t]); corrected.append(np.asarray(p0)@r.T+c); errors.append(error)
    corrected=np.stack(corrected,axis=1)
    start_error=float(np.linalg.norm(corrected[:,0]-p0,axis=-1).mean())
    corrected[:,0]=p0
    return dict(X=corrected,raw_tracks=raw,queries=queries,selected=selected,rigid_fit_rmse=np.array(errors),metadata=dict(backend='track2act',coordinate_system='image_pixels_xy_y_down',time_axis='normalized_progress',includes_current=True,start_correction_px=start_error,physical_feasibility='not_verified'))
