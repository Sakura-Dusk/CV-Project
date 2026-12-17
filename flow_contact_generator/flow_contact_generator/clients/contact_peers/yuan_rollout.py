"""Run Yuan et al.'s released contact network and BIT* on the actual 2-D PushT plant."""
import argparse
from contextlib import closing
import hashlib
import heapq
import json
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import torch
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from picture_flow.core import VERTICES, boundary, rotation, transform
from gym_pusht.envs.pusht import PushTEnv

POINTS = boundary(64)
# Same fixed material IDs as the earlier PushT demos; normalized in the object's PCA frame below.
EDGES = np.roll(VERTICES,-1,axis=0)-VERTICES
LENGTHS = np.linalg.norm(EDGES,axis=1)
FACE = np.searchsorted(np.cumsum(LENGTHS), np.arange(64)*LENGTHS.sum()/64, side='right')
NORMALS = np.column_stack((EDGES[:,1],-EDGES[:,0]))[FACE]/LENGTHS[FACE,None]
POLY = Polygon(VERTICES)
RADIUS = 15.
CHECKPOINT_SHA = '718b99f0188eaedec5d445ec9d8f13461eb19c22b2219ce6057f93ef2ee3fee8'


def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)


def write_json(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clip_move(start, target, max_length):
    delta=target-start
    return start+delta*min(1.,max_length/max(np.linalg.norm(delta),1e-8))


class Approach:
    """Visibility graph for routing the finite-radius pusher around the inflated T."""
    def __init__(self):
        self.guard=POLY.buffer(15.5, resolution=8)
        self.nodes=np.array(POLY.buffer(19.5,resolution=3).exterior.coords)[:-1]
        self.graph=[[] for _ in self.nodes]
        for i,a in enumerate(self.nodes):
            for j in range(i):
                b=self.nodes[j]
                if self.visible(a,b):
                    dist=np.linalg.norm(a-b)
                    self.graph[i].append((j,dist)); self.graph[j].append((i,dist))

    def visible(self,a,b):
        return not LineString([a,b]).intersects(self.guard)

    def target(self,a,b,pose):
        if self.guard.contains(Point(a)):
            q=np.array(nearest_points(Point(a),self.guard.boundary)[1].coords[0])
            return a+unit(q-a)*8
        if self.visible(a,b):
            return b
        nodes_world=transform(self.nodes,pose)
        allowed=np.all((nodes_world>=22)&(nodes_world<=490),axis=1)
        queue=[]; best={}
        for i,node in enumerate(self.nodes):
            if allowed[i] and self.visible(a,node):
                d=float(np.linalg.norm(a-node))
                heapq.heappush(queue,(d,i,i)); best[i]=d
        shortest=np.inf; next_point=None
        while queue:
            cost,i,first=heapq.heappop(queue)
            if cost>=shortest or cost>best[i]: continue
            if self.visible(self.nodes[i],b):
                total=cost+np.linalg.norm(self.nodes[i]-b)
                if total<shortest:
                    shortest=total; next_point=self.nodes[first]
            for j,length in self.graph[i]:
                new=length+cost
                if allowed[j] and new<best.get(j,np.inf):
                    best[j]=new; heapq.heappush(queue,(new,j,first))
        return next_point


def thin_solid_cloud():
    # 64 identifiable boundary points at eight heights, plus 512 top/bottom surface samples.
    heights=np.linspace(-10,10,8)
    side=np.column_stack((np.repeat(POINTS,8,axis=0),np.tile(heights,len(POINTS))))
    rng=np.random.default_rng(42)
    xy=[]
    while len(xy)<256:
        candidate=rng.uniform([-60,0],[60,120])
        if POLY.contains(Point(candidate)): xy.append(candidate)
    flat=np.repeat(np.array(xy),2,axis=0)
    faces=np.column_stack((flat,np.tile([-10.,10.],256)))
    cloud=np.vstack((side,faces))
    center=cloud.mean(0)[:2]
    _,_,axes=np.linalg.svd(cloud[:,:2]-center,full_matrices=False)
    x=axes[0].copy()
    if x[1]<0: x=-x
    axes=np.column_stack((x,[-x[1],x[0]]))
    cloud[:,:2]=(cloud[:,:2]-center)@axes
    return cloud,center,axes


class NoBitstarPath(RuntimeError):
    """The pinned executable returned its no-path exit status."""


class BitstarReference:
    """Fixed planner and single-push waypoint used by the Yuan baseline."""
    def __init__(self, plan_bin):
        self.plan_bin = Path(plan_bin)
        _, self.center, _ = thin_solid_cloud()

    def path(self,pose,goal):
        start=np.r_[transform(self.center,pose)/512,wrap(pose[2])]
        target=np.r_[transform(self.center,goal)/512,wrap(goal[2])]
        # The CLI reads the count as an integer before extracting coordinate pairs.
        body_xy=(POINTS-self.center)/512
        values=[*start, *target, len(body_xy), *body_xy.ravel()]
        result=subprocess.run([self.plan_bin],input=' '.join(map(str,values)),text=True,capture_output=True,timeout=8)
        if result.returncode == 3:
            raise NoBitstarPath('BIT* found no path: ' + result.stderr[-300:])
        result.check_returncode()
        path=np.array([list(map(float,l.split())) for l in result.stdout.splitlines()])
        path[:,:2]*=512
        for p in path: p[:2]-=self.center@rotation(p[2]).T
        return path

    def short_goal(self, pose, goal):
        path = self.path(pose, goal)
        start = transform(self.center, pose)
        target = transform(self.center, path[1])
        angle = pose[2] + np.clip(wrap(path[1, 2] - pose[2]), -.21, .21)
        center = clip_move(start, target, 17.)
        return path, np.r_[center - self.center @ rotation(angle).T, angle]


class Yuan(BitstarReference):
    def __init__(self,root):
        sys.path.insert(0,str(root/'src/yuan/RHP_OCP'))
        from network.model import PointCloudEncoderDecoder
        self.net=PointCloudEncoderDecoder().cuda().eval()
        ckpt=root/'assets/model_100/checkpoint_epoch_149.pth'
        if sha(ckpt)!=CHECKPOINT_SHA: raise ValueError('Unexpected Yuan checkpoint hash')
        model_state=torch.load(ckpt,map_location='cpu',weights_only=True)['model_state_dict']
        self.net.load_state_dict(model_state,strict=True)
        cloud,self.center,self.axes=thin_solid_cloud()
        self.radius=float(np.linalg.norm(cloud,axis=1).max())
        self.cloud=torch.tensor(cloud/self.radius,dtype=torch.float32,device='cuda')[None]
        self.plan_bin=root/'assets/plan'

    def predict(self,pose,goal,rng,noise):
        path, sub = self.short_goal(pose, goal)
        clean=transform(POINTS,sub)
        proposal=clean.copy()
        if noise:
            ids=rng.choice(len(POINTS),10,replace=False)
            proposal[ids]+=rng.normal(0,8,(len(ids),2))
        # Fit corresponding noisy goal points once before the native SE(3) input.
        u,_,vt=np.linalg.svd((POINTS-POINTS.mean(0)).T@(proposal-proposal.mean(0)))
        sign=np.linalg.det(u@vt)
        r=u@np.diag([1.,sign])@vt
        theta=np.arctan2(r[0,1],r[0,0])
        fitted=np.r_[proposal.mean(0)-POINTS.mean(0)@r,theta]
        reference=dict(path=path,clean=clean,proposal=proposal,fitted=fitted,subgoal=sub)
        return self.predict_reference(pose,reference)

    def predict_reference(self,pose,reference):
        fitted=np.asarray(reference['fitted'])
        start=transform(self.center,pose)
        delta=(transform(self.center,fitted)-start)@rotation(pose[2])@self.axes/self.radius
        theta=wrap(fitted[2]-pose[2])
        cond=np.r_[delta,0.,np.cos(theta/2),0.,0.,np.sin(theta/2)]
        with torch.inference_mode():
            logits,dirs,dist=self.net(self.cloud,torch.as_tensor(cond,dtype=torch.float32,device='cuda')[None])
        all_scores=logits.sigmoid().detach().cpu().numpy().reshape(-1)
        all_dirs=dirs.detach().cpu().numpy().reshape(-1,3)
        all_dist=dist.detach().cpu().numpy().reshape(-1)*self.radius
        # The circular 2-D tip can only contact the sidewalls. Respect the direction of entry.
        side_dirs=unit(all_dirs[:512,:2]@self.axes.T).reshape(64,8,2)
        inward=(-side_dirs*NORMALS[:,None]).sum(-1)
        available=np.array([POLY.distance(Point(p+n*RADIUS))>=RADIUS-.2 for p,n in zip(POINTS,NORMALS)])
        pre_world=transform(POINTS+NORMALS*22,pose)
        available &= np.all((pre_world>21)&(pre_world<491),axis=1)
        compatible=(inward>.06)&available[:,None]&(all_dist[:512].reshape(64,8)>0)
        side_score=all_scores[:512].reshape(64,8)
        score=np.where(compatible,side_score,-1.)
        order=np.argsort(-score.max(1),kind='stable')
        detail={key:(v.tolist() if hasattr(v,'tolist') else v) for key,v in reference.items()}
        detail.update(condition=cond.tolist(),scores=side_score.max(1).tolist(),
                      valid=compatible.any(1).tolist(),admissible_scores=score.max(1).tolist())
        raw=(all_scores,all_dirs,all_dist)
        return order,score,side_dirs,all_dist,detail,raw


def state(env):
    return np.r_[env.block.position,env.block.angle],np.array(env.agent.position)


def rollout(model,case,out,noise,limit,reference_provider=None,*,replay_prefix=()):
    out.mkdir(parents=True)
    seed=19+case['episode']
    rng=np.random.default_rng(seed); route=Approach()
    env=PushTEnv(obs_type='state')
    env.reset(seed=seed)
    goal=np.array(case['goal']); env.goal_pose=goal.copy()
    env.block.angle=case['start'][2]; env.block.position=case['start'][:2]
    env.agent.position=case['pusher']
    for body in (env.block,env.agent):
        body.velocity=(0,0); body.angular_velocity=0; env.space.reindex_shapes_for_body(body)
    contacts=[]
    def hit(arbiter,space,data):
        env._handle_collision(arbiter,space,data)
        a,b=[s.body for s in arbiter.shapes]
        if {a,b}=={env.block,env.agent}:
            for pair in arbiter.contact_point_set.points:
                pt=pair.point_a if a==env.block else pair.point_b
                contacts.append([float(pt.x),float(pt.y)])
    env.collision_handeler.post_solve=hit
    for prior in replay_prefix:
        contacts.clear()
        env.step(np.asarray(prior['action']))
        pose,tip=state(env)
        np.testing.assert_allclose(np.r_[pose,tip],prior['next_pose']+prior['next_pusher'],atol=1e-8,rtol=0)
        np.testing.assert_allclose(np.asarray(contacts).reshape(-1,2),
                                   np.asarray(prior['contacts']).reshape(-1,2),atol=1e-8,rtol=0)
    if replay_prefix:
        pose,tip=state(env)
        write_json(out/'switch_state.json',dict(prefix_steps=len(replay_prefix),pose=pose.tolist(),pusher=tip.tolist(),
            block_velocity=list(env.block.velocity),block_angular_velocity=env.block.angular_velocity,
            tip_velocity=list(env.agent.velocity),tip_angular_velocity=env.agent.angular_velocity))
    trace=[]; decisions=[]; all_raw=[]; current=None
    coverage=float(env._get_coverage()); stop='step budget'
    with closing(env):
        for k in range(limit):
            pose,agent=state(env); local_agent=(agent-pose[:2])@rotation(pose[2])
            if current is None:
                if reference_provider is None:
                    prediction=model.predict(pose,goal,rng,noise)
                else:
                    reference_provider.observe_pusher(agent)
                    reference=reference_provider.get(pose,goal,rng,noise)
                    prediction=model.predict_reference(pose,reference)
                order,scores,dirs,dist,detail,raw=prediction
                for idx in order:
                    h=int(scores[idx].argmax())
                    if scores[idx,h]<0: break
                    ready=POINTS[idx]+NORMALS[idx]*22
                    if route.target(local_agent,ready,pose) is not None: break
                else:
                    raise RuntimeError('No approach candidate')
                if scores[idx,h]<0:
                    stop='no feasible inward sidewall contact'; break
                direction=dirs[idx,h]
                raw_length=float(dist[idx*8+h])
                detail.update(step=k,point=int(idx),height_index=h,direction_local=direction.tolist(),
                              raw_length=raw_length,length=float(np.clip(raw_length,4,42)))
                decisions.append(detail); all_raw.append(raw)
                current=dict(point=int(idx),ready=ready,phase='approach',age=0,push_age=0)
            d=decisions[-1]; idx=current['point']
            wp=transform(POINTS[idx],pose); normal=NORMALS[idx]@rotation(pose[2]).T
            ready=transform(current['ready'],pose)
            if current['phase']=='approach' and np.linalg.norm(agent-ready)<5:
                current['phase']='push'
                current['world_dir']=np.array(d['direction_local'])@rotation(pose[2]).T
                current['end']=wp+normal*(RADIUS-.5)+current['world_dir']*d['length']
            phase=current['phase']
            if phase=='approach':
                waypoint=route.target(local_agent,current['ready'],pose)
                if waypoint is None:
                    command=agent
                    current['age']=90
                else:
                    # Do not cut a corner of the visibility path with a large PD command.
                    command=clip_move(agent,transform(waypoint,pose),60.)
            else:
                command=clip_move(agent,current['end'],55.)
                current['push_age']+=1
            command=np.clip(command,17.,495.)
            contacts.clear()
            _,_,success,_,info=env.step(command)
            after,pusher=state(env)
            trace.append(dict(step=k,decision=len(decisions)-1,pose=pose.tolist(),pusher=agent.tolist(),
                              next_pose=after.tolist(),next_pusher=pusher.tolist(),phase=phase,
                              selected=wp.tolist(),action=command.tolist(),contacts=list(contacts),
                              coverage_before=coverage,coverage=float(info['coverage'])))
            coverage=float(info['coverage']); current['age']+=1
            if success:
                stop='95% task coverage'; break
            if (phase=='push' and (np.linalg.norm(pusher-current['end'])<2.5 or current['push_age']>=12)) or current['age']>=65:
                current=None
    if not trace: raise RuntimeError('Rollout produced no control steps')
    result=dict(case=case,noise=noise,seed=seed,stop=stop,threshold=.95,step_limit=limit,
                initial=trace[0]['coverage_before'],final=coverage,peak=max(t['coverage'] for t in trace),
                contact_steps=sum(bool(t['contacts']) for t in trace),steps=len(trace),
                num_decisions=len(decisions),host=socket.gethostname(),device=torch.cuda.get_device_name(),
                official_checkpoint_sha256=CHECKPOINT_SHA)
    write_json(out/'summary.json',result)
    write_json(out/'decisions.json',decisions); write_json(out/'steps.json',trace)
    actual=np.stack([transform(POINTS,t['pose']) for t in trace]+[transform(POINTS,trace[-1]['next_pose'])])
    starts=actual[[d['step'] for d in decisions]]
    np.savez_compressed(out/'flow_contact.npz',local_points=POINTS,actual_xy=actual,
                        goal_xy=transform(POINTS,goal),decision_steps=[d['step'] for d in decisions],
                        clean_flow=np.array([d['clean'] for d in decisions])-starts,
                        input_flow=np.array([d['proposal'] for d in decisions])-starts,
                        checkpoint_scores=np.stack([v[0] for v in all_raw]),
                        checkpoint_directions_xyz=np.stack([v[1] for v in all_raw]),
                        checkpoint_lengths_env=np.stack([v[2] for v in all_raw]),
                        canonical_cloud_normalized=model.cloud.detach().cpu().numpy()[0],
                        canonical_xy_axes=model.axes,canonical_center_local=model.center,
                        normalization_radius=model.radius)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--limit',type=int,default=250)
    args=p.parse_args(); cases=json.loads(Path(__file__).with_name('cases.json').read_text())
    args.out.mkdir(parents=True,exist_ok=False)
    model=Yuan(args.root); rows=[]
    for noise,case in [(False,c) for c in cases]+[(True,cases[0])]:
        name=f"episode_{case['episode']:06d}"+('_noisy' if noise else '')
        row=rollout(model,case,args.out/name,noise,args.limit)
        row['name']=name; rows.append(row); print(json.dumps(row),flush=True)
    write_json(args.out/'results.json',rows)


if __name__=='__main__': main()
