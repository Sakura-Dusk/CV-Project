"""保留原短目标 flow，在真实连续工具轨迹中比较响应库 contact 与 RHP。"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np

from pusht_contact_pipeline import DEFAULT_BANK, DEFAULT_RHP, configure_environment, make_adapter
from pusht_rhp_adapter import PushTContactEnv, ShortFlowPlanner
from pusht_rhp_visualize import ContactAwareExecutor, predict_short_flow


METHOD_LABELS = {"lookup": "响应库 contact", "rhp-contact": "RHP contact · 相同短推", "rhp": "原 RHP · 原执行器"}


def json_write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {key: plain(item) for key,item in value.items()}
    if isinstance(value, (tuple,list)):
        return [plain(item) for item in value]
    return value


def coverage_for_pose(env, pose):
    from gym_pusht.envs.pusht import pymunk_to_shapely
    body = env.get_goal_pose_body(pose)
    goal = env.get_goal_pose_body(env.goal_pose)
    shape = pymunk_to_shapely(body, env.block.shapes)
    goal_shape = pymunk_to_shapely(goal, env.block.shapes)
    return float(shape.intersection(goal_shape).area / goal_shape.area)


def run_episode(method, adapter, seed, output, max_replans=30, flow_step=30.0, flow_angle_deg=10.0):
    output.mkdir(parents=True, exist_ok=False)
    env = PushTContactEnv(obs_type="state", render_mode="rgb_array", damping=0.0)
    env.control_hz, env.k_p, env.k_v = 30, 50.0, 14.0
    env.metadata = dict(env.metadata, render_fps=0)
    frames, stages, decisions, pushes = [], [], [], []
    current_decision = -1
    start_time = time.perf_counter()

    def frame(adapter_input, prediction, executor):
        body, agent = env.block, env.agent
        frames.append([body.position.x, body.position.y, body.angle,
                       agent.position.x, agent.position.y])
        stages.append(str(executor.state))
        decisions.append(current_decision if adapter_input is not None else -1)

    env.reset(seed=seed)
    if method != "rhp":
        configure_environment(env, adapter, method)
    if method == "rhp":
        class RecordingNative(ContactAwareExecutor):
            def _draw(self, adapter_input, prediction):
                frame(adapter_input, prediction, self)
        executor = RecordingNative(env)
    else:
        from pusht_lookup_executor import BankPrimitiveExecutor
        executor = BankPrimitiveExecutor(env, frame_callback=frame)
    planner = ShortFlowPlanner(flow_step, np.deg2rad(flow_angle_deg))
    reason = "push_budget_exhausted"
    try:
        if method == "rhp":
            # 参考演示保留原执行器的墙／动作裁剪，与同原语主对照分开解释。
            environment = "legacy_walled_native_demo"
        else:
            environment = "pusht_legacy_no_wall_v1"
        initial_pose, initial_tool = env.current_pose().copy(), np.asarray(env.agent.position).copy()
        initial_coverage = float(env._get_coverage())
        frame(None, None, executor)
        actual_pushes = 0
        budget_used = 0
        for current_decision in range(max_replans * 3):
            if env._get_coverage() > env.success_threshold:
                reason = "task_success"
                break
            if budget_used >= max_replans:
                break
            if method != "rhp":
                # 退离可能改变物体状态；在真实退离完成之后才构造本次flow。
                if not executor.prepare_for_observation():
                    reason = "pre_observation_failed: " + str(executor.status)
                    break
                if env._get_coverage() > env.success_threshold:
                    reason = "task_success_after_retract"
                    break
            observed = env.current_pose().copy()
            input_data, prediction, target = predict_short_flow(env, adapter, planner)
            diagnostics = plain(getattr(adapter, "last_diagnostics", {}))
            if not np.isfinite(np.r_[prediction.contact_point, prediction.orientation, prediction.push_distance]).all():
                raise RuntimeError("接触预测出现非有限值")
            frame_start = len(frames)
            coverage_before = float(env._get_coverage())
            completed = executor.execute(input_data, prediction)
            frame(input_data, prediction, executor)
            actual_pose = env.current_pose().copy()
            geometry = adapter.local_points
            def transform(pose):
                c,s=np.cos(pose[2]),np.sin(pose[2])
                return geometry @ np.array([[c,-s],[s,c]]).T+pose[:2]
            actual_flow = transform(actual_pose)-transform(observed)
            desired_flow = transform(target)-transform(observed)
            flow_error = float(np.sqrt(np.mean(np.sum((actual_flow-desired_flow)**2,axis=1))))
            executor_result = plain(getattr(executor, "last_result", {}))
            if method != "rhp":
                actual_pushes += int(executor_result.get("n_push", 0) == 90)
                budget_used = actual_pushes
            else:
                budget_used += 1
            push = {"replan": current_decision+1, "observation_pose": observed.tolist(),
                    "short_target": target.tolist(), "contact": prediction.contact_point.tolist(),
                    "direction": prediction.orientation.tolist(), "command_distance_px": float(prediction.push_distance),
                    "contact_confirmed": bool(completed), "coverage_before": coverage_before,
                    "coverage_after": float(env._get_coverage()), "final_pose": actual_pose.tolist(),
                    "flow_rms_error_px": flow_error, "diagnostics": diagnostics,
                    "executor": executor_result, "executor_status": str(executor.status),
                    "actual_pushes_so_far": actual_pushes if method != "rhp" else None,
                    "prepare": plain(getattr(executor, "last_prepare_result", {})),
                    "frame_start": frame_start, "frame_end": len(frames)-1}
            pushes.append(push)
            print(json.dumps({"method": method,"seed":seed,"replan":current_decision+1,
                              "coverage":push["coverage_after"],"status":executor.status},ensure_ascii=False),flush=True)
            if env._get_coverage() > env.success_threshold:
                reason="task_success"
                break
            if prediction.push_distance == 0:
                reason="input_stop_rule" if method != "rhp" else "native_predicted_zero_distance"
                break
        else:
            reason = "push_budget_exhausted" if budget_used >= max_replans else "decision_budget_exhausted"
        if method == "rhp" and reason == "push_budget_exhausted":
            reason = "replan_budget_exhausted"
        final_pose=env.current_pose().copy()
        coverage=float(env._get_coverage())
        recent=[p["diagnostics"].get("candidate_index",p["diagnostics"].get("selected_index")) for p in pushes[-8:]]
        alternating = len(recent)>=6 and None not in recent and len(set(recent))==2 and all(recent[i]==recent[i-2] for i in range(2,len(recent)))
        summary={"method":method,"label":METHOD_LABELS[method],"seed":seed,"environment":environment,
                 "initial_pose":initial_pose.tolist(),"initial_tool":initial_tool.tolist(),"goal_pose":env.goal_pose.tolist(),
                 "final_pose":final_pose.tolist(),"initial_coverage":initial_coverage,"final_coverage":coverage,
                 "best_coverage_at_replan_end":max([initial_coverage]+[p["coverage_after"] for p in pushes]),
                 "task_success":bool(coverage>env.success_threshold),"success_threshold":float(env.success_threshold),
                 "replans":len(pushes),"actual_pushes":actual_pushes if method != "rhp" else None,
                 "budget_unit":"completed_bank_primitives" if method != "rhp" else "replan_attempts",
                 "confirmed_pushes":sum(p["contact_confirmed"] and not p["executor"].get("stopped",False) for p in pushes),
                 "reason":reason,"last_eight_candidate_indices":recent,"two_contact_cycle_detected":alternating,
                 "final_body_origin_distance_px":float(np.linalg.norm(final_pose[:2]-env.goal_pose[:2])),
                 "final_angle_error_deg":float(np.rad2deg(abs((final_pose[2]-env.goal_pose[2]+np.pi)%(2*np.pi)-np.pi))),
                 "control_steps_logged":len(env.action_history),"frame_count":len(frames),
                 "wall_clock_seconds":time.perf_counter()-start_time,"flow_source":"ShortFlowPlanner (unchanged)",
                 "pushes":pushes}
        np.savez_compressed(output/"frames.npz",states=np.asarray(frames),stages=np.array(stages),decision=np.array(decisions))
        env.save_episode(output/"episode.npz")
        if hasattr(executor,"substep_history"):
            # 完整连续状态由控制器保存，类型以数值字段为主；JSON保留结构避免object-pickle。
            json_write(output/"executor_trace.json",plain(executor.substep_history))
        json_write(output/"summary.json",summary)
        return summary,{"method":method,"seed":seed,"frames":np.round(frames,4).tolist(),
                       "stages":stages,"decision":decisions,"summary":summary}
    finally:
        env.close()


def write_demo(output, report, episodes):
    # 将完整数值另存；网页仅嵌入回放所需字段，避免把每次日志重复带入。
    compact=[]
    for episode in episodes:
        summary=episode["summary"]
        pushes=[{key:p[key] for key in ("observation_pose","short_target","contact","direction","coverage_after","executor_status")}
                for p in summary["pushes"]]
        compact.append({"method":episode["method"],"seed":episode["seed"],"frames":episode["frames"],
                        "stages":episode["stages"],"decision":episode["decision"],"pushes":pushes,
                        "goal":summary["goal_pose"],"initial_coverage":summary["initial_coverage"],
                        "final_coverage":summary["final_coverage"],"success":summary["task_success"],
                        "reason":summary["reason"]})
    payload=json.dumps({"report":report,"episodes":compact},ensure_ascii=False,separators=(",",":"))
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PushT · 响应库 contact 闭环演示</title><style>
body{font:15px system-ui,sans-serif;color:#233649;background:#f5f7fa;max-width:1240px;margin:auto;padding:28px}h1{font-size:26px}p{line-height:1.8}
.layout{display:grid;grid-template-columns:minmax(400px,1.6fr) minmax(280px,1fr);gap:24px}section{background:white;border:1px solid #dce3eb;padding:20px;border-radius:12px}
svg{width:100%;height:auto;background:#fff;border:1px solid #e7edf2}select,button{font:inherit;padding:8px 12px;border:1px solid #c9d4df;background:white;border-radius:7px;margin:4px}button{cursor:pointer}input[type=range]{width:100%}.legend span{margin-right:12px;white-space:nowrap;font-size:13px}.legend i{display:inline-block;width:10px;height:10px;margin-right:4px}.stats{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:18px 0}.stats strong{font-size:23px;display:block}.muted{color:#63768a;font-size:13px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{text-align:left;padding:9px;border-bottom:1px solid #e7edf2}#state{min-height:48px}@media(max-width:800px){.layout{grid-template-columns:1fr}body{padding:14px}}
</style><h1>PushT：保留 flow，替换 contact</h1>
<p>相同的短目标规划器生成 flow，响应库检索或冻结 RHP 选择接触，再从真实小球位置退离、绕行、接近与短推。每次推动后重新观察和规划。</p>
<div class="layout"><section><label>方法 <select id="method"></select></label><label>初态 seed <select id="seed"></select></label>
<svg id="scene" viewBox="0 0 512 512" role="img" aria-label="PushT轨迹回放"><path id="goal" fill="#d2ead7" stroke="#4a9860" stroke-width="1.4"/><path id="short" fill="none" stroke="#e69a43" stroke-width="1.3" stroke-dasharray="5 3"/><path id="trail" fill="none" stroke="#adc2d6" stroke-width="1"/><g id="flow" stroke="#5a9cd5" stroke-width=".8"></g><path id="object" fill="#9aa5af" stroke="#536574" stroke-width="1.5"/><circle id="tool" r="15" fill="#4a83bb" opacity=".9"/><circle id="contact" r="4" fill="#d13f42"/><path id="direction" stroke="#d13f42" stroke-width="2"/></svg>
<div class="legend"><span><i style="background:#9aa5af"></i>当前物体</span><span><i style="background:#d2ead7"></i>最终目标</span><span><i style="background:#e69a43"></i>本次短目标</span><span><i style="background:#d13f42"></i>选定接触</span><span><i style="background:#4a83bb"></i>真实小球</span></div>
<input type="range" id="timeline" min="0" value="0" step="1"><div><button id="play">播放</button><button id="step">下一帧</button><button id="start">回到初态</button><button id="end">查看终态</button><label>速度<select id="speed"><option value=".25">0.25×</option><option value="1" selected>1×</option><option value="4">4×</option><option value="12">12×</option></select></label></div><p class="muted" id="frame"></p></section>
<section><h2 id="label" style="font-size:19px"></h2><div class="stats"><div>初始覆盖率<strong id="initial"></strong></div><div>终态覆盖率<strong id="final"></strong></div></div><p id="state"></p><p id="result"></p><p class="muted" id="scope"></p><h3>全部初态的结果</h3><table><thead><tr><th>方法</th><th>成功</th><th>平均终态覆盖率</th></tr></thead><tbody id="summary"></tbody></table><p class="muted">成功阈值为覆盖率超过95%。所有seed都可播放，seed=0为默认演示。原RHP的方向、推距、墙和执行器均沿用旧版，作为整系统参考单独列出。</p></section></div>
<p class="muted">上游是现有 ShortFlowPlanner 的参考 flow，并非独立的 flow 预测网络。响应库为固定T、固定物理和20px命令短推；末端可能因步长固定而来回振荡。回放由真实仿真状态记录生成，小球换边过程中没有瞬移。工具路径可超出原画布，视野自动包含整段轨迹。</p>
<script>const DATA=__PAYLOAD__;
const $=id=>document.getElementById(id),labels={'lookup':'响应库 contact','rhp-contact':'RHP contact · 相同短推','rhp':'原 RHP · 原执行器'};
let episode,index=0,playing=false,last=0,acc=0;
for(const method of DATA.report.methods){const option=document.createElement('option');option.value=method;option.textContent=labels[method];$('method').append(option)}
for(const seed of DATA.report.seeds){const option=document.createElement('option');option.value=seed;option.textContent=seed;$('seed').append(option)}
const outline=[[-60,0],[60,0],[60,30],[15,30],[15,120],[-15,120],[-15,30],[-60,30]];
function points(p){const c=Math.cos(p[2]),s=Math.sin(p[2]);return outline.map(([x,y])=>[p[0]+c*x-s*y,p[1]+s*x+c*y])}
function path(p){return points(p).map(([x,y],i)=>(i?'L':'M')+x+','+y).join(' ')+'Z'}
function load(){playing=false;$('play').textContent='播放';episode=DATA.episodes.find(e=>e.method===$('method').value&&String(e.seed)===$('seed').value);index=0;$('timeline').max=episode.frames.length-1;
 let loX=0,loY=0,hiX=512,hiY=512;for(const f of episode.frames){for(const p of [...points(f),[f[3]-20,f[4]-20],[f[3]+20,f[4]+20]]){loX=Math.min(loX,p[0]);loY=Math.min(loY,p[1]);hiX=Math.max(hiX,p[0]);hiY=Math.max(hiY,p[1])}}for(const p of points(episode.goal)){loX=Math.min(loX,p[0]);loY=Math.min(loY,p[1]);hiX=Math.max(hiX,p[0]);hiY=Math.max(hiY,p[1])}$('scene').setAttribute('viewBox',[loX-15,loY-15,hiX-loX+30,hiY-loY+30].join(' '));
 $('label').textContent=labels[episode.method]+' · seed '+episode.seed;$('initial').textContent=(episode.initial_coverage*100).toFixed(1)+'%';$('final').textContent=(episode.final_coverage*100).toFixed(1)+'%';$('result').textContent=episode.success?'已超过95%覆盖率，完成任务。':'本轮未超过95%覆盖率；终止原因：'+({'push_budget_exhausted':'达到推动次数上限','replan_budget_exhausted':'达到重规划尝试次数上限','input_stop_rule':'触发输入停止规则','native_predicted_zero_distance':'原模型输出零推距'}[episode.reason]||episode.reason);$('scope').textContent=episode.method==='rhp'?'参考组：旧版RHP联合输出方向和推距，保留旧执行器和墙，最多30次重规划尝试。':'主对照：无墙，沿接触内法向执行与响应库匹配的固定20px命令短推，最多30次完成的推动。';draw()}
function draw(){const f=episode.frames[index],d=episode.decision[index],push=d>=0?episode.pushes[d]:null;$('object').setAttribute('d',path(f));$('goal').setAttribute('d',path(episode.goal));$('tool').setAttribute('cx',f[3]);$('tool').setAttribute('cy',f[4]);$('short').setAttribute('d',push?path(push.short_target):'');
 $('contact').style.display=push?'':'none';$('direction').setAttribute('d',push?'M'+push.contact.join(',')+' l'+push.direction.map(x=>20*x).join(','):'');if(push){$('contact').setAttribute('cx',push.contact[0]);$('contact').setAttribute('cy',push.contact[1])}
 const now=push?points(push.observation_pose):[],future=push?points(push.short_target):[];$('flow').innerHTML=push?now.map((p,i)=>'<line x1="'+p[0]+'" y1="'+p[1]+'" x2="'+future[i][0]+'" y2="'+future[i][1]+'"/>').join(''):'';
 const lo=Math.max(0,index-180);$('trail').setAttribute('d',episode.frames.slice(lo,index+1).map((p,i)=>(i?'L':'M')+p[3]+','+p[4]).join(' '));$('timeline').value=index;$('frame').textContent='帧 '+index+' / '+(episode.frames.length-1)+' · '+(d<0?'准备下一次观察':(episode.method==='rhp'?'重规划尝试 ':'推动 ')+(d+1)+' / '+episode.pushes.length);$('state').textContent='当前阶段：'+({'TRANSIT':'绕行与接近','RETRACT':'退出接触','APPROACH':'建立接触','CONTACT':'建立接触','PUSH':'短推','SETTLE':'等待静止','DONE':'本次结束','IDLE':'等待','READY':'重新观察','STOP':'停止'}[episode.stages[index]]||episode.stages[index]);}
for(const method of DATA.report.methods){const m=DATA.report.aggregate[method];const tr=document.createElement('tr');for(const t of [labels[method],m.success_count+'/'+m.episode_count,(100*m.mean_final_coverage).toFixed(1)+'%']){const td=document.createElement('td');td.textContent=t;tr.append(td)}$('summary').append(tr)}
$('method').onchange=load;$('seed').onchange=load;$('play').onclick=()=>{playing=!playing;if(playing&&index===episode.frames.length-1)index=0;$('play').textContent=playing?'暂停':'播放';last=0};$('timeline').oninput=()=>{index=+$('timeline').value;draw()};$('step').onclick=()=>{index=Math.min(index+1,episode.frames.length-1);draw()};$('start').onclick=()=>{index=0;draw()};$('end').onclick=()=>{index=episode.frames.length-1;draw()};function tick(t){if(playing){if(!last)last=t;acc+=(t-last)*Number($('speed').value)/30;const frames=Math.floor(acc);acc-=frames;index=Math.min(index+frames,episode.frames.length-1);if(index===episode.frames.length-1){playing=false;$('play').textContent='播放'}draw()}last=t;requestAnimationFrame(tick)}load();requestAnimationFrame(tick);
</script></html>'''
    (output/"demo.html").write_text(html.replace("__PAYLOAD__",payload.replace("</","<\\/")),encoding="utf-8")


def run(args):
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"输出已有内容：{output}")
    output.mkdir(parents=True)
    summaries,episodes=[],[]
    for method in args.methods:
        adapter=make_adapter(method,args.points,args.bank_dir,args.rhp_root)
        for seed in args.seeds:
            summary,episode=run_episode(method,adapter,seed,output/"episodes"/f"{method}-seed{seed}",
                                        args.replans,args.flow_step,args.flow_angle_deg)
            summaries.append(summary);episodes.append(episode)
    aggregate={}
    for method in args.methods:
        group=[summary for summary in summaries if summary["method"]==method]
        aggregate[method]={"episode_count":len(group),"success_count":sum(s["task_success"] for s in group),
                           "mean_initial_coverage":float(np.mean([s["initial_coverage"] for s in group])),
                           "mean_final_coverage":float(np.mean([s["final_coverage"] for s in group])),
                           "median_final_coverage":float(np.median([s["final_coverage"] for s in group])),
                           "mean_best_coverage":float(np.mean([s["best_coverage_at_replan_end"] for s in group])),
                           "confirmed_pushes":sum(s["confirmed_pushes"] for s in group),
                           "actual_pushes":sum(s["actual_pushes"] for s in group) if method != "rhp" else None,
                           "replans":sum(s["replans"] for s in group)}
    sources=[Path(__file__),Path(__file__).parent/"pusht_lookup_backend.py",Path(__file__).parent/"pusht_lookup_executor.py"]
    report={"date":"2026-12-04","seeds":args.seeds,"methods":args.methods,"max_replans":args.replans,
            "budget_units":{"lookup":"completed_bank_primitives","rhp-contact":"completed_bank_primitives","rhp":"replan_attempts"},
            "flow_step_px":args.flow_step,"flow_angle_deg":args.flow_angle_deg,"flow_source":"原ShortFlowPlanner，未替换或重新训练",
            "bank_directory":str(args.bank_dir.resolve()),"aggregate":aggregate,
            "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            "limitations":["只有固定T与固定物理，10个配对seed属于小规模试验",
                           "RHP原生组使用旧执行器/墙/预测方向推距，不能将整系统差异仅归因contact",
                           "20px固定短推可能在目标附近震荡；未为演示缩短推距"],
            "episodes":[{k:v for k,v in summary.items() if k!="pushes"} for summary in summaries]}
    json_write(output/"comparison.json",report)
    write_demo(output,report,episodes)
    print(json.dumps(aggregate,ensure_ascii=False,indent=2))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-dir",type=Path,default=DEFAULT_BANK)
    parser.add_argument("--rhp-root",type=Path,default=DEFAULT_RHP)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--render-existing",action="store_true",help="只从已有记录重建HTML，不运行物理")
    parser.add_argument("--seeds",type=int,nargs="+",default=list(range(10)))
    parser.add_argument("--methods",choices=tuple(METHOD_LABELS),nargs="+",default=["lookup","rhp-contact","rhp"])
    parser.add_argument("--replans",type=int,default=30)
    parser.add_argument("--points",type=int,default=128)
    parser.add_argument("--flow-step",type=float,default=30.0)
    parser.add_argument("--flow-angle-deg",type=float,default=10.0)
    args=parser.parse_args()
    if args.render_existing:
        output = args.output.resolve()
        report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
        episodes = []
        for method in report["methods"]:
            for seed in report["seeds"]:
                directory = output / "episodes" / f"{method}-seed{seed}"
                summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
                with np.load(directory / "frames.npz", allow_pickle=False) as frames:
                    episodes.append({"method": method, "seed": seed, "summary": summary,
                                     "frames": np.round(frames["states"],4).tolist(),
                                     "stages": frames["stages"].tolist(), "decision": frames["decision"].tolist()})
        write_demo(output, report, episodes)
        print(f"已离线重建：{output / 'demo.html'}")
        return
    if args.replans<1 or args.points<3 or args.flow_step<=0 or args.flow_angle_deg<=0:
        parser.error("预算和flow幅度必须为正，材料点至少3个")
    run(args)


if __name__=="__main__":
    main()
