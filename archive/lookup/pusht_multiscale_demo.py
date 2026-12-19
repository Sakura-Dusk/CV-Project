"""比较固定20px与多推距检索；在线首次到达和停止后保持分别记录。"""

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

from . import REPO_ROOT
from .pusht_contact_pipeline import (
    DEFAULT_BANK, DEFAULT_MULTISCALE_BANK,
    configure_environment, executor_options, make_adapter,
)
def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    return value


def json_write(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
from .pusht_lookup_executor import BankPrimitiveExecutor
from pusht_adapter import PushTContactEnv, ShortFlowPlanner
from .pusht_visualize import predict_short_flow


LABELS = {
    "lookup": "固定20px检索 · 在线停止",
    "lookup-multiscale": "四档推距检索＋hold · 在线停止",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_episode(method, adapter, seed, directory, budget=30, flow_step=30., flow_angle=10., verify=True):
    directory.mkdir(parents=True, exist_ok=False)
    env = PushTContactEnv(obs_type="state", render_mode="rgb_array", damping=0.)
    env.control_hz, env.k_p, env.k_v = 30, 50., 14.
    env.reset(seed=seed)
    configure_environment(env, adapter, method)
    frames, stages, decisions, times, coverages = [], [], [], [], []
    current_decision, probe = -1, False
    started = time.perf_counter()

    def frame(inp, prediction, executor):
        b, a = env.block, env.agent
        frames.append([b.position.x, b.position.y, b.angle, a.position.x, a.position.y])
        stages.append(str(executor.state))
        decisions.append(current_decision if inp is not None and not probe else -1)
        times.append(executor.simulation_time)
        coverages.append(float(env._get_coverage()))

    executor = BankPrimitiveExecutor(env, frame_callback=frame, **executor_options(method))
    planner = ShortFlowPlanner(flow_step, np.deg2rad(flow_angle))
    pushes, started_pushes, completed_pushes = [], 0, 0
    reason = "push_budget_exhausted"
    try:
        initial_pose = env.current_pose().copy()
        initial_tool = np.asarray(env.agent.position).copy()
        initial_coverage = float(env._get_coverage())
        frame(None, None, executor)
        for current_decision in range(3 * budget):
            if started_pushes >= budget:
                break
            if not executor.prepare_for_observation():
                reason = "prepare_failed: " + executor.status
                break
            if executor.first_hit_success:
                reason = "first_hit_during_prepare"
                break
            inp, prediction, target = predict_short_flow(env, adapter, planner)
            frame_start = len(frames)
            observed = env.current_pose().copy()
            diagnostics = plain(getattr(adapter, "last_diagnostics", {}))
            executor.execute(inp, prediction)
            frame(inp, prediction, executor)
            result = plain(executor.last_result)
            started_pushes += int(result["n_push"] > 0)
            completed_pushes += int(result.get("primitive_completed", result["n_push"] == 90))
            record = {"replan": current_decision + 1, "observation_pose": observed.tolist(),
                      "short_target": target.tolist(), "contact": prediction.contact_point.tolist(),
                      "direction": prediction.orientation.tolist(), "command_distance_px": float(prediction.push_distance),
                      "diagnostics": diagnostics, "prepare": plain(executor.last_prepare_result),
                      "executor": result, "executor_status": executor.status,
                      "coverage_after": float(env._get_coverage()), "final_pose": env.current_pose().tolist(),
                      "frame_start": frame_start, "frame_end": len(frames)-1,
                      "started_pushes_so_far": started_pushes, "completed_pushes_so_far": completed_pushes}
            pushes.append(record)
            print(json.dumps({"method": method, "seed": seed, "replan": len(pushes),
                              "distance": prediction.push_distance, "coverage": record["coverage_after"],
                              "hit": executor.first_hit_success, "status": executor.status}, ensure_ascii=False), flush=True)
            if executor.first_hit_success:
                reason = "first_hit_during_execution"
                break
            if result.get("stopped"):
                reason = "hold_selected_without_success"
                break
            if result.get("failure"):
                reason = "execution_failed: " + result["failure"]
                break
        else:
            reason = "decision_budget_exhausted"
        frame(None, None, executor)
        terminal_frame = len(frames)-1
        terminal_pose = env.current_pose().copy()
        terminal_coverage = float(env._get_coverage())
        terminal_time = executor.simulation_time
        terminal_substep = executor.total_substeps
        first_hit = plain(executor.first_hit)
        first_hit_success = bool(executor.first_hit_success)
        stability = None
        if first_hit_success and verify:
            probe = True
            stability = plain(executor.verify_stable_success())
            frame(None, None, executor)
        summary = {
            "method": method, "label": LABELS[method], "seed": seed,
            "flow_source": "ShortFlowPlanner 的参考flow，非独立模型预测",
            "environment": "pusht_legacy_no_wall_v1", "success_threshold": float(env.success_threshold),
            "success_check_substeps": 3, "success_protocol": "first_hit_then_separate_physical_stop_probe",
            "initial_pose": initial_pose.tolist(), "initial_tool": initial_tool.tolist(),
            "goal_pose": env.goal_pose.tolist(), "initial_coverage": initial_coverage,
            "terminal_pose": terminal_pose.tolist(), "terminal_coverage": terminal_coverage,
            "terminal_time": terminal_time, "terminal_substep": terminal_substep,
            "terminal_frame": terminal_frame, "first_hit": first_hit,
            "first_hit_success": first_hit_success, "task_success": first_hit_success,
            "stable_success": bool(stability and stability.get("stable_success")), "stability_probe": stability,
            "post_stop_coverage": float(env._get_coverage()) if stability else None,
            "final_pose": env.current_pose().tolist(), "final_coverage": float(env._get_coverage()),
            "peak_coverage": max(coverages[:terminal_frame+1]), "reason": reason,
            "replans": len(pushes), "started_pushes": started_pushes, "completed_pushes": completed_pushes,
            "budget": budget, "budget_unit": "started_push_primitives",
            "distance_histogram": dict(Counter(str(p["command_distance_px"]) for p in pushes if p["executor"]["n_push"] > 0)),
            "hold_count": sum(bool(p["executor"].get("stopped")) for p in pushes),
            "control_substeps_logged": len(env.action_history), "frame_count": len(frames),
            "wall_clock_seconds": time.perf_counter()-started, "pushes": pushes,
        }
        np.savez_compressed(directory/"frames.npz", states=np.asarray(frames), stages=np.asarray(stages),
                            decision=np.asarray(decisions), time=np.asarray(times), coverage=np.asarray(coverages))
        env.save_episode(directory/"episode.npz")
        json_write(directory/"executor_trace.json", plain(executor.substep_history))
        json_write(directory/"summary.json", summary)
        return summary
    finally:
        env.close()


def write_demo(directory, report):
    episodes = []
    for method in report["methods"]:
        for seed in report["seeds"]:
            folder = directory/"episodes"/f"{method}-seed{seed}"
            summary = json.loads((folder/"summary.json").read_text())
            with np.load(folder/"frames.npz", allow_pickle=False) as data:
                episode = {key: np.round(data[key],5).tolist() if data[key].dtype.kind == "f" else data[key].tolist()
                           for key in data.files}
            episode["summary"] = {key: value for key, value in summary.items() if key != "pushes"}
            episode["pushes"] = [{key: p[key] for key in ("observation_pose", "short_target", "contact", "direction", "command_distance_px", "executor_status")}
                                 for p in summary["pushes"]]
            episodes.append(episode)
    payload = json.dumps({"report": report, "episodes": episodes}, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PushT · 多推距 contact 检索</title><style>
body{margin:auto;padding:24px;max-width:1240px;background:#f5f7fa;color:#26384b;font:15px system-ui,sans-serif}h1{font-size:26px}p{line-height:1.7}.layout{display:grid;grid-template-columns:minmax(380px,1.5fr) minmax(300px,1fr);gap:22px}section{background:white;border:1px solid #dce3eb;border-radius:12px;padding:18px}svg{width:100%;background:#fff;border:1px solid #edf0f4}button,select{font:inherit;padding:8px;border:1px solid #c9d4df;border-radius:7px;background:white;margin:4px}button{cursor:pointer}input{width:100%}.legend{font-size:13px;line-height:1.8}.muted{color:#64778b;font-size:13px}.stats{display:grid;grid-template-columns:1fr 1fr;gap:12px}.stats strong{display:block;font-size:24px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:9px;border-bottom:1px solid #e4eaf0;text-align:left}#state{min-height:42px}@media(max-width:800px){.layout{grid-template-columns:1fr}body{padding:12px}}
</style><h1>PushT：接触位置 × 推距，推动中检测成功</h1>
<p>64个接触位置 × 2 / 5 / 10 / 20 px实测响应，联合检索并允许保持不动。固定20px对照采用相同的在线成功检查。达到95%后的真实制动与退离单独显示。</p>
<div class="layout"><section><label>方法 <select id="method"></select></label><label>初态 <select id="seed"></select></label>
<svg id="scene" viewBox="0 0 512 512" role="img" aria-label="PushT实际状态回放"><path id="goal" fill="#d6ebdb" stroke="#4a9860" stroke-width="1.5"/><path id="short" fill="none" stroke="#e69a43" stroke-width="1.5" stroke-dasharray="5 3"/><path id="trail" fill="none" stroke="#b4c8db"/><g id="flow" stroke="#5799d3" stroke-width=".9"></g><path id="object" fill="#9ca7b3" stroke="#536574" stroke-width="1.4"/><circle id="tool" r="15" fill="#4888c6"/><circle id="contact" r="4" fill="#d84448"/><path id="direction" stroke="#d84448" stroke-width="2"/></svg>
<div class="legend">绿色：最终目标　橙色：本次短目标　蓝线：参考flow<br>灰色：当前物体　红点：选定contact　蓝圆：真实小球</div>
<input id="timeline" type="range" min="0" step="1" value="0"><button id="play">播放</button><button id="step">下一帧</button><button id="start">初态</button><button id="hit">到达／任务终点</button><button id="end">停止后终态</button><label>速度 <select id="speed"><option value="1">1×</option><option value="4">4×</option><option value="8" selected>8×</option></select></label><p class="muted" id="frame"></p></section>
<section><h2 id="label" style="font-size:19px"></h2><div class="stats"><div>任务终点覆盖率<strong id="terminal"></strong></div><div>停止后覆盖率<strong id="post"></strong></div></div><p id="outcome"></p><p id="state"></p><p id="command"></p><p class="muted" id="reason"></p><h3>相同10个初态的结果</h3><table><thead><tr><th>方法</th><th>首次到达</th><th>停止后保持</th></tr></thead><tbody id="table"></tbody></table><p class="muted">首次到达：每3个物理子步（0.03秒）检查覆盖率&gt;95%，命中后不继续原推动。停止后保持：另外执行真实PD制动、退离和静止检查，成功与否单独报告。</p></section></div>
<p class="muted">flow沿用ShortFlowPlanner的参考运动；没有接入独立的flow预测网络。数据来自实际物理执行，回放不移动或插值物体。hold不是任务成功；短推命令不是物体实际位移。停止检查段位于任务结束之后，不会据此继续重试。</p>
<script>const DATA=__DATA__;
const $=id=>document.getElementById(id),outline=[[-60,0],[60,0],[60,30],[15,30],[15,120],[-15,120],[-15,30],[-60,30]];
let episode,index=0,playing=false,last=null,elapsed=0;
function points(p){const c=Math.cos(p[2]),s=Math.sin(p[2]);return outline.map(([x,y])=>[p[0]+c*x-s*y,p[1]+s*x+c*y])}
function path(p){return points(p).map(([x,y],i)=>(i?'L':'M')+x+','+y).join(' ')+'Z'}
function choose(){playing=false;last=null;$('play').textContent='播放';episode=DATA.episodes.find(e=>e.summary.method===$('method').value&&String(e.summary.seed)===$('seed').value);index=0;elapsed=0;$('timeline').max=episode.states.length-1;const s=episode.summary;
 let lo=[0,0],hi=[512,512];function extend(p){for(let j=0;j<2;j++){lo[j]=Math.min(lo[j],p[j]-18);hi[j]=Math.max(hi[j],p[j]+18)}}for(const f of episode.states){points(f).forEach(extend);extend([f[3]-15,f[4]-15]);extend([f[3]+15,f[4]+15])}points(s.goal_pose).forEach(extend);for(const p of episode.pushes)points(p.short_target).forEach(extend);$('scene').setAttribute('viewBox',[...lo,hi[0]-lo[0],hi[1]-lo[1]].join(' '));
 $('label').textContent=DATA.report.labels[s.method]+' · seed '+s.seed;$('terminal').textContent=(s.terminal_coverage*100).toFixed(2)+'%';$('post').textContent=s.post_stop_coverage===null?'未检查':(s.post_stop_coverage*100).toFixed(2)+'%';$('outcome').textContent=(s.first_hit_success?'首次到达成功。':'本轮未达到95%。')+(s.stability_probe?(s.stable_success?'真实停止后保持成功。':'真实停止后未通过稳定成功检查。'):'');$('reason').textContent='实际推动 '+s.started_pushes+' 次；其中完整原语 '+s.completed_pushes+' 次。'+({'push_budget_exhausted':'达到推动预算。','hold_selected_without_success':'选择保持不动，未宣告成功。','first_hit_during_execution':'推动过程中命中阈值，提前结束原推动。','first_hit_during_prepare':'准备阶段命中阈值。'}[s.reason]||s.reason);draw()}
function draw(){const f=episode.states[index],d=episode.decision[index],p=d>=0?episode.pushes[d]:null,s=episode.summary;$('object').setAttribute('d',path(f));$('goal').setAttribute('d',path(s.goal_pose));$('tool').setAttribute('cx',f[3]);$('tool').setAttribute('cy',f[4]);$('short').setAttribute('d',p?path(p.short_target):'');const active=p&&p.command_distance_px>0;$('contact').style.display=active?'':'none';if(active){$('contact').setAttribute('cx',p.contact[0]);$('contact').setAttribute('cy',p.contact[1])}$('direction').setAttribute('d',active?'M'+p.contact.join(',')+' l'+p.direction.map(x=>p.command_distance_px*x).join(','):'');$('flow').innerHTML=p?points(p.observation_pose).map((v,i)=>{const w=points(p.short_target)[i];return '<line x1="'+v[0]+'" y1="'+v[1]+'" x2="'+w[0]+'" y2="'+w[1]+'"/>'}).join(''):'';$('trail').setAttribute('d',episode.states.slice(Math.max(0,index-150),index+1).map((v,i)=>(i?'L':'M')+v[3]+','+v[4]).join(' '));$('timeline').value=index;$('frame').textContent='仿真 '+episode.time[index].toFixed(2)+' 秒 · 当前覆盖率 '+(episode.coverage[index]*100).toFixed(2)+'% · 帧 '+index+'/'+(episode.states.length-1);$('state').textContent=(index>s.terminal_frame?'任务结束后的停止检查 · ':'任务执行 · ')+({'TRANSIT':'绕行','SETTLE':'等待静止','RETRACT':'退出接触','APPROACH':'建立接触','PUSH':'推动','BRAKE':'实际制动','VERIFY':'检查静止与保持','SUCCESS':'首次到达','READY':'准备观察','STOP':'保持不动','VERIFIED':'停止检查结束（结论见结果）'}[episode.stages[index]]||episode.stages[index]);$('command').textContent=p?'本次命令推距：'+p.command_distance_px+' px':'当前无推动命令';}
for(const method of DATA.report.methods){const option=document.createElement('option');option.value=method;option.textContent=DATA.report.labels[method];$('method').append(option);const a=DATA.report.aggregate[method],tr=document.createElement('tr');for(const value of [DATA.report.labels[method],a.first_hit_success_count+'/'+a.episodes,a.stable_success_count+'/'+a.episodes]){const td=document.createElement('td');td.textContent=value;tr.append(td)}$('table').append(tr)}for(const seed of DATA.report.seeds){const option=document.createElement('option');option.value=seed;option.textContent=seed;$('seed').append(option)}
$('method').onchange=choose;$('seed').onchange=choose;$('play').onclick=()=>{playing=!playing;if(playing&&index===episode.states.length-1)index=0;elapsed=episode.time[index];last=null;$('play').textContent=playing?'暂停':'播放'};function jump(i){playing=false;last=null;index=i;elapsed=episode.time[index];$('play').textContent='播放';draw()}$('timeline').oninput=()=>jump(+$('timeline').value);$('step').onclick=()=>jump(Math.min(index+1,episode.states.length-1));$('start').onclick=()=>jump(0);$('hit').onclick=()=>jump(episode.summary.terminal_frame);$('end').onclick=()=>jump(episode.states.length-1);function tick(t){if(playing){if(last!==null)elapsed+=(t-last)/1000*Number($('speed').value);while(index+1<episode.states.length&&episode.time[index+1]<=elapsed)index++;if(index===episode.states.length-1){playing=false;$('play').textContent='播放'}draw()}last=t;requestAnimationFrame(tick)}$('method').value=DATA.report.methods.includes('lookup-multiscale')?'lookup-multiscale':DATA.report.methods[0];choose();requestAnimationFrame(tick);
</script></html>'''
    (directory/"demo.html").write_text(html.replace("__DATA__", payload), encoding="utf-8")


def run(args):
    directory = args.output.resolve()
    if args.render_existing:
        write_demo(directory, json.loads((directory/"comparison.json").read_text()))
        return
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"输出已有内容：{directory}")
    directory.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), REPO_ROOT / "pusht_adapter.py", *[Path(__file__).with_name(name) for name in (
        "pusht_multiscale_backend.py", "pusht_lookup_backend.py", "pusht_lookup_executor.py",
        "pusht_contact_pipeline.py", "pusht_visualize.py")]]
    snapshot = directory/"source"; snapshot.mkdir()
    for path in sources:
        (snapshot/path.name).write_bytes(path.read_bytes())
    summaries = []
    for method in args.methods:
        bank = args.multiscale_bank if method == "lookup-multiscale" else args.bank_dir
        adapter = make_adapter(method, args.points, bank)
        for seed in args.seeds:
            summaries.append(run_episode(method, adapter, seed, directory/"episodes"/f"{method}-seed{seed}",
                                         args.pushes, args.flow_step, args.flow_angle_deg, not args.no_verify))
    aggregate = {}
    for method in args.methods:
        group = [s for s in summaries if s["method"] == method]
        distances = Counter()
        for s in group:
            distances.update(s["distance_histogram"])
        aggregate[method] = {
            "episodes": len(group), "first_hit_success_count": sum(s["first_hit_success"] for s in group),
            "stable_success_count": sum(s["stable_success"] for s in group),
            "mean_terminal_coverage": float(np.mean([s["terminal_coverage"] for s in group])),
            "mean_post_stop_coverage_on_hits": float(np.mean([s["post_stop_coverage"] for s in group if s["post_stop_coverage"] is not None])) if any(s["post_stop_coverage"] is not None for s in group) else None,
            "started_pushes": sum(s["started_pushes"] for s in group),
            "completed_pushes": sum(s["completed_pushes"] for s in group), "distance_histogram": dict(distances),
            "hold_count": sum(s["hold_count"] for s in group),
        }
    report = {"date": "2026-12-04", "methods": args.methods, "labels": LABELS, "seeds": args.seeds,
              "budget": args.pushes, "budget_unit": "started_push_primitives", "success_check_substeps": 3,
              "success_protocol": "first_hit_then_separate_physical_stop_probe", "flow_source": "ShortFlowPlanner",
              "flow_step_px": args.flow_step, "flow_angle_deg": args.flow_angle_deg,
              "bank_directory": str(args.bank_dir.resolve()), "multiscale_bank_directory": str(args.multiscale_bank.resolve()),
              "source_sha256": {path.name: sha256(snapshot/path.name) for path in sources},
              "aggregate": aggregate, "episodes": [{k:v for k,v in s.items() if k != "pushes"} for s in summaries]}
    json_write(directory/"comparison.json", report)
    write_demo(directory, report)
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--multiscale-bank", type=Path, default=DEFAULT_MULTISCALE_BANK)
    parser.add_argument("--methods", nargs="+", choices=tuple(LABELS), default=list(LABELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--pushes", type=int, default=30)
    parser.add_argument("--points", type=int, default=128)
    parser.add_argument("--flow-step", type=float, default=30.)
    parser.add_argument("--flow-angle-deg", type=float, default=10.)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--render-existing", action="store_true")
    args = parser.parse_args()
    if args.pushes < 1 or args.points < 8 or args.flow_step <= 0 or args.flow_angle_deg <= 0:
        parser.error("次数和flow幅度必须为正，材料点至少8个")
    run(args)


if __name__ == "__main__":
    main()
