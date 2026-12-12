"""读取 Step 5/6 的真实数据，导出中文 PNG/PDF 报告与离线 GIF/MP4 回放。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs/.pushany-plot-deps"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path as MplPath
from PIL import Image
from shapely.geometry import Polygon


NAMES = {"ring": "带孔圆环", "c-shape": "C 形", "star": "五角星", "arrow": "非对称箭头"}
SOURCES = {"response_neighborhood": "实测响应邻域", "random_se2": "随机刚体运动",
           "difficult_combination": "组合运动挑战", "near_zero": "近零目标", "out_of_range": "超幅度目标"}
INK, MUTED, BLUE, GREEN, ORANGE, PURPLE, GREY = (
    "#182b49", "#596b7b", "#2266b4", "#07856d", "#d97425", "#885bb4", "#d7dfe5")
BG = "#ffffff"
FIGURES = []


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure():
    font = Path("/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        family = font_manager.FontProperties(fname=font).get_name()
        plt.rcParams["font.family"] = ["DejaVu Sans", family]
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 10,
                         "axes.edgecolor": "#c4cfd8", "axes.labelcolor": MUTED,
                         "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "figure.facecolor": BG, "axes.facecolor": BG,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.unicode_minus": False})


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def transform(points, pose):
    return points @ rotation(pose[2]).T + pose[:2]


def material_path(rings, pose=None):
    vertices, codes = [], []
    for ring in rings:
        points = ring if pose is None else transform(ring, pose)
        vertices.extend(np.vstack([points, points[:1]]))
        codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1) + [MplPath.CLOSEPOLY])
    return MplPath(np.asarray(vertices), codes)


def material(ax, data, pose=None, *, face="#edf1f5", edge=MUTED, alpha=1, lw=1.3, zorder=1, linestyle="-"):
    patch = PathPatch(material_path(data["rings"], pose), facecolor=face, edgecolor=edge,
                      alpha=alpha, linewidth=lw, zorder=zorder, linestyle=linestyle)
    ax.add_patch(patch)
    return patch


def setup_geometry(ax, data, *, poses=None, margin=30, labels=False):
    vertices = np.vstack(data["rings"])
    samples = [vertices] if poses is None else [transform(vertices, pose) for pose in poses]
    points = np.vstack(samples)
    low, high = points.min(0), points.max(0)
    center = (low + high) / 2
    radius = max(high - low) / 2 + margin
    ax.set(xlim=(center[0] - radius, center[0] + radius), ylim=(center[1] - radius, center[1] + radius))
    ax.set_aspect("equal")
    if labels:
        ax.set_xlabel("x / px"); ax.set_ylabel("y / px")
        ax.tick_params(labelsize=8)
    else:
        ax.set_axis_off()


def page(title, subtitle, *, size=(17, 10)):
    fig = plt.figure(figsize=size, layout="constrained")
    fig.suptitle(title + "\n" + subtitle, fontsize=19, fontweight="normal", color=INK)
    return fig


def footnote(fig, text):
    fig.supxlabel(text, fontsize=10, color=MUTED)


def save(fig, output, pdf, name):
    path = output / (name + ".png")
    fig.savefig(path, dpi=180, facecolor=BG)
    pdf.savefig(fig, facecolor=BG)
    FIGURES.append(path)
    plt.close(fig)
    print(path.name, flush=True)


def read_data(banks, labels):
    results = {}
    for name in NAMES:
        bp, lp = banks / name, labels / name
        manifest = json.loads((lp / "manifest.json").read_text())
        for relative, checksum in manifest["files_sha256"].items():
            if digest(lp / relative) != checksum:
                raise ValueError(f"派生文件校验失败：{name}/{relative}")
        for relative, checksum in manifest["contract"]["source_files_sha256"].items():
            if digest(bp / relative) != checksum:
                raise ValueError(f"源响应校验失败：{name}/{relative}")
        geo = load(lp / "geometry.npz")
        rings = [geo["ring_vertices"][start:end] for start, end in zip(geo["ring_offsets"][:-1], geo["ring_offsets"][1:])]
        scores, refs = load(lp / "labels.npz"), load(lp / "references.npz")
        known = scores["label_mask"][0]
        values = np.where(scores["label_mask"], scores["coverage_max"], -np.inf)
        candidates = values.argmax(axis=1)
        queries = np.arange(len(candidates))
        peaks, ends = values[queries, candidates], scores["coverage_end"][queries, candidates]
        gain = peaks - scores["coverage_initial"]
        eligible = ((refs["source"] == "response_neighborhood") & (scores["coverage_initial"] < .94)
                    & (gain > .03) & (peaks > .8))
        if not eligible.any():
            raise ValueError("没有满足预先声明条件的示例查询")
        q = int(np.argmax(np.where(eligible, peaks - ends, -np.inf)))
        candidate = int(candidates[q])
        traces = {}
        for c in np.flatnonzero(known):
            path = bp / f"rollouts/candidate-{c:04d}.npz"
            trace = load(path)
            traces[int(c)] = trace
        selected_trace = traces[candidate]
        top = np.flatnonzero(known)
        ordered = top[np.argsort(scores["coverage_max"][q, top], kind="stable")]
        alternatives = [candidate, int(ordered[len(ordered)//2]), int(ordered[0])]
        data = dict(name=name, bank=bp, label_dir=lp, geometry=geo, rings=rings, scores=scores,
                    refs=refs, known=known, q=q, candidate=candidate, traces=traces,
                    target=refs["target_pose_world"][q], selected_trace=selected_trace,
                    alternatives=list(dict.fromkeys(alternatives)), curves={})
        data["initial"] = selected_trace["states"][0, 6:9]
        data["peak_step"] = int(scores["peak_substep"][q, candidate])
        for c in data["alternatives"]:
            target = Polygon(transform(rings[0], data["target"]), [transform(r, data["target"]) for r in rings[1:]])
            curve = []
            for pose in traces[c]["states"][:, 6:9]:
                obj = Polygon(transform(rings[0], pose), [transform(r, pose) for r in rings[1:]])
                curve.append(np.clip(obj.intersection(target).area / target.area, 0, 1))
            curve = np.asarray(curve)
            if abs(curve.max() - scores["coverage_max"][q, c]) > 1e-9:
                raise ValueError("回放峰值不匹配")
            data["curves"][c] = curve
        results[name] = data
    return results


def geometry_page(data, output, pdf):
    fig = page("01  完整几何、合法接触与已采覆盖", "256 是外部区域的合法候选数；完整边界另存，孔内接触暂未启用")
    axs = fig.subplots(2, 4)
    for col, (name, d) in enumerate(data.items()):
        g = d["geometry"]
        ax = axs[0, col]
        setup_geometry(ax, d, margin=32)
        material(ax, d)
        for ring in d["rings"][1:]:
            ax.fill(ring[:, 0], ring[:, 1], color="#eee7f5", zorder=2)
        # 完整边界点与当前外部候选使用不同符号。
        boundary = g["boundary_points_local"]
        ax.scatter(boundary[:, 0], boundary[:, 1], color=PURPLE, s=4, alpha=.55, zorder=3)
        p, n = g["candidate_points_local"], g["candidate_normals_local"]
        ax.scatter(p[:, 0], p[:, 1], color=GREEN, s=9, zorder=4)
        indices = np.arange(0, 256, 24)
        ax.quiver(p[indices, 0], p[indices, 1], n[indices, 0]*9, n[indices, 1]*9,
                  angles="xy", scale_units="xy", scale=1, color=GREEN, width=.006, zorder=5)
        c = d["candidate"]
        pre = p[c] + (float(g["pusher_radius"]) + 2) * n[c]
        ax.add_patch(Circle(pre, float(g["pusher_radius"]), facecolor="#dbeafa", edgecolor=BLUE, alpha=.8))
        ax.set_title(f"{NAMES[name]}｜{len(d['rings'])-1} 个孔洞\n外部 256 候选 · 法向朝外", pad=12)
        ax = axs[1, col]
        setup_geometry(ax, d, margin=18)
        material(ax, d)
        ax.scatter(p[~d["known"], 0], p[~d["known"], 1], s=12, facecolor="none", edgecolor="#a9b7c3", linewidth=.6, zorder=3)
        ax.scatter(p[d["known"], 0], p[d["known"], 1], s=25, color=BLUE, zorder=4)
        ax.set_title(f"已采 {int(d['known'].sum())}/256\n未知 {int((~d['known']).sum())} 点保留掩码", fontsize=12)
    footnote(fig, "绿色点/箭头：外部合法候选及外法向   紫色：完整边界/孔洞   蓝色实点：真实已采   空心点：尚未采集")
    save(fig, output, pdf, "01-geometry-and-sampling")


def flow_panel(ax, d, query, *, title=None, arrows=18):
    motion = d["refs"]["motion_local"][query]
    points = d["geometry"]["candidate_points_local"]
    flow = d["refs"]["flow_ref"][query]
    setup_geometry(ax, d, poses=[np.zeros(3), motion], margin=15)
    material(ax, d, face="#e5eaf0", edge="#8b9aa8")
    material(ax, d, motion, face="none", edge=GREEN, lw=1.7, zorder=4)
    ids = np.arange(0, 256, arrows)
    ax.quiver(points[ids, 0], points[ids, 1], flow[ids, 0], flow[ids, 1], angles="xy",
              scale_units="xy", scale=1, color=ORANGE, width=.008, zorder=5,
              headwidth=3.4, headlength=4.2)
    if title is not None:
        ax.set_title(title, fontsize=11, pad=3)
    ax.text(.5, -.05, f"Q{query:03d}  Δ=({motion[0]:.2f}, {motion[1]:.2f})px  φ={np.rad2deg(motion[2]):+.2f}°",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.4, color=MUTED)


def query_page(data, output, pdf):
    fig = page("02  五类短 flow 查询", "灰色：初始材料区域   绿色轮廓：目标   橙色箭头：同批材料点的参考位移（按真实比例）", size=(20, 12))
    axs = fig.subplots(4, 5)
    for row, (name, d) in enumerate(data.items()):
        for col, source in enumerate(SOURCES):
            pool = np.flatnonzero(d["refs"]["source"] == source)
            if source == "random_se2":
                pool = pool[d["refs"]["motion_kind"][pool] == "rotation"]
            if source == "near_zero":
                pool = pool[np.linalg.norm(d["refs"]["motion_local"][pool], axis=1) > 0]
            query = int(pool[len(pool)//2])
            flow_panel(axs[row, col], d, query, title=f"{NAMES[name]} · {SOURCES[source]}")
    footnote(fig, "每形状 128 个普通查询 = 48 + 48 + 16 + 8 + 8；另有 8 个独立校准查询。近零箭头短是实际尺度，不是缺失。")
    save(fig, output, pdf, "02-flow-query-atlas")


def score_panel(ax, d, *, with_colorbar=True, highlight=True):
    g, q = d["geometry"], d["q"]
    p = g["candidate_points_local"]
    setup_geometry(ax, d, margin=20)
    material(ax, d)
    unknown = ~d["known"]
    ax.scatter(p[unknown, 0], p[unknown, 1], s=12, facecolor="none", edgecolor="#bac4cd", linewidth=.7, zorder=3)
    scatter = ax.scatter(p[d["known"], 0], p[d["known"], 1], s=40 if d["known"].sum()<256 else 15,
                         c=d["scores"]["contact_score"][q, d["known"]], cmap="viridis", vmin=.9, vmax=1., zorder=4)
    if highlight:
        c = d["candidate"]
        ax.scatter(*p[c], marker="*", s=180, color=ORANGE, edgecolor=INK, linewidth=.6, zorder=5)
    if with_colorbar:
        cb = plt.colorbar(scatter, ax=ax, fraction=.035, pad=.04, shrink=.75, ticks=[.9,.95,1.])
        cb.ax.tick_params(labelsize=8)
        cb.set_label("原始 Cmax（色阶 0.90–1.00）", fontsize=8)


def scores_page(data, output, pdf):
    fig = page("03  同一目标，不同接触点的效果", "颜色为原始最大覆盖率，色阶放大到 0.90–1.00；星号为已测候选中分数最高者", size=(19, 9.5))
    axs = fig.subplots(2, 4, gridspec_kw={"height_ratios":[1.2,1]})
    for col, (name, d) in enumerate(data.items()):
        q, c, s = d["q"], d["candidate"], d["scores"]
        score_panel(axs[0,col], d)
        axs[0,col].set_title(f"{NAMES[name]} · Q{q:03d}\n已测最优点 #{c}，Cmax={s['coverage_max'][q,c]:.3f}", fontsize=12)
        ax = axs[1,col]
        known = np.flatnonzero(d["known"])
        ax.scatter(known, s["coverage_max"][q, known], s=16, color=BLUE, label="过程最大值")
        ax.scatter(known, s["coverage_end"][q, known], s=14, color=ORANGE, marker="x", label="完整推完")
        ax.axhline(s["coverage_initial"][q], color=MUTED, linestyle="--", label="初始 / hold")
        ax.set(xlim=(-5,260), ylim=(max(0,float(np.nanmin(s['coverage_end'][q]))-.04),1.015), xlabel="外部候选索引", ylabel="目标覆盖率")
        ax.grid(alpha=.14)
        ax.legend(fontsize=8, loc="lower left", frameon=False)
    footnote(fig, "示例规则：实测响应邻域、初态 C0<0.94、改善>0.03，再选过程与终态差较大的查询。空心点/空白索引仍为未知；无模型预测。")
    save(fig, output, pdf, "03-contact-scores-and-final-state")


def heatmap_page(data, output, pdf):
    fig = page("04  全部查询 × 全部候选", "上：原始最大覆盖率 Cmax   下：归一化改善量 G（分母不小于 0.001）   灰色：未采，不是 0 分", size=(20, 10))
    axs = fig.subplots(2,4)
    for col,(name,d) in enumerate(data.items()):
        for row,key in enumerate(("coverage_max","normalized_gain")):
            ax=axs[row,col]
            cmap=plt.get_cmap("viridis" if row==0 else "magma").copy(); cmap.set_bad("#dce1e5")
            im=ax.imshow(np.ma.masked_invalid(d["scores"][key]), interpolation="nearest", aspect="auto", cmap=cmap, vmin=0,vmax=1,rasterized=True)
            ax.set_title(f"{NAMES[name]} · {'Cmax' if row==0 else 'G'}",fontsize=12)
            ax.set_xticks([0,64,128,192,255]); ax.set_xlabel("外部候选索引")
            ax.set_yticks([23.5,71.5,103.5,115.5,123.5])
            ax.set_yticklabels(["响应邻域","随机 SE(2)","组合挑战","近零","超幅度"],fontsize=9)
            for position in (47.5,95.5,111.5,119.5): ax.axhline(position,color="white",lw=.6)
            if col==3:
                cb=fig.colorbar(im,ax=ax,fraction=.03,pad=.03); cb.ax.tick_params(labelsize=8)
    footnote(fig,"圆环：每查询 256 个实测分数；其他形状：每查询 16 个实测分数。高 Cmax 可能来自高初始重叠，应结合 G 看实际改善。")
    save(fig,output,pdf,"04-all-query-score-matrices")


def rollout_panel(ax,d,step,title):
    trace=d["selected_trace"]
    poses=trace["states"][:,6:9]
    setup_geometry(ax,d,poses=[poses[0],poses[-1],d["target"]],margin=27)
    material(ax,d,d["target"],face="#dcf0e8",edge=GREEN,lw=2,zorder=1)
    material(ax,d,poses[step],face="#cedbe8",edge=BLUE,alpha=.8,lw=1.5,zorder=3)
    ax.plot(trace["states"][:step+1,0],trace["states"][:step+1,1],color=BLUE,ls=":",lw=1.4,zorder=4)
    ax.add_patch(Circle(trace["states"][step,:2],float(d["geometry"]["pusher_radius"]),facecolor="#c2d8f0",edgecolor=BLUE,alpha=.9,zorder=5))
    contacts=trace["contact_object_points"][trace["contact_substep"]==step]
    if len(contacts): ax.scatter(contacts[:,0],contacts[:,1],s=40,color=ORANGE,zorder=7)
    c=d["candidate"]
    point=transform(d["geometry"]["candidate_points_local"][c:c+1],poses[step])[0]
    ax.scatter(*point,marker="*",s=110,color=ORANGE,edgecolor=INK,linewidth=.6,zorder=6)
    ax.set_title(f"{title}\nt={trace['time'][step]:.2f}s · C={d['curves'][c][step]:.4f}",fontsize=12)


def curves_panel(ax,d):
    s,q=d["scores"],d["q"]
    trace=d["selected_trace"]
    first=int(trace["contact_substep"].min())
    ax.axvspan(0,trace["time"][first],color="#edf2f7",zorder=0)
    for index,c in enumerate(d["alternatives"]):
        ax.plot(d["traces"][c]["time"],d["curves"][c],lw=2.4 if index==0 else 1.5,
                color=(BLUE,PURPLE,ORANGE)[index],label=("已测最优" if index==0 else "已测中位" if index==1 else "已测低分")+f" #{c}")
    ax.axhline(s["coverage_initial"][q],color=MUTED,ls="--",lw=1.2,label="初始 / hold")
    peak=d["peak_step"]; c=d["candidate"]
    ax.scatter(trace["time"][peak],d["curves"][c][peak],color=BLUE,s=45,zorder=5)
    ax.axvline(trace["time"][peak],color=BLUE,ls=":",alpha=.6)
    ax.text(.03,.04,"浅色区：接近阶段",transform=ax.transAxes,color=MUTED,fontsize=9)
    ax.set(xlabel="真实物理时间 / s",ylabel="目标覆盖率",ylim=(max(0,min(curve.min() for curve in d['curves'].values())-.03),1.015))
    ax.grid(alpha=.12); ax.legend(loc="lower left",bbox_to_anchor=(0,.08),fontsize=8,frameon=False)


def detail_page(d,output,pdf):
    name,q,c=d["name"],d["q"],d["candidate"]
    s=d["scores"]
    motion=d["refs"]["motion_local"][q]
    fig=page(f"真实案例  {NAMES[name]} · 查询 Q{q:03d} · 已测最优候选 #{c}",
             f"目标 Δ=({motion[0]:.2f}, {motion[1]:.2f})px，φ={np.rad2deg(motion[2]):+.2f}°  |  初始 {s['coverage_initial'][q]:.3f} → 峰值 {s['coverage_max'][q,c]:.3f} → 终态 {s['coverage_end'][q,c]:.3f}",size=(16,9.6))
    axs=fig.subplots(2,3)
    rollout_panel(axs[0,0],d,0,"初始静止状态")
    rollout_panel(axs[0,1],d,d["peak_step"],"推程中的最早峰值")
    rollout_panel(axs[0,2],d,len(d["selected_trace"]["time"])-1,"固定 20 px 命令推完")
    flow_panel(axs[1,0],d,q,title="输入：同一批 256 点的短 flow")
    score_panel(axs[1,1],d); axs[1,1].set_title(f"输出：{int(d['known'].sum())} 个已测接触分数",fontsize=12)
    curves_panel(axs[1,2],d); axs[1,2].set_title("不同候选的完整覆盖率曲线",fontsize=12)
    footnote(fig,"绿色：目标材料区域；蓝色：真实物体/圆形工具；橙点：当时真实接触。离线峰值不等于工具能够瞬时制动停止。")
    save(fig,output,pdf,f"05-case-{name}")


def quality_page(data,labels,output,pdf):
    audit=json.loads((labels/"audit.json").read_text())
    fig=page("06  数据覆盖、来源与验收", "304 条真实候选响应 → 512 个普通查询 + 32 个独立校准查询；本次可视化只读取数据")
    axs=fig.subplots(2,2)
    names=[NAMES[name] for name in data]
    measured=np.array([int(d['known'].sum()) for d in data.values()])
    x=np.arange(4)
    axs[0,0].barh(x,measured,color=BLUE,label="已采 / 有标签")
    axs[0,0].barh(x,256-measured,left=measured,color=GREY,label="未采 / 未知")
    for i,v in enumerate(measured): axs[0,0].text(263,i,f"{v}/256",va="center",fontsize=10)
    axs[0,0].set(yticks=x,yticklabels=names,xlim=(0,300),xlabel="每个形状的外部候选数",title="采集完整性：不把未知点当负例")
    axs[0,0].legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1.02),ncol=2,fontsize=9)
    ax=axs[0,1]; counts=[48,48,16,8,8]
    bars=ax.bar(np.arange(5),counts,color=[BLUE,GREEN,PURPLE,ORANGE,"#c3a537"])
    ax.bar_label(bars,padding=3,fontsize=10)
    ax.set(xticks=np.arange(5),xticklabels=["响应邻域","随机运动","组合挑战","近零","超幅度"],ylim=(0,56),ylabel="查询数 / 每形状",title="普通查询分布（校准 8 个另存）")
    ax.tick_params(axis="x",labelsize=9)
    ax=axs[1,0]
    vals=[]
    for name,d in data.items():
        r=load(d["label_dir"]/"calibration_references.npz"); s=load(d["label_dir"]/"calibration_labels.npz")
        vals.append(s["contact_score"][np.arange(8),r["source_candidate"]])
    for i,values in enumerate(vals): ax.scatter(np.arange(8)+1,values,s=55-i*6,marker=["o","s","^","x"][i],color=[BLUE,GREEN,ORANGE,PURPLE][i],label=names[i])
    ax.set(title="32 个校准目标均重现覆盖率 1",xlabel="独立校准查询索引",ylabel="来源轨迹的最大覆盖率",ylim=(.999,1.001))
    ax.ticklabel_format(useOffset=False,axis="y");ax.grid(alpha=.15);ax.legend(fontsize=9,frameon=False)
    ax=axs[1,1];ax.set_axis_off()
    lines=[("38,912", "普通查询中的有效实测分数"),("92,160", "保持 NaN / 掩码的未知分数位置"),
           ("1,216", "已通过独立世界坐标面积复算的峰值"),(f"{audit['max_peak_area_error']:.2e}", "独立峰值面积复算的最大绝对差"),
           ("0", "hold 覆盖率漂移；新增物理执行次数")]
    for i,(number,label) in enumerate(lines):
        y=.90-i*.18
        ax.text(.03,y,number,fontsize=22,color=BLUE,va="center")
        ax.text(.34,y,label,fontsize=11,va="center")
    footnote(fig,"校准图的显示范围特意放大至 0.999–1.001。这里验证数据与计算流程；尚未训练模型，也不代表未见字母泛化。")
    save(fig,output,pdf,"06-quality-and-coverage")


def movie(data,output):
    fig=page("真实短推回放：目标固定，物体与工具按已存子步运动", "绿色目标 · 蓝色物体/工具 · 橙色接触点 | 4 倍慢放，原始 dt=0.01s",size=(12,9))
    axs=fig.subplots(2,2)
    artists=[]
    for ax,(name,d) in zip(axs.ravel(),data.items()):
        trace=d['selected_trace'];poses=trace['states'][:,6:9]
        setup_geometry(ax,d,poses=[poses[0],poses[-1],d['target']],margin=32)
        material(ax,d,d['target'],face="#def0e8",edge=GREEN,lw=2)
        body=material(ax,d,poses[0],face="#cfdde9",edge=BLUE,alpha=.84,lw=1.7,zorder=3)
        tool=Circle(trace['states'][0,:2],float(d['geometry']['pusher_radius']),facecolor="#a9ccec",edgecolor=BLUE,zorder=4);ax.add_patch(tool)
        contact=ax.scatter([],[],s=42,color=ORANGE,zorder=5)
        line,=ax.plot([],[],color=BLUE,ls=":",lw=1.5,zorder=4)
        title=ax.set_title("",fontsize=12)
        badge=ax.text(.5,.02,"",transform=ax.transAxes,ha="center",va="bottom",fontsize=11,color=BLUE)
        artists.append((d,body,tool,contact,line,title,badge))
    footnote(fig,"每个面板使用各自的示例查询及已测最优候选。峰值后继续显示固定短推，未模拟提前制动。")
    frames=[];durations=[]
    steps=sorted(set([*range(0,134,2),133]+[d['peak_step'] for d in data.values()]))
    for i,step in enumerate(steps):
        for d,body,tool,contact,line,title,badge in artists:
            trace=d['selected_trace'];k=min(step,len(trace['time'])-1)
            body.set_path(material_path(d['rings'],trace['states'][k,6:9]));tool.center=trace['states'][k,:2]
            contact.set_offsets(trace['contact_object_points'][trace['contact_substep']==k].reshape(-1,2))
            line.set_data(trace['states'][:k+1,0],trace['states'][:k+1,1])
            phase='接近' if k==0 or trace['phase'][max(0,k-1)]==0 else '短推'
            title.set_text(f"{NAMES[d['name']]} · Q{d['q']:03d} / 点 #{d['candidate']}\nt={trace['time'][k]:.2f}s · {phase} · C={d['curves'][d['candidate']][k]:.4f}")
            label='峰值尚未到达' if k<d['peak_step'] else '此刻为已存峰值' if k==d['peak_step'] else '峰值已过，继续推至固定终点'
            badge.set_text(label)
        fig.canvas.draw()
        frame=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()
        frames.append(Image.fromarray(frame))
        duration=600 if i==0 else 1400 if i==len(steps)-1 else max(20,(steps[i+1]-step)*40)
        durations.append(duration)
    frames[0].save(output/'07-four-shape-replay.gif',save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=False)
    ffmpeg=shutil.which('ffmpeg')
    if ffmpeg:
        width,height=frames[0].size
        args=[ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
              '-r','25','-i','pipe:0','-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(output/'07-four-shape-replay.mp4')]
        process=subprocess.Popen(args,stdin=subprocess.PIPE)
        try:
            for frame,duration in zip(frames,durations):
                pixels=np.asarray(frame).tobytes()
                for _ in range(max(1,round(duration/40))): process.stdin.write(pixels)
            process.stdin.close()
            if process.wait()!=0: raise RuntimeError('MP4 编码失败')
        finally:
            if process.poll() is None: process.kill();process.wait()
    plt.close(fig)
    print('07-four-shape-replay.gif / .mp4',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--banks',type=Path,default=ROOT/'runs/pushany-bank-step5-v1')
    parser.add_argument('--labels',type=Path,default=ROOT/'runs/pushany-labels-step6-v1')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/pushany-visual-report-v1')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    configure()
    data=read_data(args.banks,args.labels)
    with PdfPages(args.output/'pushany-progress-report.pdf') as pdf:
        pdf.infodict().update(Title='PushAny：几何、真实响应与接触分数',Author='CV-Project',Subject='Step 1–6 data visualization')
        geometry_page(data,args.output,pdf)
        query_page(data,args.output,pdf)
        scores_page(data,args.output,pdf)
        heatmap_page(data,args.output,pdf)
        for d in data.values(): detail_page(d,args.output,pdf)
        quality_page(data,args.labels,args.output,pdf)
    movie(data,args.output)
    selected={}
    for name,d in data.items():
        q,c,s=d['q'],d['candidate'],d['scores']
        selected[name]=dict(query=q,candidate=c,source=str(d['refs']['source'][q]),motion_local=d['refs']['motion_local'][q].tolist(),
                            coverage_initial=float(s['coverage_initial'][q]),coverage_max=float(s['coverage_max'][q,c]),
                            coverage_end=float(s['coverage_end'][q,c]),peak_substep=d['peak_step'],
                            measured_candidates=int(d['known'].sum()),alternatives=d['alternatives'])
    (args.output/'selected-examples.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2)+'\n')
    readme='''# PushAny 静态图与真实回放

本目录读取现有 Step 5/6 数据，不重跑物理、不生成假模型预测。

- `pushany-progress-report.pdf`：9 页完整报告。
- `01-*`：完整几何、外部合法候选与真实采集覆盖。
- `02-*`：五类短 flow 查询，箭头按实际比例绘制。
- `03-*`：接触分数及终态对照，空心点为未知。
- `04-*`：所有查询 × 候选的 Cmax 与归一化改善量。
- `05-case-*`：四个真实案例，含初态、峰值、终态、flow、分数和曲线。
- `06-*`：查询/采集覆盖、校准与验收结果。
- `07-four-shape-replay.gif / .mp4`：四形状同时回放，4 倍慢放，末尾停留供对照。
- `selected-examples.json`：示例索引、数值与对照候选，可追溯到原始 NPZ。

示例选择规则：实测响应邻域、C0<0.94、改善>0.03、峰值>0.8；在满足条件者中取峰值与终态差最大者。
这是用于说明过冲的示例筛选，不是总体性能报告。星号/最优仅指当前已测候选；未采点是未知，不是 0 分。
原始完整子步用于所有数值和曲线；动画约每两子步显示一帧，额外保留各形状峰值帧，不作新物理积分。
局部 x/y 坐标遵循原始数据；屏幕仅为绘制视角。离线峰值不代表已验证的在线停止能力。

重新生成：
`PYTHONPATH=runs/.pushany-plot-deps .venv/bin/python Project/probes/pushany_visual_report.py`

若没有绘图库，可以安装到独立目录（不修改现有仿真环境）：
`.venv/bin/python -m pip install --target runs/.pushany-plot-deps --no-deps matplotlib==3.10.8 pillow==12.1.0 contourpy==1.3.3 cycler==0.12.1 fonttools==4.61.1 kiwisolver==1.4.9 packaging==25.0 pyparsing==3.3.1 python-dateutil==2.9.0.post0 six==1.17.0`
'''
    (args.output/'README.md').write_text(readme)
    files=sorted(p for p in args.output.iterdir() if p.is_file() and p.suffix!='.zip')
    with zipfile.ZipFile(args.output/'pushany-visual-demos.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files: archive.write(path,arcname=path.name)
    print(json.dumps({'output':str(args.output),'png_count':len(FIGURES),'examples':selected},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
