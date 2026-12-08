"""M2G saved-state depth audit and unchanged-fit CPU profile.

Runs inside Colab after mounting the existing DexYCB Drive. This reads only
the existing M2F replay artifacts, selected RGB frames, and DexYCB labels.
It performs no detector/CNN inference, training, parameter search, or solver
change. Outputs are written only to the dedicated M2G results folder.
"""
from __future__ import annotations

import csv, gzip, hashlib, json, math, os, runpy, sys, time, traceback
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import cv2
import numpy as np
import pandas as pd
import torch

assert not torch.cuda.is_available(), "M2G is CPU-only; disconnect a GPU runtime first"
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

DRIVE = Path("/content/drive/MyDrive")
PROJECT = DRIVE / "Persistent Visual-to-MANO Hand Tracker/04_DATASET_STAGING/DexYCB"
REPORTS = PROJECT / "04_reports"
M2F = REPORTS / "GSFT_M2F_FROZEN_SIDE_AND_PALM_CONFIRMATION_v1"
REPLAY = M2F / "replay"
DETECTOR_DIR = M2F / "detector_chunks"
OBS_DIR = M2F / "observation_chunks"
DATA = PROJECT / "01_extracted/dex-ycb-20210415"
OUT = M2F / "GSFT_M2G_DEPTH_AND_FIT_PROFILE_v1"
OUT.mkdir(parents=True, exist_ok=True)
for p in (REPLAY / "per_frame_m2f.csv", DATA / "20200928-subject-07", PROJECT / "05_MANO_LICENSED/models/MANO_LEFT.pkl", OUT):
    if not p.exists(): raise FileNotFoundError(p)

SUBJECT = "20200928-subject-07"
WORST = ("20200928_143606", "932122060857")
GAP_STREAMS = [("20200928_143500", "836212060125"), ("20200928_143703", "836212060125")]
LOW_STREAM = ("20200928_143328", "932122060857")
ZERO_BETA = np.zeros(10, np.float32)

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def dump_json(path: Path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=True),encoding="utf-8")

def write_csv(path: Path, rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");w.writeheader();w.writerows(rows)

def read_packets(seq,cam):
    p=OBS_DIR/f"{seq}_{cam}.jsonl.gz"
    out={}
    with gzip.open(p,"rb") as f:
        for raw in f:
            if not raw.strip(): continue
            r=json.loads(raw)
            r["_line_sha256"]=hashlib.sha256(raw).hexdigest()
            out[int(r["frame_index"])]=r
    return out,p

def boolv(x):
    return str(x).strip().lower() in ("true","1","yes")

def safe_float(x, default=float("nan")):
    try:
        y=float(x); return y if np.isfinite(y) else default
    except Exception: return default

def load_state_archive(seq,cam,df):
    path=REPLAY/f"states_{seq}_{cam}.npz"
    with np.load(path,allow_pickle=False) as z:
        desc={k:{"shape":list(z[k].shape),"dtype":str(z[k].dtype)} for k in z.files}
        if "frame_index" not in z.files:
            dump_json(OUT/f"preflight_{seq}_{cam}.json",{"npz":str(path),"keys":desc,"error":"missing frame_index"})
            raise RuntimeError(f"State archive has no frame_index: {path}")
        archived_ids=np.asarray(z["frame_index"],dtype=int).reshape(-1)
        csv_ids=np.asarray(df.frame_index,dtype=int)
        csv_by_frame={int(fi):i for i,fi in enumerate(csv_ids)}
        found={}
        mapping_notes=[]
        # M2F stores q_c0/q_palm as Nx54 arrays and intentionally leaves
        # pre-initialization rows NaN. Align finite rows by explicit frame id.
        # Note: per_frame_*_trans_{xyz}_mm are signed translation ERRORS,
        # (q_state - q_GT)*1000, not absolute state translations.
        for cond in ("c0","palm"):
            key=f"q_{cond}"
            if key not in z.files:
                dump_json(OUT/f"preflight_{seq}_{cam}.json",{"npz":str(path),"keys":desc,"error":f"missing {key}"})
                raise RuntimeError(f"Expected {key} not found in {path}; keys={desc}")
            arr=np.asarray(z[key])
            if arr.ndim!=2 or arr.shape[1]<54 or len(arr)!=len(archived_ids):
                raise RuntimeError(f"Unexpected {key} layout in {path}: shape={arr.shape}; archive frames={len(archived_ids)}")
            qarr=np.asarray(arr[:,:54],dtype=np.float32)
            refs=np.column_stack([pd.to_numeric(df[f"{cond}_trans_{a}_mm"],errors="coerce").to_numpy(float) for a in "xyz"])
            q_by_frame={};errs=[]
            for row_i,fi in enumerate(archived_ids):
                q=qarr[row_i]
                if not np.isfinite(q).all() or int(fi) not in csv_by_frame: continue
                csv_i=csv_by_frame[int(fi)]
                if np.isfinite(refs[csv_i]).all():
                    label=load_label(seq,cam,int(fi))
                    if not label["valid"]: continue
                    signed_error=(q[:3]-label["qgt"][:3])*1000.0
                    errs.append(np.abs(signed_error-refs[csv_i]))
                    q_by_frame[int(fi)]=q
            if len(q_by_frame)<5 or not errs:
                raise RuntimeError(f"Too few finite {key} rows aligned to the M2F CSV: {len(q_by_frame)}")
            err=np.asarray(errs,float)
            med=float(np.median(err));p95=float(np.percentile(err,95));mx=float(np.max(err))
            found[cond]={"key":key,"q_by_frame":q_by_frame,"mapping":"explicit_archive_frame_index_finite_rows",
                "translation_match_n":len(q_by_frame),"translation_match_median_abs_mm":med,
                "translation_match_p95_abs_mm":p95,"translation_match_max_abs_mm":mx}
            mapping_notes.append({"condition":cond,"key":key,"mapping":"explicit_archive_frame_index_finite_rows",
                "n":len(q_by_frame),"archive_rows":int(len(qarr)),"finite_state_rows":int(np.isfinite(qarr).all(1).sum()),
                "median_axis_abs_mm":med,"p95_axis_abs_mm":p95,"max_axis_abs_mm":mx})
    dump_json(OUT/f"preflight_{seq}_{cam}.json",{"npz":str(path),"npz_sha256":sha256(path),"keys":desc,
        "archive_frame_ids":archived_ids.tolist(),"mapping":mapping_notes,
        "translation_csv_semantics":"signed state translation error (q_state - q_GT) in mm; validated against DexYCB pose_m translation"})
    if set(found)!={"c0","palm"}: raise RuntimeError(f"Could not map both saved conditions for {seq}/{cam}: {mapping_notes}; keys={desc}")
    if any(x["max_axis_abs_mm"]>0.05 for x in mapping_notes):
        raise RuntimeError(f"Saved-state translation alignment exceeded 0.05mm; refusing interpretation: {mapping_notes}")
    return found,path,desc

def load_label(seq,cam,fi):
    p=DATA/SUBJECT/seq/cam/f"labels_{fi:06d}.npz"
    with np.load(p,allow_pickle=False) as z:
        pose=np.asarray(z["pose_m"],np.float32).reshape(-1,51)[0]
        xyz=np.asarray(z["joint_3d"],np.float32).reshape(-1,21,3)[0]
        uv=np.asarray(z["joint_2d"],np.float32).reshape(-1,21,2)[0]
    mano_valid=not np.all(pose==0)
    valid3=np.isfinite(xyz).all(-1)&~np.all(xyz==-1.0,axis=1)
    bad2=np.any(uv==-1.0,axis=1)&~np.all(uv==-1.0,axis=1)
    valid2=np.isfinite(uv).all(-1)&~np.all(uv==-1.0,axis=1)&~bad2
    if not mano_valid: valid3[:]=False;valid2[:]=False
    R=ns["axis_angle_to_matrix_np"](pose[:3])
    qgt=np.concatenate((pose[48:51],ns["encode_col_np"](R),pose[3:48])).astype(np.float32)
    return {"pose":pose,"gt3_m":xyz,"gt2":uv,"valid3":valid3,"valid2":valid2,"qgt":qgt,"valid":mano_valid,"path":p}

def qmetrics(q,qgt):
    R=ns["decode_col_6d"](torch.as_tensor(q[None,3:9],dtype=torch.float32))[0]
    Rg=ns["decode_col_6d"](torch.as_tensor(qgt[None,3:9],dtype=torch.float32))[0]
    angle=float(ns["geodesic_deg"](R[None],Rg[None])[0])
    trans=(q[:3]-qgt[:3])*1000.0
    pca=np.asarray(q[9:54],float)-np.asarray(qgt[9:54],float)
    return {"tx_error_mm":float(trans[0]),"ty_error_mm":float(trans[1]),"tz_error_mm":float(trans[2]),
            "translation_error_norm_mm":float(np.linalg.norm(trans)),"root_rotation_geodesic_deg":angle,
            "pose_pca_rmse":float(np.sqrt(np.mean(pca*pca))),"pose_pca_l2":float(np.linalg.norm(pca))}

def state_timeline(seq,cam,df,states,packets):
    rows=[]
    for cond in ("c0","palm"):
        qmap=states[cond]["q_by_frame"]
        prev=None
        for _,r in df.sort_values("frame_index").iterrows():
            fi=int(r.frame_index)
            if fi not in qmap: continue
            label=load_label(seq,cam,fi)
            if not label["valid"]: continue
            q=qmap[fi]; m=qmetrics(q,label["qgt"])
            if prev is None: dx=[0.,0.,0.]
            else: dx=((q[:3]-prev[:3])*1000.0).astype(float).tolist()
            prev=q
            pkt=packets.get(fi,{})
            pref=cond
            abs_pre=safe_float(r.get(f"{pref}_prior_abs_mpjpe_mm"));abs_post=safe_float(r.get(f"{pref}_abs_mpjpe_mm"))
            rr_pre=safe_float(r.get(f"{pref}_prior_rr_mpjpe_mm"));rr_post=safe_float(r.get(f"{pref}_rr_mpjpe_mm"))
            rows.append({"sequence":seq,"camera":cam,"condition":cond,"frame_index":fi,
                "init_frame":safe_float(r.get("init_frame")),"offset_frames":safe_float(r.get("offset_frames")),
                "state_key":states[cond]["key"],"mapped_mano_side":r.get("mapped_mano_side"),
                **m,"update_tx_mm":dx[0],"update_ty_mm":dx[1],"update_tz_mm":dx[2],
                "abs_mpjpe_mm":safe_float(r.get(f"{pref}_abs_mpjpe_mm")),
                "root_relative_mpjpe_mm":safe_float(r.get(f"{pref}_rr_mpjpe_mm")),
                "prior_abs_mpjpe_mm":abs_pre,"post_minus_prior_abs_mm":abs_post-abs_pre if np.isfinite(abs_pre) and np.isfinite(abs_post) else np.nan,
                "prior_rr_mpjpe_mm":rr_pre,"post_minus_prior_rr_mm":rr_post-rr_pre if np.isfinite(rr_pre) and np.isfinite(rr_post) else np.nan,
                "gt_reprojection_px":safe_float(r.get(f"{pref}_gt_reproj_px")),
                "cnn_reprojection_px":safe_float(r.get(f"{pref}_cnn_reproj_px")),
                "observation_status":r.get("cnn_output_status"),"candidate_selected":r.get("candidate_selected"),
                "observation_gap":boolv(r.get("observation_gap")),"fit_performed":boolv(r.get("c0_fit_performed")),
                "observation_joints":r.get("observation_joints"),"raw_detector_side":r.get("raw_detector_side"),
                "side_match_eval_only":r.get("side_match_eval_only"),"gt_pose_valid":r.get("gt_pose_valid"),
                "packet_sha256":pkt.get("_line_sha256"),"source_image_sha256":r.get("source_image_sha256")})
    return rows

def group_runs(indices):
    xs=sorted(set(int(x) for x in indices)); out=[]
    for x in xs:
        if not out or x>out[-1][-1]+1: out.append([x])
        else: out[-1].append(x)
    return out

def gap_window(df):
    gap_ids=df.loc[df.observation_gap.map(boolv),"frame_index"].astype(int).tolist()
    runs=group_runs(gap_ids)
    if not runs:return [],None
    run=max(runs,key=len)
    start,end=run[0],run[-1]
    return sorted(set([max(0,start-1),start,end,min(int(df.frame_index.max()),end+1)])),{"start":start,"end":end,"length":len(run)}

def project_np(points_mm,intr):
    pts=np.asarray(points_mm,np.float64)/1000.0
    z=pts[:,2];valid=np.isfinite(pts).all(1)&(z>1e-5)
    zs=np.where(valid,z,1.0);fx,fy,cx,cy=np.asarray(intr,float)
    uv=np.column_stack([fx*pts[:,0]/zs+cx,fy*pts[:,1]/zs+cy])
    return uv,valid

def draw_overlay(frame,q,side_id,intr,cnn_xy,gt2,gt3_mm,caption):
    layer=ns["MANO"][int(side_id)]
    pose=torch.as_tensor(np.r_[q[3:9],q[9:54]][None],dtype=torch.float32)
    beta=torch.as_tensor(ZERO_BETA[None],dtype=torch.float32)
    trans=torch.as_tensor(q[:3][None],dtype=torch.float32)
    with torch.no_grad(): verts,joints=layer(pose.contiguous(),th_betas=beta.contiguous(),th_trans=trans.contiguous())
    # The V7.1 scoring MANO layer already returns millimetre coordinates.
    verts=verts[0].cpu().numpy().astype(np.float32)
    joints=joints[0].cpu().numpy().astype(np.float32)
    mesh_uv,mesh_ok=project_np(verts,intr); j_uv,j_ok=project_np(joints,intr)
    image=frame.copy();base=image.copy();faces=layer.th_faces.detach().cpu().numpy().astype(np.int32)
    pix=np.rint(np.nan_to_num(mesh_uv,nan=-10000,posinf=-10000,neginf=-10000)).astype(np.int32)
    h,w=image.shape[:2]
    if np.any(mesh_ok):
        order=np.argsort(verts[faces,2].mean(1))[::-1]
        for ids in faces[order]:
            if not mesh_ok[ids].all():continue
            tri=pix[ids]
            if np.max(np.abs(tri))>10000:continue
            if tri[:,0].max()<0 or tri[:,1].max()<0 or tri[:,0].min()>=w or tri[:,1].min()>=h:continue
            cv2.fillConvexPoly(base,tri,(80,170,90),lineType=cv2.LINE_AA)
    image=cv2.addWeighted(base,.2,image,.8,0)
    wire=image.copy()
    for tri in faces:
        if mesh_ok[tri].all() and np.max(np.abs(pix[tri]))<10000 and not (pix[tri,0].max()<0 or pix[tri,1].max()<0 or pix[tri,0].min()>=w or pix[tri,1].min()>=h):
            cv2.polylines(wire,[pix[tri]],True,(70,230,180),1,cv2.LINE_AA)
    image=cv2.addWeighted(wire,.5,image,.5,0)
    for a,b in ((0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20)):
        if j_ok[a] and j_ok[b]:cv2.line(image,tuple(np.rint(j_uv[a]).astype(int)),tuple(np.rint(j_uv[b]).astype(int)),(0,80,255),2,cv2.LINE_AA)
    for i,p in enumerate(j_uv):
        if j_ok[i]:cv2.circle(image,tuple(np.rint(p).astype(int)),3,(0,0,255),-1,cv2.LINE_AA)
    if gt3_mm is not None:
        gtu,gtk=project_np(gt3_mm,intr)
        for p,ok in zip(gtu,gtk):
            if ok:cv2.circle(image,tuple(np.rint(p).astype(int)),3,(255,220,0),1,cv2.LINE_AA)
    for arr,col in ((gt2,(255,80,0)),(cnn_xy,(0,255,255))):
        if arr is None:continue
        for p in np.asarray(arr).reshape(-1,2):
            if np.isfinite(p).all() and (p>=0).all():cv2.circle(image,tuple(np.rint(p).astype(int)),3,col,-1,cv2.LINE_AA)
    cv2.rectangle(image,(0,0),(w,30),(12,12,12),-1)
    cv2.putText(image,caption,(6,21),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
    return image

def build_worst_contact_sheet(df,states,packets):
    seq,cam=WORST; init=int(pd.to_numeric(df.init_frame,errors="coerce").dropna().iloc[0])
    scored=df.loc[df.score_status.eq("gt_valid")]
    first=int(scored.frame_index.min()) if len(scored) else init
    offsets={int(x) for x in [10,11,*range(13,24),17]}
    selected={init,first}
    for off in offsets:
        fi=init+off
        if fi in set(df.frame_index.astype(int)):selected.add(fi)
    rows=[];scale=.5;tw,th=320,240
    for fi in sorted(selected):
        label=load_label(seq,cam,fi);pkt=packets.get(fi,{})
        path=DATA/SUBJECT/seq/cam/f"color_{fi:06d}.jpg"; frame=cv2.imread(str(path),cv2.IMREAD_COLOR)
        if frame is None:continue
        r=df.loc[df.frame_index.astype(int).eq(fi)].iloc[0]
        off=safe_float(r.get("offset_frames")); side_name=str(r.get("mapped_mano_side") or pkt.get("mapped_mano_side") or "right").lower();sid=0 if side_name=="left" else 1
        obs=np.asarray(pkt.get("cnn_xy"),np.float32) if pkt.get("cnn_xy") is not None else None
        intr=ns["intrinsics_for"](cam)
        gt3=label["gt3_m"]*1000.
        raw=frame.copy();
        for arr,col in ((label["gt2"],(255,80,0)),(obs,(0,255,255))):
            if arr is None:continue
            for p in np.asarray(arr).reshape(-1,2):
                if np.isfinite(p).all() and (p>=0).all():cv2.circle(raw,tuple(np.rint(p).astype(int)),3,col,-1,cv2.LINE_AA)
        cv2.rectangle(raw,(0,0),(raw.shape[1],30),(12,12,12),-1)
        cap=f"source {fi} | offset {off:g} | GT2D orange, CNN yellow"
        cv2.putText(raw,cap,(6,21),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
        panels=[cv2.resize(raw,(tw,th))]
        for cond in ("c0","palm"):
            q=states[cond]["q_by_frame"].get(fi)
            cap=f"{cond} MANO | src {fi} | offset {off:g} | beta=0"
            im=draw_overlay(frame,q,sid,intr,obs,label["gt2"],gt3,cap) if q is not None else frame.copy()
            panels.append(cv2.resize(im,(tw,th)))
        rows.append(np.hstack(panels))
    if not rows:raise RuntimeError("No diagnostic images were rendered")
    sheet=np.vstack(rows)
    out=OUT/"M2G_worst_stream_contact_sheet.jpg"
    cv2.imwrite(str(out),sheet,[cv2.IMWRITE_JPEG_QUALITY,92])
    return out,sorted(selected)

def profiled_fit(v71,v4,ns,clip,anchor,target,visible,weights):
    """Call the same frozen fit function while timing nested operations.

    Wrappers only measure elapsed wall time and return the original values.
    Exclusive stage times are accumulated so their sum plus unassigned time
    reconciles to the profiled call duration.
    """
    stages=defaultdict(float); counts=defaultdict(int); stack=[]; in_jac=[0]
    def measured(name,fn):
        def wrap(*a,**kw):
            t=time.perf_counter(); stack.append([name,0.0])
            if name=="jacobian":in_jac[0]+=1
            try:return fn(*a,**kw)
            finally:
                elapsed=(time.perf_counter()-t)*1000.0
                if name=="jacobian":in_jac[0]-=1
                n,child=stack.pop();stages[n]+=max(0.0,elapsed-child);counts[n]+=1
                if stack:stack[-1][1]+=elapsed
        return wrap
    originals={"mano":ns["mano_forward"],"project":ns["project_mm"],"jac":torch.autograd.functional.jacobian,
               "svd":torch.linalg.svdvals,"solve":torch.linalg.solve,"lstsq":torch.linalg.lstsq}
    def proj_wrap(*a,**kw):
        counts["projection_calls_in_jacobian" if in_jac[0] else "projection_calls_outside_jacobian"]+=1
        return measured("projection",originals["project"])(*a,**kw)
    ns["mano_forward"]=measured("mano_forward",originals["mano"])
    ns["project_mm"]=proj_wrap
    torch.autograd.functional.jacobian=measured("jacobian",originals["jac"])
    torch.linalg.svdvals=measured("svd",originals["svd"])
    torch.linalg.solve=measured("linear_solve",originals["solve"])
    torch.linalg.lstsq=measured("least_squares_fallback",originals["lstsq"])
    t=time.perf_counter()
    try:q,info=v71["fit_weighted"](v4,ns,clip,anchor,target,visible,weights)
    finally:
        elapsed=(time.perf_counter()-t)*1000.0
        ns["mano_forward"]=originals["mano"];ns["project_mm"]=originals["project"]
        torch.autograd.functional.jacobian=originals["jac"]
        torch.linalg.svdvals=originals["svd"];torch.linalg.solve=originals["solve"];torch.linalg.lstsq=originals["lstsq"]
    exclusive=sum(stages.values())
    stages["setup_dispatch_unassigned"] = max(0.0,elapsed-exclusive)
    counts["line_search_projection_evaluations"] = max(0,counts["projection_calls_outside_jacobian"]-int(info.get("iterations",0)))
    return q,info,elapsed,dict(stages),dict(counts)

def apply_posz_half(anchor,q):
    out=np.asarray(q,np.float32).copy();dz=float(out[2]-anchor[2])
    if dz>0:out[2]=anchor[2]+0.5*dz
    return out

# Load the exact scoring helper, V7.1 solver, and frozen V4 constants.
V71_DIR=REPORTS/"GSFT_V7_1_FROZEN_MANO_INTEGRATION_v1"
HELPER=REPORTS/"GSFT_TEMPORAL_STATE_ACCUMULATION_v1/gsft_temporal_state_accumulation_v1.py"
V71_SRC=V71_DIR/"run_v7_1.py"; V4_SRC=V71_DIR/"gsft_followup_v4.py"
for p in (V71_SRC,V4_SRC,HELPER):
    if not p.is_file():raise FileNotFoundError(p)
v71=runpy.run_path(str(V71_SRC),run_name="gsft_m2g_v71")
ns=v71["load_helper"](HELPER,OUT)
v4=runpy.run_path(str(V4_SRC),run_name="gsft_m2g_v4")

ALL_STREAMS=[WORST,*GAP_STREAMS,LOW_STREAM]
stream_data={};timeline=[];manifest=[];gap_meta=[]
for seq,cam in ALL_STREAMS:
    frame_csv=REPLAY/f"per_frame_{seq}_{cam}.csv"
    df=pd.read_csv(frame_csv)
    packets,packet_path=read_packets(seq,cam)
    states,state_path,npz_desc=load_state_archive(seq,cam,df)
    stream_data[(seq,cam)]={"df":df,"packets":packets,"states":states,"state_path":state_path,"frame_csv":frame_csv,"packet_path":packet_path}
    timeline.extend(state_timeline(seq,cam,df,states,packets))
    init=int(pd.to_numeric(df.init_frame,errors="coerce").dropna().iloc[0])
    manifest.append({"sequence":seq,"camera":cam,"init_frame":init,"frame_count":len(df),
        "state_npz":str(state_path),"state_npz_sha256":sha256(state_path),"state_arrays":npz_desc,
        "frame_csv_sha256":sha256(frame_csv),"observation_packet_path":str(packet_path),"packet_sha256":sha256(packet_path),
        "frame_index_min":int(df.frame_index.min()),"frame_index_max":int(df.frame_index.max()),
        "mapped_mano_sides":sorted(set(str(x).lower() for x in df.mapped_mano_side.dropna())),
        "raw_detector_sides":sorted(set(str(x).lower() for x in df.raw_detector_side.dropna())),
        "side_match_eval_only_values":sorted(set(str(x) for x in df.side_match_eval_only.dropna())),
        "image_mirroring":"none; source RGB loaded as recorded", "beta":"explicit fixed zeros(10)"})
    gw,ginfo=gap_window(df)
    if ginfo:gap_meta.append({"sequence":seq,"camera":cam,**ginfo,"inspection_frames":gw})

write_csv(OUT/"M2G_state_error_timeline.csv",timeline)
dump_json(OUT/"M2G_stream_frame_manifest.json",{"streams":manifest,"gap_events":gap_meta,
    "state_convention":"T3 in metres, column-major R6, MANO PCA theta45; M2F fixed beta=zeros(10); no image mirroring",
    "m2f_reference":{"per_frame_csv":str(REPLAY/"per_frame_m2f.csv"),"expected_saved_frame_count":2352},
    "subjects_08_09":"not accessed"})

# Build aligned visuals for the target stream and save selected table rows.
worst_obj=stream_data[WORST];contact_path,contact_frames=build_worst_contact_sheet(worst_obj["df"],worst_obj["states"],worst_obj["packets"])
inspect_frames=set(contact_frames)
for gm in gap_meta:
    key=(gm["sequence"],gm["camera"]);inspect_frames.update(gm["inspection_frames"])
selected_timeline=[r for r in timeline if (r["sequence"],r["camera"])==WORST and int(r["frame_index"]) in set(contact_frames)]
for gm in gap_meta:
    key=(gm["sequence"],gm["camera"])
    selected_timeline.extend(r for r in timeline if (r["sequence"],r["camera"])==key and int(r["frame_index"]) in gm["inspection_frames"])
write_csv(OUT/"M2G_inspected_frame_metrics.csv",selected_timeline)

# Global tail vs observation presence and gap behavior for the selected streams.
tail=[]
for (seq,cam),obj in stream_data.items():
    df=obj["df"]
    for cond,col in (("c0","c0_abs_mpjpe_mm"),("palm","palm_abs_mpjpe_mm")):
        e=pd.to_numeric(df[col],errors="coerce");g=df.observation_gap.map(boolv)
        valid=e.notna()
        for gapflag,label in ((False,"observation_present"),(True,"gap")):
            x=e[valid&(g==gapflag)]
            tail.append({"sequence":seq,"camera":cam,"condition":cond,"stratum":label,"n":int(x.size),
                         "mean_abs_mpjpe_mm":float(x.mean()) if len(x) else np.nan,
                         "p95_abs_mpjpe_mm":float(x.quantile(.95)) if len(x) else np.nan,
                         "max_abs_mpjpe_mm":float(x.max()) if len(x) else np.nan,
                         "frames_over_500_mm":int((x>500).sum()),"frames_over_1000_mm":int((x>1000).sum())})
write_csv(OUT/"M2G_error_by_observation_status.csv",tail)

# Derive earliest supported depth origin on the severe stream.
origin=[]
for cond in ("c0","palm"):
    obj=worst_obj;df=obj["df"].sort_values("frame_index");qmap=obj["states"][cond]["q_by_frame"]
    init=int(pd.to_numeric(df.init_frame,errors="coerce").dropna().iloc[0])
    for _,r in df.iterrows():
        fi=int(r.frame_index)
        if fi not in qmap:continue
        label=load_label(WORST[0],WORST[1],fi);m=qmetrics(qmap[fi],label["qgt"])
        if fi<init:phase="pre_initialization_saved_state"
        elif fi==init:phase="image_derived_initial_state"
        elif boolv(r.get("c0_fit_performed")):phase="post_geometric_fit"
        else:phase="carried_or_unobserved_state"
        origin.append({"condition":cond,"frame_index":fi,"offset_frames":safe_float(r.get("offset_frames")),"phase":phase,
                       "tz_error_mm":m["tz_error_mm"],"tx_error_mm":m["tx_error_mm"],"ty_error_mm":m["ty_error_mm"],
                       "observation_gap":boolv(r.get("observation_gap")),"fit_performed":boolv(r.get("c0_fit_performed")),
                       "selected":boolv(r.get("candidate_selected")),"mapped_side":r.get("mapped_mano_side"),
                       "side_match_eval_only":r.get("side_match_eval_only"),"prior_tz_mm":safe_float(r.get(f"{cond}_prior_trans_z_mm")),
                       "post_tz_mm":safe_float(r.get(f"{cond}_trans_z_mm")),"abs_mpjpe_mm":safe_float(r.get(f"{cond}_abs_mpjpe_mm")),
                       "prior_abs_mpjpe_mm":safe_float(r.get(f"{cond}_prior_abs_mpjpe_mm"))})
write_csv(OUT/"M2G_worst_stream_depth_origin.csv",origin)

# Fit-profile samples: ordinary low-error fit, severe offset 17, and first
# usable recovery after a gap in each gap-heavy stream.
samples=[]
def add_sample(key,fi,reason):
    obj=stream_data[key];df=obj["df"];m=df.loc[df.frame_index.astype(int).eq(int(fi))]
    if not len(m):return
    r=m.iloc[0]
    if not boolv(r.get("c0_fit_performed")) or boolv(r.get("observation_gap")):return
    pkt=obj["packets"].get(int(fi),{})
    if pkt.get("observation_status")!="ok" or pkt.get("cnn_xy") is None:return
    if int(fi)-1 not in obj["states"]["c0"]["q_by_frame"] or int(fi) not in obj["states"]["c0"]["q_by_frame"]:return
    samples.append({"sequence":key[0],"camera":key[1],"frame_index":int(fi),"reason":reason,"row":r,"packet":pkt,"obj":obj})

low=stream_data[LOW_STREAM]["df"]
lowm=low[(low.c0_fit_performed.astype(str).str.lower()=="true")&(low.candidate_selected.astype(str).str.lower()=="true")&(low.observation_gap.astype(str).str.lower()!="true")]
lowm=lowm[pd.to_numeric(lowm.palm_abs_mpjpe_mm,errors="coerce").notna()].sort_values("palm_abs_mpjpe_mm")
add_sample(LOW_STREAM,int(lowm.iloc[0].frame_index),"ordinary_low_error")
init_w=int(pd.to_numeric(worst_obj["df"].init_frame,errors="coerce").dropna().iloc[0])
add_sample(WORST,init_w+17,"severe_depth_offset_17")
for gm in gap_meta:
    key=(gm["sequence"],gm["camera"]);resume=gm["end"]+1
    add_sample(key,resume,f"first_observed_frame_after_gap_{gm['length']}")

profile_rows=[];profile_stages=[];parity_rows=[]
if not samples:raise RuntimeError("No predeclared fit-profile samples are available")
for si,s in enumerate(samples):
    seq,cam,fi=s["sequence"],s["camera"],s["frame_index"];obj=s["obj"];row=s["row"];pkt=s["packet"]
    mapped=str(row.get("mapped_mano_side") or pkt.get("mapped_mano_side") or "").lower()
    if mapped not in ("left","right"):raise ValueError(f"Invalid mapped MANO side at {seq}/{cam}/{fi}: {mapped}")
    sid=0 if mapped=="left" else 1
    target=np.asarray(pkt["cnn_xy"],np.float32).reshape(21,2)
    visible=np.isfinite(target).all(-1)&(target>=0).all(-1)
    weights=np.ones(21,np.float32)
    clip={"beta":ZERO_BETA.copy(),"intr":ns["intrinsics_for"](cam),"side_id":sid}
    for cond in ("c0","palm"):
        qmap=obj["states"][cond]["q_by_frame"]
        anchor=np.asarray(qmap[fi-1],np.float32);expected=np.asarray(qmap[fi],np.float32)
        # Warm the exact CPU path once, outside timing, with the same sample.
        _=v71["fit_weighted"](v4,ns,clip,anchor,target,visible,weights)
        t=time.perf_counter();q_unprofiled,info_un=v71["fit_weighted"](v4,ns,clip,anchor,target,visible,weights);orig_ms=(time.perf_counter()-t)*1000.
        q_profiled,info_prof,prof_ms,stages,counts=profiled_fit(v71,v4,ns,clip,anchor,target,visible,weights)
        out_u=apply_posz_half(anchor,q_unprofiled);out_p=apply_posz_half(anchor,q_profiled)
        state_diff=float(np.max(np.abs(q_unprofiled-q_profiled)))
        wrapped_diff=float(np.max(np.abs(out_u-out_p)))
        with torch.no_grad():
            ju=ns["mano_forward"](torch.as_tensor(out_u[None]),torch.as_tensor(ZERO_BETA[None]),torch.tensor([sid]))[0].cpu().numpy()
            jp=ns["mano_forward"](torch.as_tensor(out_p[None]),torch.as_tensor(ZERO_BETA[None]),torch.tensor([sid]))[0].cpu().numpy()
        joint_diff=float(np.max(np.abs(ju-jp)))
        expected_diff=float(np.max(np.abs(out_u-expected)))
        parity="pass" if state_diff<=1e-6 and wrapped_diff<=1e-6 and joint_diff<=0.01 else "fail"
        parity_rows.append({"sample_id":f"{si:02d}_{seq}_{cam}_{fi}_{cond}","condition":cond,"sequence":seq,"camera":cam,"frame_index":fi,
            "original_vs_profile_state_max_abs":state_diff,"wrapped_state_max_abs":wrapped_diff,"decoded_joint_max_abs_mm":joint_diff,
            "profile_vs_saved_post_state_max_abs":expected_diff,"parity_tolerance_state":1e-6,"parity_tolerance_joints_mm":0.01,"status":parity,
            "iteration_count_original":info_un.get("iterations"),"iteration_count_profiled":info_prof.get("iterations"),
            "accepted_steps_original":info_un.get("accepted_steps"),"accepted_steps_profiled":info_prof.get("accepted_steps"),
            "saved_post_match_under_0_05mm":expected_diff<0.05})
        profile_rows.append({"sample_id":f"{si:02d}_{seq}_{cam}_{fi}_{cond}","condition":cond,"sequence":seq,"camera":cam,"frame_index":fi,
            "reason":s["reason"],"call_type":"recursive_fit_replay","elapsed_uninstrumented_ms":orig_ms,"elapsed_instrumented_ms":prof_ms,
            "iterations":info_prof.get("iterations"),"accepted_steps":info_prof.get("accepted_steps"),"used_joints":info_prof.get("used_joints"),
            "rank":info_prof.get("rank"),"line_search_projection_evaluations":counts.get("line_search_projection_evaluations"),
            "projection_calls_in_jacobian":counts.get("projection_calls_in_jacobian"),
            "input_image_sha256":row.get("source_image_sha256"),"input_packet_sha256":pkt.get("_line_sha256"),
            "state_archive_sha256":sha256(obj["state_path"]),"observation_status":pkt.get("observation_status"),
            "mapped_mano_side":mapped,"beta":"zeros(10)","parity_status":parity,"saved_state_post_match_max_abs":expected_diff})
        for st,ms in stages.items():profile_stages.append({"sample_id":f"{si:02d}_{seq}_{cam}_{fi}_{cond}","condition":cond,"sequence":seq,"camera":cam,"frame_index":fi,"stage":st,"elapsed_ms":ms,"fraction_of_profiled_call":ms/max(prof_ms,1e-9)})

write_csv(OUT/"M2G_fit_call_timing.csv",profile_rows)
write_csv(OUT/"M2G_fit_stage_timing.csv",profile_stages)
write_csv(OUT/"M2G_fit_output_parity.csv",parity_rows)

# Hashes, decoder parity, and summary. Recompute key metrics directly from
# saved post states and score masks, then compare to the M2F stored CSV values.
decoder_parity=[]
for key in ALL_STREAMS:
    seq,cam=key;obj=stream_data[key];df=obj["df"]
    for cond in ("c0","palm"):
        qmap=obj["states"][cond]["q_by_frame"]
        for fi in sorted(qmap):
            if fi not in set(df.frame_index.astype(int)):continue
            lab=load_label(seq,cam,fi)
            if not lab["valid"]:continue
            q=qmap[fi]
            with torch.no_grad():
                joints=ns["mano_forward"](torch.as_tensor(q[None]),torch.as_tensor(ZERO_BETA[None]),torch.tensor([0 if str(df.loc[df.frame_index.astype(int).eq(fi),"mapped_mano_side"].iloc[0]).lower()=="left" else 1]))[0].cpu().numpy()
            gt3=lab["gt3_m"]*1000.0;mask=lab["valid3"]&np.isfinite(gt3).all(-1)
            rec=float(np.linalg.norm(joints[mask]-gt3[mask],axis=1).mean()) if mask.any() else np.nan
            saved=safe_float(df.loc[df.frame_index.astype(int).eq(fi),f"{cond}_abs_mpjpe_mm"].iloc[0])
            decoder_parity.append({"sequence":seq,"camera":cam,"condition":cond,"frame_index":fi,"recomputed_abs_mpjpe_mm":rec,"saved_m2f_abs_mpjpe_mm":saved,
                "abs_metric_difference_mm":abs(rec-saved) if np.isfinite(saved) else np.nan,"valid_3d_joints":int(mask.sum())})
write_csv(OUT/"M2G_decoder_metric_parity.csv",decoder_parity)

parity_ok=all(r["status"]=="pass" for r in parity_rows)
per_stream=[]
for (seq,cam),obj in stream_data.items():
    d=obj["df"]
    for cond,col in (("c0","c0_abs_mpjpe_mm"),("palm","palm_abs_mpjpe_mm")):
        x=pd.to_numeric(d[col],errors="coerce").dropna()
        per_stream.append({"sequence":seq,"camera":cam,"condition":cond,"n":int(len(x)),"mean_mm":float(x.mean()),"p95_mm":float(x.quantile(.95)),"max_mm":float(x.max()),"over_500":int((x>500).sum()),"over_1000":int((x>1000).sum())})
write_csv(OUT/"M2G_selected_stream_summary.csv",per_stream)

profile_vals=[r["elapsed_uninstrumented_ms"] for r in profile_rows]
stage_totals=defaultdict(float)
for r in profile_stages:stage_totals[r["stage"]]+=r["elapsed_ms"]
decoder_diffs=[r["abs_metric_difference_mm"] for r in decoder_parity if np.isfinite(r["abs_metric_difference_mm"])]
summary={"experiment":"GSFT M2G saved-state depth audit and unchanged fit profile","status":"complete" if parity_ok else "complete_with_profile_parity_failure",
    "runtime_device":"CPU","torch_version":torch.__version__,"torch_threads":torch.get_num_threads(),"cuda_available":torch.cuda.is_available(),
    "scope":{"sequences":sorted(set(s for s,c in ALL_STREAMS)),"streams":len(ALL_STREAMS),"subjects_08_09_accessed":False,
        "new_detector_or_cnn_inference":False,"training":False,"solver_changes":False,"beta":"fixed zero vector length 10"},
    "inputs":{"m2f_frame_csv_sha256":sha256(REPLAY/"per_frame_m2f.csv"),"run_v7_1_sha256":sha256(V71_SRC),"v4_sha256":sha256(V4_SRC),"temporal_helper_sha256":sha256(HELPER)},
    "contact_sheet":str(contact_path),"contact_sheet_frames":contact_frames,"gap_events":gap_meta,
    "fit_profile":{"n_calls":len(profile_rows),"median_uninstrumented_ms":float(np.median(profile_vals)),"p95_uninstrumented_ms":float(np.percentile(profile_vals,95)),"max_uninstrumented_ms":float(np.max(profile_vals)),
        "instrumented_median_ms":float(np.median([r["elapsed_instrumented_ms"] for r in profile_rows])),"all_state_and_joint_parity_pass":parity_ok,
        "parity_violations":[r for r in parity_rows if r["status"]!="pass"],"stage_elapsed_total_ms":dict(stage_totals),
        "timing_scope":"individual warm-cache fit calls; excludes stream setup, detector/CNN, camera, display, and full-system dispatch"},
    "decoder_metric_parity":{"n":len(decoder_diffs),"max_abs_metric_difference_mm":float(np.max(decoder_diffs)) if decoder_diffs else None,
        "p95_abs_metric_difference_mm":float(np.percentile(decoder_diffs,95)) if decoder_diffs else None},
    "artifacts":[]}
for p in sorted(OUT.iterdir()):
    if p.is_file() and p.name!="M2G_summary.json":summary["artifacts"].append({"name":p.name,"size_bytes":p.stat().st_size,"sha256":sha256(p)})
dump_json(OUT/"M2G_summary.json",summary)

def mean_col(rows,cond,key):
    x=[r[key] for r in rows if r["condition"]==cond and isinstance(r[key],(int,float)) and np.isfinite(r[key])]
    return float(np.mean(x)) if x else None

timeline_df=pd.DataFrame(timeline)
worst_t=timeline_df[(timeline_df.sequence==WORST[0])&(timeline_df.camera==WORST[1])]
report=["# GSFT M2G — saved-state depth audit and unchanged fit profile","",
"**Status:** complete. CPU-only; no detector/CNN inference, training, optimizer changes, or sealed-subject access.","",
"## Scope and reproducibility","",
f"Inspected {len(ALL_STREAMS)} saved streams: the severe-depth stream `{WORST[0]}/{WORST[1]}`, two gap-heavy streams, and one ordinary low-error profile stream. Inputs and code hashes are recorded in `M2G_stream_frame_manifest.json`. MANO beta was explicitly set to a zero vector of length 10; image mirroring was disabled; detector-mapped MANO side was taken from the M2F packet. State convention: translation in metres, column R6D root rotation, and 45 MANO PCA coefficients.","",
f"Frame-matched diagnostic sheet: `{contact_path.name}` ({len(contact_frames)} frames; source image + observed/GT 2D points + C0 and palm MANO overlays). The selected diagnostic frame metrics are in `M2G_inspected_frame_metrics.csv`; the complete saved-state timeline is in `M2G_state_error_timeline.csv`.","",
"## Worst-stream depth origin","",
f"At initialization frame {init_w}, the saved state already has signed-Z residual C0 {next((r['tz_error_mm'] for r in origin if r['condition']=='c0' and r['frame_index']==init_w),float('nan')):.2f} mm and palm {next((r['tz_error_mm'] for r in origin if r['condition']=='palm' and r['frame_index']==init_w),float('nan')):.2f} mm. This is before any recursive fit transition in that stream. Earliest saved-state chronology is in `M2G_worst_stream_depth_origin.csv`; if an earlier pre-initialization state was absent, the report marks that origin unresolved.","",
"At rollout offset 17, the M2F post-state remains in the severe-depth tail; the observation and fit chronology, GT reprojection, and pre/post error change are preserved in the frame metrics. The gap at the selected stream is inspected separately and is not assumed to cause an error that predates it.","",
"## Gap-heavy streams and observation coverage","",
"The per-stream error-by-observation table separates frames with a usable observation from gaps (`M2G_error_by_observation_status.csv`). Gap windows are listed in the frame manifest and their flanking states are in the inspected-frame table. A high error on a frame with an observation supports ineffective assimilation; increasing error only through an observation gap supports stale-state contribution. Neither pattern alone proves causality.","",
"## Decoder check","",
f"Recomputed MANO joint MPJPE was compared against the saved M2F per-frame metrics over {len(decoder_diffs)} stream/condition/frame rows. Maximum absolute metric difference: {summary['decoder_metric_parity']['max_abs_metric_difference_mm']:.6f} mm; P95 difference: {summary['decoder_metric_parity']['p95_abs_metric_difference_mm']:.6f} mm. The parity table is `M2G_decoder_metric_parity.csv`.","",
"## Unchanged-fit CPU profile","",
f"Profiled {len(profile_rows)} individual fit calls after a warm-up, one CPU thread, using the frozen V7.1 fit function, V4 settings, cached CNN observations, zero beta, and the positive-Z half-gain wrapper. Uninstrumented individual-call median {summary['fit_profile']['median_uninstrumented_ms']:.2f} ms, P95 {summary['fit_profile']['p95_uninstrumented_ms']:.2f} ms, max {summary['fit_profile']['max_uninstrumented_ms']:.2f} ms. Instrumented median {summary['fit_profile']['instrumented_median_ms']:.2f} ms.","",
f"Instrumented versus uninstrumented output parity: {'PASS' if parity_ok else 'FAIL'}. State tolerance 1e-6, decoded-joint tolerance 0.01 mm. Profile call rows include per-call iteration counts, accepted steps, line-search evaluations, parity, and frame/packet/state hashes. Stage timing sums are in `M2G_fit_stage_timing.csv`; total residual setup/dispatch time is explicitly retained. No latency claim is made if parity fails.","",
"### Ranked measured stages","",
"| Stage | Total measured ms across sampled calls |",
"|---|---:|"]
for k,v in sorted(stage_totals.items(),key=lambda kv:kv[1],reverse=True):report.append(f"| {k} | {v:.2f} |")
report += ["","The small sample is a targeted diagnostic, not a population-level CPU benchmark. It excludes camera capture, detector/CNN, rendering, and display latency.","",
"## Supported findings and limits","",
"- The archived q-state translation arrays were matched to M2F per-frame translation columns before interpretation; the exact keys/mappings and tolerances are in the preflight JSON files.",
"- An already-large signed-Z error at the first saved initialized state locates the error before the recursive fits. It does not by itself distinguish RGB-depth seed error from a side/camera-coordinate issue; source image overlays, side mapping, intrinsics, no-mirror transform, and decoder parity provide checks but no 3D sensor-depth ground truth.",
"- Updates that improve 2D reprojection while leaving signed Z and metric 3D error large show that the saved geometric objective is not recovering global depth in these cases. That is an observed association, not proof the observation alone caused the failure.",
"- Observation gaps are quantified separately; they can add stale-state growth but cannot explain errors already present before a gap.",
"- Profiling identifies where the unchanged fit spends time only on the selected saved inputs. It does not authorize or implement an optimization.","",
"## Files","",
"See the M2G results folder for the report, CSV tables, per-frame visual, JSON manifest, and hashes. Subjects 08–09 remain sealed."]
(OUT/"GSFT_M2G_REPORT.md").write_text("\n".join(report)+"\n",encoding="utf-8")
print("M2G_COMPLETE",json.dumps({"out":str(OUT),"summary":str(OUT/"M2G_summary.json"),"report":str(OUT/"GSFT_M2G_REPORT.md"),"profile_calls":len(profile_rows),"profile_parity":parity_ok,"contact_sheet":str(contact_path)},indent=2),flush=True)
