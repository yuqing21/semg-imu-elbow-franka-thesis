"""Recreate the published package tables from original camera and Gazebo logs."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

from package_data import ROOT, actual_angles, difference, nearest, number, read_camera, read_feedback, read_json


CAMERA_TOLERANCE = .075
REFERENCES = ("raw","start_relative","guide_zero","guide_scaled")
JOINTS = ("shoulder","elbow")


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fields)
        writer.writeheader()
        writer.writerows([{key:round(v,6) if isinstance(v,float) else v for key,v in row.items()} for row in rows])


def summarize(metric, values):
    if not values:
        return None
    n=len(values)
    return dict(metric=metric,paired_n=n,bias_deg=sum(values)/n,
                mae_deg=sum(abs(v) for v in values)/n,
                rmse_deg=math.sqrt(sum(v*v for v in values)/n))


def synchronized(root, setup):
    cameras=read_camera(root,setup)
    camera_times=[r["t"] for r in cameras]
    paired=[]
    for feedback in read_feedback(root,setup):
        t=feedback["received_monotonic_s"]
        j1,gz_shoulder,gz_elbow=actual_angles(feedback)
        packet=feedback["input"]
        dir_imu=packet.get("imu_upper_arm_xyz")
        dt=t-setup["formal_start"]
        sample=cameras[nearest(camera_times,t)]
        camera_ok=abs(sample["t"]-t)<=CAMERA_TOLERANCE and sample["valid"]
        row=dict(formal_s=dt,inside_selected_clip=int(setup["selected_start_s"]<=dt<setup["selected_end_s"])
                 if setup.get("selected_start_s") is not None else "",
                 feedback_host_s=t,camera_host_s=sample["t"],camera_frame=sample["frame"],
                 camera_delta_ms=(sample["t"]-t)*1000,camera_valid=int(camera_ok),camera_quality=sample["quality"],
                 gz_j1_deg=j1,gz_shoulder_deg=gz_shoulder,gz_elbow_deg=gz_elbow,
                 mapped_shoulder_deg=number(packet.get("mapping_shoulder_deg")),
                 mapped_elbow_deg=number(packet.get("mapping_elbow_deg")),
                 model_elbow_raw_deg=number(packet.get("model_elbow_deg")),
                 model_shoulder_imu_deg=number(packet.get("raw_shoulder_deg")),
                 model_elbow_zero_deg=number(packet.get("mapping_zero_model_deg")),
                 model_host_s=number(packet.get("timestamp_s")),
                 input_age_ms=feedback["source_age_s"]*1000 if feedback.get("source_age_s") is not None else None,
                 imu_heading_deg=math.degrees(math.atan2(dir_imu[0],dir_imu[1])) if dir_imu else None,
                 target_gz_shoulder_deg=90-math.degrees(feedback["target_positions"][1]),
                 target_gz_elbow_deg=math.degrees(feedback["target_positions"][3]))
        for joint in JOINTS:
            for reference in REFERENCES:
                key=f"{joint}_{reference}"
                row[f"camera_{key}_deg"]=sample.get(key) if camera_ok else None
        row["camera_heading_deg"]=sample.get("heading") if camera_ok else None
        model_time=row["model_host_s"]
        model_camera=None if model_time is None else cameras[nearest(camera_times,model_time)]
        row["camera_elbow_raw_at_model_time_deg"]=(
            model_camera["elbow_raw"] if model_camera is not None and model_camera["valid"]
            and abs(model_camera["t"]-model_time)<=CAMERA_TOLERANCE else None)
        paired.append(row)
    start,end=setup["formal_start"],setup["formal_end"]
    formal_camera=[row for row in cameras if start<=row["t"]<end]
    return paired,formal_camera


def residuals(action, selection, rows):
    groups=defaultdict(list)
    for row in rows:
        for joint in JOINTS:
            gz=row[f"gz_{joint}_deg"]
            groups[(joint,"Gazebo minus live mapped input")].append(
                difference(gz,row[f"mapped_{joint}_deg"]))
            groups[(joint,"Gazebo minus bridge trajectory target")].append(
                difference(gz,row[f"target_gz_{joint}_deg"]))
            for ref in REFERENCES:
                camera=row[f"camera_{joint}_{ref}_deg"]
                groups[(joint,f"Gazebo minus camera {ref}")].append(difference(gz,camera))
                if ref=="start_relative":
                    groups[(joint,"Mapped input minus camera start_relative")].append(
                        difference(row[f"mapped_{joint}_deg"],camera))
        groups[("elbow","Raw model minus raw camera at model acquisition time")].append(
            difference(row["model_elbow_raw_deg"],row["camera_elbow_raw_at_model_time_deg"]))
    result=[]
    for (joint,metric), values in groups.items():
        stats=summarize(metric,[value for value in values if value is not None])
        if stats is not None:
            result.append(dict(run=action,interval=selection,joint=joint,eligible_feedback_n=len(rows),**stats))
    return result


def supplemental(root):
    for label,run in (("EarlierOneClick","20261125_041624_rz7XPC"),("ReseatedSEMG","20261125_042706_0WfXsX")):
        folder=Path("03_ORIGINAL_DATA/02_OTHER_RUNS")/run
        session=read_json(root/folder/"session.json")
        phases={e["phase"]:e["host_monotonic_s"] for e in session["events"] if e["event"]=="phase"}
        for action, end in (("2","return_before_3"),("3","done")):
            phase="record_"+action
            yield f"{label}_A0{action}",dict(run_id=run,mode="shoulder_elbow",phase_name=phase,
                formal_start=phases[phase],formal_end=phases[end],camera_frames=str(folder/"depth_angles.csv"),
                feedback=str(folder/"gazebo_feedback.jsonl"))


def main(root):
    out=root/"04_ANALYSIS"
    pairs=out/"paired_samples"
    pairs.mkdir(parents=True,exist_ok=True)
    items=list(read_json(root/"source_index.json").items())+list(supplemental(root))
    all_metrics=[]
    coverage=[]
    phase_metrics=[]
    audit={}
    for action,setup in items:
        rows,camera=synchronized(root,setup)
        assert rows, f"No live simulation data for {action}"
        write_csv(pairs/f"{action}.csv",rows)
        write_csv(out/"camera_samples"/f"{action}.csv",[
            {
                "formal_s": r["t"]-setup["formal_start"],"camera_host_s":r["t"],"camera_frame":r["frame"],
                "valid":int(r["valid"]),"shoulder_raw_deg":r.get("shoulder_raw"),
                "elbow_raw_deg":r.get("elbow_raw"),"camera_heading_deg":r.get("heading"),
                "elbow_start_relative_deg":r.get("elbow_start_relative"),
            } for r in camera
        ])
        matched=[r for r in rows if r["camera_valid"]]
        age=[r["input_age_ms"] for r in rows if r["input_age_ms"] is not None]
        coverage.append(dict(run=action,session=setup["run_id"],
            formal_duration_s=setup["formal_end"]-setup["formal_start"],
            live_feedback_rows=len(rows),same_time_camera_pairs=len(matched),
            camera_rows=len(camera),valid_camera_rows=sum(r["valid"] for r in camera),
            input_age_median_ms=statistics.median(age) if age else None,
            max_abs_j1_deg=max(abs(r["gz_j1_deg"]) for r in rows),
            peak_gz_shoulder_deg=max(r["gz_shoulder_deg"] for r in rows),
            peak_gz_elbow_deg=max(r["gz_elbow_deg"] for r in rows)))
        all_metrics.extend(residuals(action,"complete_formal",rows))
        selected=[r for r in rows if r["inside_selected_clip"]==1]
        if selected:
            all_metrics.extend(residuals(action,"selected_clip",selected))
        for joint in JOINTS:
            field=f"camera_{joint}_start_relative_deg"
            available=[r for r in rows if r[field] is not None]
            if len(available)<10:
                continue
            peak_cutoff=sorted(r[field] for r in available)[math.ceil(.9*len(available))-1]
            neutral=[r for r in available if abs(r[field])<=10]
            peak=[r for r in available if r[field]>=peak_cutoff]
            for phase, subset in (("near_camera_neutral",neutral),("highest_camera_10_percent",peak)):
                stat=summarize("Gazebo minus camera start_relative",[r[f"gz_{joint}_deg"]-r[field] for r in subset])
                if stat:
                    phase_metrics.append(dict(run=action,joint=joint,phase=phase,
                                              threshold_deg=10 if "neutral" in phase else peak_cutoff,**stat))
        if action=="A04":
            audit["A04_windows"]=[]
            for center in (5.75,7.25,8.75):
                near_camera=[r for r in camera if r["valid"] and abs(r["t"]-setup["formal_start"]-center)<.25]
                near_gz=[r for r in rows if abs(r["formal_s"]-center)<.25]
                audit["A04_windows"].append(dict(center_s=center,camera_n=len(near_camera),feedback_n=len(near_gz),
                    **{key:statistics.median(r[key] for r in near_camera)
                       for key in ("shoulder_raw","elbow_raw","heading")},
                    **{key:statistics.median(r[key] for r in near_gz)
                       for key in ("imu_heading_deg","model_elbow_raw_deg","model_elbow_zero_deg",
                                   "mapped_elbow_deg","gz_j1_deg","gz_elbow_deg")}))
    write_csv(out/"trial_coverage.csv",coverage)
    write_csv(out/"angle_metrics.csv",all_metrics)
    write_csv(out/"neutral_and_peak.csv",phase_metrics)
    (out/"direction_evidence.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT)
    args=parser.parse_args()
    (args.root/"04_ANALYSIS/camera_samples").mkdir(parents=True,exist_ok=True)
    main(args.root)
