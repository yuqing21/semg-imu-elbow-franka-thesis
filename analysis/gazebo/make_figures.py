"""Render thesis figures from the packaged CSV files."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from package_data import ROOT, read_json


OUT=ROOT/"04_ANALYSIS/figures"
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.grid":True,"grid.alpha":.2,"svg.fonttype":"path"})


def read(subdirectory,name):
    path=ROOT/"04_ANALYSIS"/subdirectory/f"{name}.csv"
    with path.open(encoding="utf-8-sig",newline="") as file:
        return list(csv.DictReader(file))


def values(rows,key):
    return np.asarray([float(row[key]) if row[key] else np.nan for row in rows])


def save(figure,stem):
    figure.savefig(OUT/f"{stem}.png",dpi=240,bbox_inches="tight",facecolor="white")
    figure.savefig(OUT/f"{stem}.svg",bbox_inches="tight",facecolor="white")
    plt.close(figure)


def planar():
    configurations=read_json(ROOT/"source_index.json")
    figure,axes=plt.subplots(3,1,figsize=(10,8.0),layout="constrained")
    label={"A01":"Isolated elbow flexion",
           "A02":"Combined shoulder–elbow flexion",
           "A03":"Elbow flexion with the shoulder elevated"}
    for action,axis in zip(label,axes):
        rows=read("paired_samples",action)
        cam=read("camera_samples",action)
        start,end=(configurations[action][key] for key in ("selected_start_s","selected_end_s"))
        axis.axvspan(start,end,color="#e8c068",alpha=.22,label="Selected demonstration")
        axis.plot(values(cam,"formal_s"),values(cam,"elbow_start_relative_deg"),
                  color="#596d80",lw=1.3,label="RGB-D elbow, start-relative")
        axis.plot(values(rows,"formal_s"),values(rows,"mapped_elbow_deg"),
                  color="#b15c50",lw=1.25,ls="--",label="Wearable-derived elbow target")
        axis.plot(values(rows,"formal_s"),values(rows,"gz_elbow_deg"),
                  color="#174d7d",lw=1.5,label="Gazebo elbow feedback")
        axis.set_title(f"{action} · {label[action]}",loc="left",fontweight="bold")
        axis.set(xlabel="Time from formal recording start (s)",ylabel="Elbow angle (°)",
                 xlim=(0,configurations[action]["formal_end"]-configurations[action]["formal_start"]))
    handles,labels=axes[0].get_legend_handles_labels()
    figure.legend(handles,labels,frameon=False,ncol=2,loc="outside upper center",fontsize=9)
    save(figure,"A01_A03_elbow_tracking")


def circular_diagnostic():
    rows=read("paired_samples","A04")
    cam=read("camera_samples","A04")
    fig,axes=plt.subplots(2,1,figsize=(9,6.6),sharex=True,layout="constrained")
    t=values(rows,"formal_s")
    tc=values(cam,"formal_s")
    axes[0].plot(tc,values(cam,"shoulder_raw_deg"),color="#43716c",label="RGB-D shoulder, RAW")
    axes[0].plot(t,values(rows,"gz_shoulder_deg"),color="#174d7d",label="Gazebo shoulder feedback")
    axes[0].set(ylabel="Elevation (°)",title="A04 · Shoulder elevation and azimuth during circumduction")
    axes[0].legend(frameon=False,loc="upper right",fontsize=9)
    cam_h=values(cam,"camera_heading_deg")
    cam_h[values(cam,"shoulder_raw_deg")<30]=np.nan
    axes[1].plot(tc,cam_h,color="#43716c",label="RGB-D azimuth (camera frame)")
    axes[1].plot(t,values(rows,"imu_heading_deg"),color="#9b5c43",ls="--",label="IMU azimuth (IMU frame)")
    axes[1].plot(t,values(rows,"gz_j1_deg"),color="#174d7d",lw=2,label="Gazebo J1 feedback")
    for axis in axes:
        for center in (5.75,7.25):
            axis.axvspan(center-.25,center+.25,color="#e8c068",alpha=.25)
    axes[1].set(xlim=(0,16),xlabel="Time from formal recording start (s)",ylabel="Azimuth / joint angle (°)")
    axes[1].legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,fontsize=8.5)
    fig.supxlabel("Azimuth traces use separate frames of reference. Compare changes within each trace.",fontsize=9)
    save(fig,"A04_planar_mapping_direction")


if __name__=="__main__":
    planar()
    circular_diagnostic()
