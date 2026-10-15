"""Four-package pooled whole-trial dataset. Never derive inputs from depth or forearm IMU."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
R=Path(__file__).resolve().parents[1];D=R.parent/'newdata';O=R/'results/newdata_four_subjects_upper4_v1';O.mkdir(parents=True,exist_ok=True)
EMG=[f'emg_{i}' for i in [1,2,4,6]];IMU=[f'{a}_{b}_2' for a in ['acc','gyro'] for b in (['x_m_s2','y_m_s2','z_m_s2'] if a=='acc' else ['x_deg_s','y_deg_s','z_deg_s'])];FEATURES=EMG+IMU

def latest(df,cols,grid):
 d=df.groupby('timestamp_s',as_index=False)[cols].mean().sort_values('timestamp_s');t=d.timestamp_s.to_numpy();v=d[cols].to_numpy();assert len(t)
 ix=np.searchsorted(t,grid+1e-9,side='right')-1;filled=v[np.maximum(ix,0)];good=(ix>=0)&(grid-t[np.maximum(ix,0)]<=.1)&np.isfinite(filled).all(1)
 for k in range(filled.shape[1]):
  ok=np.isfinite(filled[:,k]);assert ok.any();filled[:,k]=np.interp(np.arange(len(grid)),np.flatnonzero(ok),filled[ok,k])
 return filled,good

def repaired_target(t,val,good,grid):
 good=good&np.isfinite(val).all(1);tx=t[good];v=val[good];tx,ii=np.unique(tx,return_index=True);v=v[ii]
 if len(tx)<2:return np.full((len(grid),val.shape[1]),np.nan),np.ones(len(grid),bool),len(tx),None
 y=PchipInterpolator(tx,v,axis=0)(np.clip(grid,tx[0],tx[-1]));y=gaussian_filter1d(y,2,axis=0,mode='nearest');ri=np.minimum(np.searchsorted(tx,grid),len(tx)-1);li=np.maximum(ri-1,0);bad=t[~good]
 bridge=np.searchsorted(bad,tx[ri],side='left')-np.searchsorted(bad,tx[li],side='right')>0
 repair=bridge|(tx[ri]-tx[li]>.100001)|(grid<tx[0])|(grid>tx[-1])
 return y,repair,len(tx),float(np.diff(tx).max())

def main():
 packages=sorted(p for p in D.glob('trial_*') if p.is_dir());assert len(packages)==4
 records=[];sources={};checks=[]
 for num,p in enumerate(packages,1):
  key=p.name.split('_completed')[0];subject=f'P{num:02d}_{key}';sources[subject]=p
  for line in (p/'checksums.sha256').read_text().splitlines():
   sha,name=line.split(maxsplit=1);name=name.strip().lstrip('*');q=p/name
   assert q.is_file() and hashlib.sha256(q.read_bytes()).hexdigest()==sha,(p,name)
  checks.append({'subject':subject,'package':p.name,'original_subject_id':'subject_001','identity_basis':'user states four participants; one participant per package','checksums':'passed'})
  ev=pd.read_csv(p/'events.csv');groups=pd.read_csv(p/'completed_groups.csv')
  for g in groups.itertuples():
   moves=ev[(ev.action==g.action)&(ev['set_index']==g.set_index)&(ev.phase=='move')].sort_values('timestamp_s').drop_duplicates('repetition');assert len(moves)==10
   starts=moves.timestamp_s.to_numpy();ends=np.r_[starts[1:],g.end_s]
   for i,(start,end) in enumerate(zip(starts,ends)):
    records.append({'trial_id':len(records),'subject':subject,'recording':key,'group':g.group_index,'action':g.action,'set_index':g.set_index,'repetition':int(moves.iloc[i].repetition),'start_s':float(start),'end_s':float(end),'subset':g.subset,'split':'pending'})
 table=pd.DataFrame(records);rng=np.random.default_rng(42)
 for (subject,action),z in table.groupby(['subject','action'],sort=True):
  assert len(z)==30;order=rng.permutation(z.index.to_numpy());table.loc[order[:24],'split']='train';table.loc[order[24:],'split']='val'
 table.to_csv(O/'trial_split.csv',index=False)
 xs=[];ys=[];vs=[];metas=[];qc=[];lengths={}
 for subject,p in sources.items():
  dep=pd.read_csv(p/'depth_skeleton.csv');emg=pd.read_csv(p/'semg.csv');imu=pd.read_csv(p/'imu_fused.csv');tab=table[table.subject==subject]
  times=dep.timestamp_s.to_numpy();train=np.zeros(len(dep),bool)
  for r in tab[tab.split=='train'].itertuples():train|=(times>=r.start_s)&(times<r.end_s)
  def xyz(n):return dep[[f'right_{n}_{a}_m' for a in 'xyz']].to_numpy()
  shoulder,elbow,wrist=[xyz(n) for n in ['shoulder','elbow','wrist']];upper=np.linalg.norm(elbow-shoulder,axis=1);fore=np.linalg.norm(wrist-elbow,axis=1);valid=dep.valid.to_numpy()==1
  length=[float(np.nanmedian(a[train&valid])) for a in [upper,fore]];lengths[subject]={'upper_m':length[0],'forearm_m':length[1],'source':'training trials only'}
  angle=dep[['depth_shoulder_flexion_deg','depth_elbow_flexion_deg']].to_numpy();pos=wrist-shoulder
  owners=np.full(len(dep),-1)
  for r in tab.itertuples():
   grid=r.start_s+np.arange(1,int(np.floor((r.end_s-r.start_s)/.025))+1)*.025;grid=grid[grid<r.end_s-1e-8];assert 80<len(grid)<1024
   take=(times>=r.start_s)&(times<r.end_s);ix=np.flatnonzero(take);assert (owners[ix]<0).all();owners[ix]=r.trial_id;t=times[ix];a=angle[ix];base=valid[ix];good=[]
   for j in range(2):
    bad=(np.abs(upper[ix]/length[0]-1)>.35)|~np.isfinite(upper[ix])
    if j==1:bad|=(np.abs(fore[ix]/length[1]-1)>.35)|~np.isfinite(fore[ix])
    for k in range(len(ix)):
     near=(abs(t-t[k])<=.75)&base&np.isfinite(a[:,j])
     if near.sum()<7:continue
     med=np.median(a[near,j]);mad=np.median(abs(a[near,j]-med));bad[k]|=abs(a[k,j]-med)>max(20,4.5*1.4826*mad)
    expanded=bad.copy()
    for bt in t[bad]:expanded|=abs(t-bt)<=.100001
    good.append(base&~expanded)
   yparts=[];repair=[];counts=[];gaps=[]
   for value,mask in [(a[:,0:1],good[0]),(a[:,1:2],good[1]),(pos[ix],good[0]&good[1])]:
    target,flag,n,gap=repaired_target(t,value,mask,grid);yparts.append(target);repair.append(flag);counts.append(n);gaps.append(gap)
   y=np.concatenate(yparts,1);labelvalid=np.isfinite(y).all(1);v=np.zeros_like(y);v[1:,:2]=np.diff(y[:,:2],axis=0)/.025;v[:,2:]=np.gradient(y[:,2:],.025,axis=0,edge_order=2)
   e=emg[(emg.timestamp_s>=r.start_s)&(emg.timestamp_s<r.end_s)].copy();im=imu[(imu.timestamp_s>=r.start_s)&(imu.timestamp_s<r.end_s)]
   e['bucket']=np.maximum(1,np.ceil((e.timestamp_s.to_numpy()-r.start_s)/.025-1e-9).astype(int));bins=e.groupby('bucket')[EMG].mean().reset_index();bins['timestamp_s']=r.start_s+bins.bucket*.025
   ex,eg=latest(bins,EMG,grid);ux,ug=latest(im,IMU,grid);x=np.concatenate([ex,ux],1)
   meta=pd.DataFrame({'timestamp_s':grid,'trial_id':r.trial_id,'subject':subject,'recording':r.recording,'group':r.group,'action':r.action,'set_index':r.set_index,'trial_repetition':r.repetition,'split':r.split,'subset':r.subset,'shared_input_valid':eg&ug,'label_valid':labelvalid,'shoulder_true_deg':y[:,0],'elbow_true_deg':y[:,1],'shoulder_repaired':repair[0],'elbow_repaired':repair[1],'xyz_repaired':repair[2]})
   xs.append(x.astype('float32'));ys.append(y.astype('float32'));vs.append(v.astype('float32'));metas.append(meta)
   qc.append({'trial_id':r.trial_id,'subject':subject,'action':r.action,'split':r.split,'frames':len(grid),'label_valid_frames':int(labelvalid.sum()),'shoulder_anchors':counts[0],'elbow_anchors':counts[1],'xyz_anchors':counts[2],'xyz_repaired_frames':int(repair[2].sum()),'max_xyz_anchor_gap_s':gaps[2]})
  print(subject,'prepared',len(tab),'trials',flush=True)
 meta=pd.concat(metas,ignore_index=True);x=np.concatenate(xs);y=np.concatenate(ys);v=np.concatenate(vs);assert np.isfinite(x).all();assert table.split.value_counts().to_dict()=={'train':864,'val':216}
 np.savez_compressed(O/'prepared.npz',x=x,y=y,v=v);meta.to_csv(O/'prepared_frames.csv',index=False);pd.DataFrame(qc).to_csv(O/'target_qc.csv',index=False)
 audit={'packages':checks,'features':FEATURES,'trials':table.split.value_counts().to_dict(),'frames':meta.split.value_counts().to_dict(),'unscorable_frames':int((~meta.label_valid).sum()),'unscorable_trial_ids':meta.loc[~meta.label_valid,'trial_id'].unique().tolist(),'train_only_lengths':lengths,'label_policy':'existing angle columns and direct wrist-minus-shoulder XYZ; Hampel20deg/4.5MAD and35% length QC;100ms expansion; within-trial PCHIP plus50ms Gaussian; all reconstructed labels full weight; fewer than2 anchors => unavailable target, preserve timeline and exclude from losses/metrics','input_policy':'four proximal envelopes (EMG1,2,4,6; EMG3 excluded) plus IMU2 acc/gyro; no IMU1 values or validity used;25ms causal bins/sample hold, within-trial startup fill flagged; no person/action identifier inputs','split_policy':'seed42, each of4 packages x9 actions:24/6 complete trials; pooled shared model; no test set; seen-participant validation'}
 (O/'preprocessing.json').write_text(json.dumps(audit,indent=2));print(json.dumps({k:audit[k] for k in ['trials','frames','unscorable_frames','unscorable_trial_ids']}),flush=True)

if __name__=='__main__':main()
