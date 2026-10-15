"""Three simple CNNs with shared smooth targets, splits, timestamps and preprocessing."""
from pathlib import Path
import copy,json,random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from scipy.ndimage import gaussian_filter1d
from train_cnn import EMG,IMU,latest,read
R=Path(__file__).resolve().parents[1];D=R/'data/trial_008_completed_groups_20260928';O=R/'results/smooth_ablation_v2';O.mkdir(parents=True,exist_ok=True)
LABELS=R/'results/continuous_v1/depth_continuous_40hz.csv'
class CNN(nn.Module):
 def __init__(self,c):
  super().__init__();self.net=nn.Sequential(nn.Conv1d(c,32,5),nn.ReLU(),nn.Conv1d(32,64,5),nn.ReLU(),nn.Conv1d(64,64,3),nn.ReLU(),nn.Flatten(),nn.Linear(640,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,2))
 def forward(self,x):return self.net(x)
def prepare():
 e=read(D/'semg.csv');m=read(D/'imu_fused.csv');labs=read(LABELS);groups=read(D/'completed_groups.csv');spans=read(R/'results/continuous_v1/repair_intervals.csv')
 xx=[];yy=[];ww=[];meta=[]
 for g in groups.itertuples():
  z=labs[labs.group==g.group_index].copy();grid=z.timestamp_s.to_numpy();em=e[(e.timestamp_s>=g.start_s)&(e.timestamp_s<g.end_s)].copy();im=m[(m.timestamp_s>=g.start_s)&(m.timestamp_s<g.end_s)].copy()
  em['bucket']=np.maximum(1,np.ceil((em.timestamp_s.to_numpy()-g.start_s)/.025-1e-9).astype(int));bins=em.groupby('bucket')[EMG].mean().reset_index();bins['timestamp_s']=g.start_s+bins.bucket*.025
  parts=[];valid=[]
  for source,cols in [(bins,EMG),(im,IMU)]:
   v=latest(source,cols,grid,max_age=float('inf'));good=np.isfinite(latest(source,cols,grid,max_age=.1)).all(1);missing=~np.isfinite(v).all(1)
   if missing.any():v[missing]=source.iloc[0][cols].to_numpy(dtype=float)
   parts.append(v);valid.append(good)
  x=np.concatenate(parts,axis=1);pad=np.concatenate([np.repeat(x[:1],19,axis=0),x]);x=np.stack([pad[j:j+20].T for j in range(len(x))]).astype('float32')
  window_ok=np.convolve(np.r_[np.zeros(19,dtype=int),np.logical_and(*valid).astype(int)],np.ones(20,dtype=int),'valid')==20
  repaired=z[['shoulder_repaired','elbow_repaired']].to_numpy(bool);weights=np.ones_like(repaired,dtype='float32');long=np.zeros_like(repaired)
  for k,name in enumerate(['shoulder','elbow']):
   for v in spans[(spans.group==g.group_index)&(spans.joint==name)&(spans.span_s>.35)].itertuples():long[:,k]|=(grid>=v.start_s-.2)&(grid<=v.end_s+.2)
  weights[~window_ok]=0
  split=('train' if g.set_index<=3 else ('val' if g.set_index==4 else 'test')) if g.subset=='yz_primary' else 'extra_3d'
  z['split']=split;z['set_index']=g.set_index;z['shared_input_valid']=window_ok;z['training_stride']=np.arange(len(z))%4==3;z['startup_padded']=np.arange(len(z))<19;z['shoulder_long_repair']=long[:,0];z['elbow_long_repair']=long[:,1]
  xx.append(x);yy.append(z[['shoulder_true_deg','elbow_true_deg']].to_numpy('float32'));ww.append(weights);meta.append(z)
 return np.concatenate(xx),np.concatenate(yy),np.concatenate(ww),pd.concat(meta,ignore_index=True)
def metric(y,p,mask):
 e=(p-y)[mask];return {'n':len(e),'mae_deg':np.abs(e).mean(0).tolist(),'rmse_deg':np.sqrt((e**2).mean(0)).tolist()}
def infer(net,x,ym,ys):
 with torch.no_grad():return np.concatenate([net(v).numpy() for v in x.split(1024)])*ys+ym

def main():
 torch.set_num_threads(4);x,y,w,meta=prepare();meta.to_csv(O/'shared_frames.csv',index=False)
 train=(meta.split=='train').to_numpy()&meta.training_stride.to_numpy()&(w.sum(1)>0)
 val=(meta.split=='val').to_numpy()&meta.training_stride.to_numpy()&meta.shared_input_valid.to_numpy()
 val_joint=np.ones((int(val.sum()),2),dtype=bool)
 assert train.any() and val_joint.any()
 for a,b in [('train','val'),('train','test'),('val','test')]:assert not set(meta.loc[meta.split==a,'group'])&set(meta.loc[meta.split==b,'group'])
 counts={s:int((meta.split==s).sum()) for s in meta.split.unique()};print('Frames',counts,'training windows',int(train.sum()),flush=True)
 all_reports={};config={'seed':42,'input_window_frames':20,'hz':40,'training_stride_frames':4,'epochs_max':150,'patience':20,'target':'existing PCHIP repaired + symmetric Gaussian sigma50ms depth','loss':'SmoothL1, ALL repaired/smoothed target values weight 1 as explicitly requested; only incomplete sensor windows excluded from training','selection':'validation MAE on ALL repaired/smoothed targets with shared valid inputs','split':'YZ sets1-3 train,4 val,5 test; both abduction groups extra_3d only','overall22':'descriptive metric including training, validation, test and extra_3d, not held-out accuracy','output_smoothing':'save raw; also offline Gaussian sigma50ms display scores','counts':counts,'torch':torch.__version__}
 (O/'config.json').write_text(json.dumps(config,indent=2))
 for modality,cols in [('imu_only',list(range(5,17))),('semg_only',list(range(5))),('imu_semg',list(range(17)))]:
  random.seed(42);np.random.seed(42);torch.manual_seed(42);out=O/modality;out.mkdir(exist_ok=True)
  selected=x[:,cols,:];xm=selected[train].mean((0,2),keepdims=True);xs=selected[train].std((0,2),keepdims=True).clip(.001);ym=y[train].mean(0);ys=y[train].std(0).clip(1)
  xt=torch.from_numpy((selected-xm)/xs);yt=torch.from_numpy((y-ym)/ys);wt=torch.from_numpy(w)
  dl=DataLoader(TensorDataset(xt[train],yt[train],wt[train]),batch_size=128,shuffle=True)
  net=CNN(len(cols));opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001);lossfn=nn.SmoothL1Loss(reduction='none');best=float('inf');wait=0;hist=[]
  for ep in range(150):
   net.train();total=0
   for a,b,c in dl:
    opt.zero_grad();loss=(lossfn(net(a),b)*c).sum()/c.sum().clamp(min=1);loss.backward();opt.step();total+=loss.item()*len(a)
   net.eval();vp=infer(net,xt[val],ym,ys);score=float(np.abs(vp-y[val])[val_joint].mean());hist.append({'epoch':ep+1,'train_loss':total/int(train.sum()),'val_mae_deg':score})
   if score<best:best=score;state=copy.deepcopy(net.state_dict());best_epoch=ep+1;wait=0
   else:wait+=1
   if ep%20==0:print(modality,'epoch',ep+1,'val',score,flush=True)
   if wait>=20:break
  net.load_state_dict(state);net.eval();pred=infer(net,xt,ym,ys);smooth=pred.copy()
  for ids in meta.groupby('group').indices.values():smooth[ids]=gaussian_filter1d(pred[ids],sigma=2,axis=0,mode='nearest')
  scopes={s:(meta.split==s).to_numpy() for s in counts};scopes['all_yz20']=(meta.split!='extra_3d').to_numpy();scopes['all22']=np.ones(len(meta),bool)
  observed=meta.shared_input_valid.to_numpy()&~meta.shoulder_repaired.to_numpy()&~meta.elbow_repaired.to_numpy()
  report={'best_epoch':best_epoch,'best_val_mae_deg':best,'parameters':sum(p.numel() for p in net.parameters()),'raw':{},'smoothed':{},'observed_only_raw':{}}
  for s,mask in scopes.items():report['raw'][s]=metric(y,pred,mask);report['smoothed'][s]=metric(y,smooth,mask);report['observed_only_raw'][s]=metric(y,pred,mask&observed)
  f=meta.copy()
  for k,n in enumerate(['shoulder','elbow']):f[n+'_cnn_raw_deg']=pred[:,k];f[n+'_cnn_deg']=smooth[:,k]
  f.to_csv(out/'predictions_all.csv',index=False);f[f.split=='test'].to_csv(out/'test_predictions.csv',index=False)
  torch.save({'state_dict':state,'input_mean':xm,'input_std':xs,'target_mean':ym,'target_std':ys,'features':[ (EMG+IMU)[j] for j in cols],'config':config},out/'model.pt')
  pd.DataFrame(hist).to_csv(out/'history.csv',index=False);(out/'metrics.json').write_text(json.dumps(report,indent=2));all_reports[modality]=report
  print(modality,'DONE',json.dumps(report['smoothed']),flush=True)
 (O/'comparison.json').write_text(json.dumps(all_reports,indent=2))
if __name__=='__main__':main()
