"""Causal, early-fusion CNN for current shoulder/elbow angle decoding."""
import argparse, copy, json, random, platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EMG=['emg_1','emg_2','emg_3','emg_4','emg_6']
IMU=[f'{kind}_{axis}_{unit}_{dev}' for dev in (1,2) for kind,unit in [('acc','m_s2'),('gyro','deg_s')] for axis in 'xyz']
TARGET=['depth_shoulder_flexion_deg','depth_elbow_flexion_deg']
BASE=['imu_shoulder_flexion_deg','imu_elbow_flexion_deg']
DT=.025

def read(p):
    return pd.read_csv(p,encoding='utf-8-sig')

def latest(df,cols,grid,max_age=.1):
    df=df.groupby('timestamp_s',as_index=False)[cols].mean().sort_values('timestamp_s')
    ts=df.timestamp_s.to_numpy(); values=df[cols].to_numpy()
    out=np.full((len(grid),len(cols)),np.nan)
    if not len(ts): return out
    idx=np.searchsorted(ts,grid+1e-9,side='right')-1
    good=(idx>=0)&((grid-ts[np.maximum(idx,0)])<=max_age)
    out[good]=values[idx[good]]
    return out

def prepare(root):
    groups=read(root/'completed_groups.csv').query("subset == 'yz_primary'")
    emg,imu,depth=[read(root/name) for name in ['semg.csv','imu_fused.csv','depth_skeleton.csv']]
    xs=[]; ys=[]; bs=[]; records=[]; audit=[]
    for g in groups.itertuples():
        grid=g.start_s+np.arange(1,int(np.floor((g.end_s-g.start_s)/DT))+1)*DT
        grid=grid[grid<g.end_s-1e-8]
        parts=[d[(d.timestamp_s>=g.start_s)&(d.timestamp_s<g.end_s)].copy() for d in (emg,imu,depth)]
        e,m,d=parts
        # Aggregate all envelope samples received within (t-25ms,t], including duplicates.
        bucket=np.maximum(1,np.ceil((e.timestamp_s.to_numpy()-g.start_s)/DT-1e-9).astype(int))
        e['bucket']=bucket
        bins=e.groupby('bucket')[EMG].mean().reset_index()
        bins['timestamp_s']=g.start_s+bins.bucket*DT
        ex=latest(bins,EMG,grid)
        ix=latest(m,IMU,grid)
        bx=latest(m,BASE,grid)
        x=np.concatenate([ex,ix],axis=1)
        d=d.sort_values('timestamp_s').drop_duplicates('timestamp_s',keep='last')
        ts=d.timestamp_s.to_numpy(); vals=d[TARGET].to_numpy(); valid=d.valid.to_numpy()==1
        right=np.searchsorted(ts,grid,side='left'); left=np.maximum(right-1,0)
        ri=np.minimum(right,len(ts)-1)
        ok=(right<len(ts))&(grid>=ts[0])&valid[left]&valid[ri]&((ts[ri]-ts[left])<=.1)
        y=np.full((len(grid),2),np.nan)
        for k in range(2): y[ok,k]=np.interp(grid[ok],ts,vals[:,k])
        split='train' if g.set_index<=3 else ('val' if g.set_index==4 else 'test')
        kept=0
        for end in range(19,len(grid),4):
            window=x[end-19:end+1]
            if not np.isfinite(window).all() or not np.isfinite(y[end]).all():continue
            xs.append(window.T);ys.append(y[end]);bs.append(bx[end]);kept+=1
            records.append(dict(group=int(g.group_index),action=g.action,set_index=int(g.set_index),split=split,timestamp_s=float(grid[end])))
        audit.append(dict(group=int(g.group_index),split=split,windows=kept,grid_points=len(grid)))
    return np.asarray(xs,dtype='float32'),np.asarray(ys,dtype='float32'),np.asarray(bs,dtype='float32'),pd.DataFrame(records),audit

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(17,32,5),nn.ReLU(),nn.Conv1d(32,64,5),nn.ReLU(),nn.Conv1d(64,64,3),nn.ReLU(),nn.Flatten(),nn.Linear(640,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,2))
    def forward(self,x):return self.net(x)

def metrics(y,p):
    good=np.isfinite(y).all(1)&np.isfinite(p).all(1)
    e=p[good]-y[good]
    return dict(n=int(good.sum()),mae_deg=np.abs(e).mean(0).tolist(),rmse_deg=np.sqrt((e**2).mean(0)).tolist())

def main():
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--epochs',type=int,default=150);args=a.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x,y,b,meta,audit=prepare(args.data)
    masks={s:(meta.split==s).to_numpy() for s in ['train','val','test']}
    assert all(m.sum()>0 for m in masks.values())
    assert all(len(set(meta.loc[masks[a],'group'])&set(meta.loc[masks[b],'group']))==0 for a,b in [('train','val'),('train','test'),('val','test')])
    xm=x[masks['train']].mean((0,2),keepdims=True);xs=x[masks['train']].std((0,2),keepdims=True).clip(.001)
    ym=y[masks['train']].mean(0);ys=y[masks['train']].std(0).clip(1)
    xt=torch.from_numpy((x-xm)/xs);yt=torch.from_numpy((y-ym)/ys)
    dl=DataLoader(TensorDataset(xt[masks['train']],yt[masks['train']]),batch_size=128,shuffle=True)
    net=CNN().to(device);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    criterion=nn.SmoothL1Loss();best=float('inf');wait=0;history=[];state=None
    print(json.dumps(dict(device=str(device),windows={s:int(m.sum()) for s,m in masks.items()},parameters=sum(p.numel() for p in net.parameters()))),flush=True)
    for epoch in range(args.epochs):
        net.train();total=0
        for xx,yy in dl:
            opt.zero_grad();loss=criterion(net(xx.to(device)),yy.to(device));loss.backward();opt.step();total+=loss.item()*len(xx)
        net.eval()
        with torch.no_grad():
            vp=net(xt[masks['val']].to(device)).cpu().numpy()*ys+ym
        val=float(np.abs(vp-y[masks['val']]).mean());history.append(dict(epoch=epoch+1,train_loss=total/int(masks['train'].sum()),val_mae_deg=val))
        if val<best:
            best=val;state=copy.deepcopy(net.state_dict());best_epoch=epoch+1;wait=0
        else:wait+=1
        if epoch%10==0:print(f'epoch={epoch+1} val_mae={val:.4f}',flush=True)
        if wait>=20:break
    net.load_state_dict(state);net.eval()
    with torch.no_grad():pred=net(xt[masks['test']].to(device)).cpu().numpy()*ys+ym
    test=meta[masks['test']].reset_index(drop=True);truth=y[masks['test']];base=b[masks['test']]
    for k,label in enumerate(['shoulder','elbow']):
        test[label+'_true_deg']=truth[:,k];test[label+'_cnn_deg']=pred[:,k];test[label+'_imu_deg']=base[:,k]
    report=dict(test=metrics(truth,pred),imu_baseline=metrics(truth,base),best_epoch=best_epoch,best_val_mae_deg=best,by_action={})
    for action in test.action.unique():
        select=(test.action==action).to_numpy();report['by_action'][action]=dict(cnn=metrics(truth[select],pred[select]),imu_baseline=metrics(truth[select],base[select]))
    torch.save(dict(state_dict=state,input_mean=xm,input_std=xs,target_mean=ym,target_std=ys,features=EMG+IMU,targets=TARGET),args.out/'model.pt')
    config=dict(seed=42,sample_rate_hz=40,window_frames=20,stride_frames=4,features=EMG+IMU,targets=TARGET,split='sets 1-3 train, 4 val, 5 test',emg_policy='25ms trailing reception-time bin mean; forward hold <=100ms; no sub-batch timing reconstruction',imu_policy='latest received sample; age <=100ms',label_policy='linear interpolation with both bounding rows valid and gap <=100ms',device=str(device),torch_version=torch.__version__,python_version=platform.python_version(),audit=audit)
    (args.out/'config.json').write_text(json.dumps(config,indent=2));(args.out/'metrics.json').write_text(json.dumps(report,indent=2));pd.DataFrame(history).to_csv(args.out/'history.csv',index=False);test.to_csv(args.out/'test_predictions.csv',index=False);meta.to_csv(args.out/'windows.csv',index=False)
    fig,axes=plt.subplots(4,2,figsize=(14,12))
    for row,(group,frame) in enumerate(test.groupby('group')):
        for k,label in enumerate(['shoulder','elbow']):
            ax=axes[row,k];t=frame.timestamp_s-frame.timestamp_s.iloc[0]
            ax.plot(t,frame[label+'_true_deg'],label='Depth target');ax.plot(t,frame[label+'_cnn_deg'],label='CNN');ax.plot(t,frame[label+'_imu_deg'],alpha=.5,label='IMU baseline');ax.set_title(f'{frame.action.iloc[0]} / {label}');ax.set_xlabel('Time (s)');ax.set_ylabel('Angle (deg)');ax.legend()
    fig.tight_layout();fig.savefig(args.out/'test_curves.png',dpi=160);plt.close(fig)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
