"""One complete action trial in, complete angle trajectory out; matched random split."""
import argparse,copy,json,math,random,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter1d
from train_physio_transformer_randomtrial import PhysioTransformer,MultiScale
from prepare_newdata import EMG,IMU
from train_smooth_ablation import R,metric
from prepare_random_trials import prepare_trials
from prepare_xyz_targets import build_xyz

class WholeTrial(PhysioTransformer):
 def __init__(self,modality='imu_semg',causal=False,detach_xyz=False):
  super().__init__(modality,'full');self.causal=causal
  if modality!='semg_only':self.imu=MultiScale(6)
  if modality!='imu_only':
   self.activation.logits=nn.Parameter(torch.full((2,4),-1.5));self.activation.gain=nn.Parameter(torch.zeros(4));self.activation.bias=nn.Parameter(torch.zeros(4));self.emg=MultiScale(8)
  self.detach_xyz=detach_xyz;self.xyz_head=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,6))
  del self.pos
  pos=torch.arange(1024)[:,None];freq=torch.exp(torch.arange(0,128,2)*(-math.log(10000.)/128));pe=torch.zeros(1024,128);pe[:,0::2]=torch.sin(pos*freq);pe[:,1::2]=torch.cos(pos*freq);self.register_buffer('position',pe)
 def cross_forward(self,module,q,kv,pad):
  t=q.shape[1];idx=torch.arange(t,device=q.device);d=idx[:,None]-idx[None,:];mask=module.bias[d.clamp(0,12)].masked_fill((d<0)|(d>12),float('-inf'));kp=torch.zeros_like(pad,dtype=q.dtype).masked_fill(pad,float('-inf'))
  q=q+module.att(module.norm(q),module.norm(kv),module.norm(kv),attn_mask=mask,key_padding_mask=kp,need_weights=False)[0];return q+module.ff(module.norm2(q))
 def forward(self,x,pad=None):
  expected={'imu_only':6,'semg_only':4,'imu_semg':10}[self.modality]
  assert x.shape[-1]==expected,(x.shape,self.modality)
  if self.modality=='imu_only':x=torch.cat([x.new_zeros((*x.shape[:2],4)),x],dim=-1)
  if pad is None:pad=torch.zeros(x.shape[:2],dtype=torch.bool,device=x.device)
  if self.modality!='imu_only':
   e=x[:,:,:4];e=self.emg(torch.cat([e,self.activation(e)],-1))
  if self.modality!='semg_only':i=self.imu(x[:,:,4:])
  if self.modality=='imu_semg':
   ec=self.cross_forward(self.cross[0],e,i,pad);ic=self.cross_forward(self.cross[1],i,e,pad);g=torch.sigmoid(self.gate(torch.cat([ec,ic],-1)));h=g*ec+(1-g)*ic
  else:h=e if self.modality=='semg_only' else i
  t=x.shape[1];mask=torch.triu(torch.ones(t,t,device=x.device,dtype=torch.bool),1) if self.causal else None
  h=self.temporal(self.proj(h)+self.position[:t],mask=mask,src_key_padding_mask=pad)
  o=torch.stack([head(h+self.joint(h+self.queries[j],h,h,attn_mask=mask,key_padding_mask=pad,need_weights=False)[0]) for j,head in enumerate(self.heads)],2)
  z=self.xyz_head(h.detach() if self.detach_xyz else h)
  return torch.cat([o[:,:,:,0],z[:,:,:3]],-1),torch.cat([o[:,:,:,1],z[:,:,3:]],-1)

def select_upper(x,modality):
 # Original order: five EMG, six forearm IMU1, six upper-arm IMU2.
 if modality=='imu_only':return x[...,11:17]
 if modality=='semg_only':return x[...,[0,1,3,4]]
 return np.concatenate([x[...,[0,1,3,4]],x[...,11:17]],axis=-1)

def select_modality(x,modality):
 return x[...,:4] if modality=='semg_only' else (x[...,4:] if modality=='imu_only' else x)

def checks():
 torch.set_num_threads(2);torch.manual_seed(42);rng=np.random.default_rng(42);raw=rng.normal(size=(2,93,17)).astype('float32');changed=raw.copy();changed[...,2]=99999;changed[...,5:11]=rng.normal(size=(2,93,6))*1000
 for modality in ['imu_only','semg_only','imu_semg']:
  selected=select_upper(raw,modality);np.testing.assert_array_equal(selected,select_upper(changed,modality));x=torch.from_numpy(selected);n=WholeTrial(modality=modality).eval()
  if modality!='semg_only':assert all(c.in_channels==6 for c in n.imu.convs)
  else:assert not hasattr(n,'imu')
  if modality=='imu_only':assert not hasattr(n,'emg')
  full=select_upper(raw,'imu_semg');perturbed=full.copy()
  if modality=='imu_only':perturbed[...,:4]=99999
  if modality=='semg_only':perturbed[...,4:]=99999
  np.testing.assert_array_equal(select_modality(full,modality),select_modality(perturbed,modality))
  if modality!='imu_only':assert n.activation.gain.numel()==4 and all(c.in_channels==8 for c in n.emg.convs)
  a,v=n(x);extra=torch.randn(2,12,x.shape[-1]);padded=torch.cat([x,extra],1);pad=torch.zeros(2,105,dtype=torch.bool);pad[:,93:]=True;b,_=n(padded,pad);assert torch.allclose(a,b[:,:93],atol=1e-5)
  (a.square().mean()+v.square().mean()).backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in n.parameters())
 print('PASS: forearm IMU and EMG3 perturbations cannot affect selected inputs; six-channel IMU encoder; padding invariance; finite backward',flush=True)

def pack(batch):
 lens=[len(z[0]) for z in batch];t=max(lens);b=len(batch);xx=np.zeros((b,t,batch[0][0].shape[-1]),np.float32);yy=np.zeros((b,t,5),np.float32);vv=yy.copy();valid=np.zeros((b,t),bool);pad=np.ones((b,t),bool)
 for j,(x,y,v,m,ids) in enumerate(batch):
  l=len(x);xx[j,:l]=x;yy[j,:l]=y;vv[j,:l]=v;valid[j,:l]=m;pad[j,:l]=False
 return tuple(torch.from_numpy(z) for z in [xx,yy,vv,valid,pad]),[z[4] for z in batch]

def run(args):
 torch.set_num_threads(4);random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');out=R/'results/newdata_modality_ablation_v1'/args.name;out.mkdir(parents=True,exist_ok=True)
 dataset=R/'results/newdata_four_subjects_upper4_v1';arrays=np.load(dataset/'prepared.npz');x=arrays['x'];y=arrays['y'];vel=arrays['v'];meta=pd.read_csv(dataset/'prepared_frames.csv');table=pd.read_csv(dataset/'trial_split.csv');table.to_csv(out/'trial_split.csv',index=False)
 x=select_modality(x,args.modality)
 labelvalid=meta.label_valid.to_numpy();valid=meta.shared_input_valid.to_numpy()&labelvalid;groups=meta.groupby('trial_id',sort=False).indices
 tr=(meta.split=='train').to_numpy();va=(meta.split=='val').to_numpy();xm=x[tr].mean(0);xs=x[tr].std(0).clip(.001);ym=y[tr&labelvalid].mean(0);ys=np.maximum(y[tr&labelvalid].std(0),[1,1,.01,.01,.01]).astype('float32');vs=np.maximum(vel[tr&valid].std(0),[1,1,.01,.01,.01]).astype('float32')
 xn=((x-xm)/xs).astype('float32');yn=np.nan_to_num((y-ym)/ys).astype('float32');vn=np.nan_to_num(vel/vs).astype('float32');trials=[(xn[ids],yn[ids],vn[ids],valid[ids],ids) for ids in groups.values()]
 train=[z for z in trials if tr[z[4][0]]];val=[z for z in trials if va[z[4][0]]];assert len(train)==864 and len(val)==216
 dl=torch.utils.data.DataLoader(train,batch_size=8,shuffle=True,collate_fn=pack);net=WholeTrial(args.modality,args.causal,args.detach_xyz).to(device);opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=1e-5)
 config=vars(args)|{'parameters':sum(p.numel() for p in net.parameters()),'device':str(device),'hz':40,'unit':'complete trial, variable length; no resampling/time warping','input':{'imu_only':'only6 IMU2 acc/gyro channels','semg_only':'only4 EMG envelopes:1,2,4,6','imu_semg':'4 EMG +6 IMU2'}[args.modality],'features':IMU if args.modality=='imu_only' else (EMG if args.modality=='semg_only' else EMG+IMU),'sensor_location':'IMU2 upper_arm; IMU1 and brachioradialis EMG3 excluded','eligibility':'same fusion-run input-valid flag to match training/checkpoint frames; excluded modality signal values never enter network or normalization; all43987validation frames scored','split':'seed42, each participant and action:24training/6validation complete trials; all9 actions; pooled4-person shared model; no test set','training_trials':864,'validation_trials':216,'subject_identity':'P01=trial009,P02=trial011,P03=trial012,P04=trial016 per user four-person statement; source metadata IDs all subject_001','normalization':'global pooled training frames only; no subject or action ID input','supervision':'every valid real frame, all repaired target values full weight; right-padding excluded','loss':'SL1 angle + .1 angular velocity + .05 angular consistency + .3 XYZ + .05 XYZ velocity + .02 XYZ consistency; detached XYZ control blocks auxiliary gradients into encoder','selection':'raw whole-validation MAE on input-valid frames; early stopping','context':'all frames of this trial, offline' if not args.causal else 'only earlier/current frames within complete trial','position':'fixed sinusoidal absolute sample index; no supplied motion phase/action ID','cross_attention':'same past300ms learned-lag cross-modal pair; global temporal/head attention follows context setting','reference':'same angle targets plus wrist-minus-shoulder camera XYZ from depth coordinates; same valid/QC anchors, per-trial PCHIP and Gaussian50ms; no cross-trial target interpolation; repaired targets full weight','xyz_frame':'camera axes, translation removed by subtracting shoulder; not torso rotation corrected','xyz_units':'metres and metres/second','torch':torch.__version__}
 (out/'config.json').write_text(json.dumps(config,indent=2));print('START',args.name,json.dumps(config),flush=True)
 def predict(items,return_velocity=False):
  net.eval();pred=np.full_like(y,np.nan);predv=np.full_like(y,np.nan)
  with torch.no_grad():
   for tensors,ids in torch.utils.data.DataLoader(items,batch_size=16,collate_fn=pack):
    xx,yy,vv,m,pad=[a.to(device) for a in tensors];p,v=net(xx,pad);pp=p.cpu().numpy()*ys+ym;pv=v.cpu().numpy()*vs
    for j,ix in enumerate(ids):pred[ix]=pp[j,:len(ix)];predv[ix]=pv[j,:len(ix)]
  return (pred,predv) if return_velocity else pred
 best=float('inf');wait=0;hist=[];beg=time.time();yst=torch.tensor(ys,device=device);vst=torch.tensor(vs,device=device)
 for ep in range(args.epochs):
  net.train();losses=[]
  for tensors,_ in dl:
   xx,yy,vv,m,pad=[z.to(device) for z in tensors];opt.zero_grad();
   if not m.any():continue
   p,v=net(xx,pad);angle=F.smooth_l1_loss(p[m][:,:2],yy[m][:,:2]);vl=F.smooth_l1_loss(v[m][:,:2],vv[m][:,:2]);dv=(p[:,1:]-p[:,:-1])*yst/(.025*vst);cm=m[:,1:]&m[:,:-1];cl=F.smooth_l1_loss(dv[cm][:,:2],v[:,1:][cm][:,:2]);pl=F.smooth_l1_loss(p[m][:,2:],yy[m][:,2:]);pv=F.smooth_l1_loss(v[m][:,2:],vv[m][:,2:]);pc=F.smooth_l1_loss(dv[cm][:,2:],v[:,1:][cm][:,2:]);loss=angle+.1*vl+.05*cl+.3*pl+.05*pv+.02*pc;assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step();losses.append(float(loss.detach()))
  sched.step();vp=predict(val);score=float(np.abs(vp[:,:2]-y[:,:2])[va&valid].mean());hist.append({'epoch':ep+1,'loss':float(np.mean(losses)),'val_mae_deg':score,'seconds':time.time()-beg});pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
  if score<best:
   best=score;wait=0;bestep=ep+1;state=copy.deepcopy(net.state_dict());torch.save({'state_dict':state,'input_mean':xm,'input_std':xs,'target_mean':ym,'target_std':ys,'velocity_std':vs,'config':config},out/'model.pt')
  else:wait+=1
  print(args.name,'epoch',ep+1,'val',round(score,4),'best',round(best,4),'sec',round(time.time()-beg),flush=True)
  if wait>=args.patience:break
 net.load_state_dict(state);pred,predv=predict(trials,True);assert np.isfinite(pred).all();smooth=pred.copy()
 for ids in groups.values():smooth[ids]=gaussian_filter1d(pred[ids],2,axis=0,mode='nearest')
 report={'best_epoch':bestep,'best_val_mae_deg':best,'parameters':config['parameters'],'elapsed_s':time.time()-beg,'raw':{},'smoothed':{}}
 scopes={s:(meta.split==s).to_numpy()&labelvalid for s in meta.split.unique()};scopes['all']=labelvalid
 for subject in meta.subject.unique():scopes['val_'+subject]=(va&(meta.subject==subject).to_numpy()&labelvalid)
 for action in meta.action.unique():scopes['val_'+action]=va&(meta.action==action).to_numpy()&labelvalid
 for scope,mask in scopes.items():
  for style,pr in [('raw',pred),('smoothed',smooth)]:report[style][scope]=metric(y[:,:2],pr[:,:2],mask)
 report['xyz_raw']={}
 for scope,mask in scopes.items():
  e=pred[mask,2:]-y[mask,2:];dist=np.linalg.norm(e,axis=1);report['xyz_raw'][scope]={'n':int(mask.sum()),'axis_rmse_cm':(np.sqrt(np.mean(e**2,0))*100).tolist(),'endpoint_mean_cm':float(dist.mean()*100),'endpoint_rms_cm':float(np.sqrt(np.mean(dist**2))*100),'endpoint_p95_cm':float(np.percentile(dist,95)*100),'velocity_vector_rms_cm_s':float(np.sqrt(np.mean(np.sum((predv[mask,2:]-vel[mask,2:])**2,axis=1)))*100)}
 f=meta.copy()
 for j,a in enumerate('xyz'):
  f['wrist_rel_'+a+'_true_m']=y[:,j+2];f['wrist_rel_'+a+'_raw_m']=pred[:,j+2];f['wrist_rel_'+a+'_smooth_m']=smooth[:,j+2];f['wrist_vel_'+a+'_true_m_s']=vel[:,j+2];f['wrist_vel_'+a+'_raw_m_s']=predv[:,j+2]
 for j,name in enumerate(['shoulder','elbow']):f[name+'_cnn_raw_deg']=pred[:,j];f[name+'_cnn_deg']=smooth[:,j]
 f.to_csv(out/'predictions_all.csv',index=False);f[f.split=='val'].to_csv(out/'validation_predictions.csv',index=False);(out/'metrics.json').write_text(json.dumps(report,indent=2));print('DONE',args.name,json.dumps(report),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');p.add_argument('--detach-xyz',action='store_true');p.add_argument('--name',default='semg_only');p.add_argument('--modality',default='imu_semg',choices=['imu_only','semg_only','imu_semg']);p.add_argument('--causal',action='store_true');p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=120);p.add_argument('--patience',type=int,default=20);a=p.parse_args()
 if a.check:checks()
 else:run(a)
