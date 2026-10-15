"""Physiology-inspired causal decoding. Envelope latent states are not measured activation."""
import argparse,copy,json,random,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter1d
from train_smooth_ablation import metric,R
from prepare_random_trials import prepare_trials

def prepare():
 x,y,w,meta,table=prepare_trials()
 return x,y,w,meta,table

class Activation(nn.Module):
 def __init__(self):
  super().__init__();self.logits=nn.Parameter(torch.full((2,5),-1.5));self.gain=nn.Parameter(torch.zeros(5));self.bias=nn.Parameter(torch.zeros(5))
 def forward(self,x):
  u=torch.sigmoid(x*F.softplus(self.gain)+self.bias);tau=.025+.275*torch.sigmoid(self.logits);a=u[:,0];out=[]
  for t in range(x.shape[1]):
   tc=torch.where(u[:,t]>a,tau[0],tau[1]);alpha=torch.exp(-.025/tc);a=alpha*a+(1-alpha)*u[:,t];out.append(a)
  return torch.stack(out,1)

class MultiScale(nn.Module):
 def __init__(self,c):
  super().__init__();self.convs=nn.ModuleList([nn.Conv1d(c,32,k) for k in (3,7,15)]);self.norm=nn.LayerNorm(96)
 def forward(self,x):
  return self.norm(torch.cat([F.gelu(c(F.pad(x.transpose(1,2),(c.kernel_size[0]-1,0)))).transpose(1,2) for c in self.convs],-1))

class Cross(nn.Module):
 def __init__(self,lag=True):
  super().__init__();self.att=nn.MultiheadAttention(96,4,dropout=.1,batch_first=True);self.norm=nn.LayerNorm(96);self.ff=nn.Sequential(nn.Linear(96,192),nn.GELU(),nn.Dropout(.1),nn.Linear(192,96));self.norm2=nn.LayerNorm(96);self.bias=nn.Parameter(torch.zeros(13));self.lag=lag
 def forward(self,q,kv):
  t=q.shape[1];idx=torch.arange(t,device=q.device);d=idx[:,None]-idx[None,:];mask=torch.zeros(t,t,device=q.device)
  if self.lag:mask=mask+self.bias[d.clamp(0,12)]
  mask=mask.masked_fill((d<0)|(d>12),float('-inf'))
  q=q+self.att(self.norm(q),self.norm(kv),self.norm(kv),attn_mask=mask,need_weights=False)[0];return q+self.ff(self.norm2(q))

class PhysioTransformer(nn.Module):
 def __init__(self,modality='imu_semg',ablation='full'):
  super().__init__();self.modality=modality;self.ablation=ablation
  self.activation=Activation() if modality!='imu_only' and ablation!='no_activation' else None
  if modality!='imu_only':self.emg=MultiScale(10 if self.activation is not None else 5)
  if modality!='semg_only':self.imu=MultiScale(12)
  if modality=='imu_semg':
   self.cross=nn.ModuleList([Cross(ablation!='no_lag') for _ in range(2)]);self.gate=nn.Linear(192,96)
  self.proj=nn.Linear(96,128)
  layer=nn.TransformerEncoderLayer(128,4,384,.1,activation='gelu',batch_first=True,norm_first=True)
  self.temporal=nn.TransformerEncoder(layer,3,norm=nn.LayerNorm(128),enable_nested_tensor=False)
  self.pos=nn.Parameter(torch.randn(80,128)*.01)
  self.queries=nn.Parameter(torch.randn(2,128)*.02);self.joint=nn.MultiheadAttention(128,4,dropout=.1,batch_first=True)
  self.heads=nn.ModuleList([nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,2)) for _ in range(2)])
  if ablation=='shared_head':self.shared=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,4))
 def forward(self,x):
  if self.modality!='imu_only':
   e=x[:,:,:5];e=self.emg(torch.cat([e,self.activation(e)],-1) if self.activation is not None else e)
  if self.modality!='semg_only':i=self.imu(x[:,:,5:])
  if self.modality=='imu_semg':
   # Simultaneous reciprocal updates; each stream only sees current/past keys.
   ec=self.cross[0](e,i);ic=self.cross[1](i,e);g=torch.sigmoid(self.gate(torch.cat([ec,ic],-1)));h=g*ec+(1-g)*ic
  else:h=e if self.modality=='semg_only' else i
  t=x.shape[1];mask=torch.triu(torch.ones(t,t,device=x.device,dtype=torch.bool),1);h=self.temporal(self.proj(h)+self.pos[:t],mask=mask)
  if self.ablation=='shared_head':o=self.shared(h).reshape(x.shape[0],t,2,2)
  else:
   o=torch.stack([head(h+self.joint(h+self.queries[j],h,h,attn_mask=mask,need_weights=False)[0]) for j,head in enumerate(self.heads)],2)
  return o[:,:,:,0],o[:,:,:,1]

def checks():
 torch.manual_seed(42);torch.set_num_threads(2);net=PhysioTransformer().eval();x=torch.randn(2,80,17);y,v=net(x);x2=x.clone();x2[:,51:]+=torch.randn_like(x2[:,51:])*5;y2,v2=net(x2)
 assert torch.allclose(y[:,:51],y2[:,:51],atol=2e-6),'future leakage'
 assert torch.allclose(v[:,:51],v2[:,:51],atol=2e-6)
 (y.square().mean()+v.square().mean()).backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
 for m,a in [('imu_only','full'),('semg_only','full'),('imu_semg','no_activation'),('imu_semg','no_lag'),('imu_semg','shared_head')]:
  n=PhysioTransformer(m,a).eval();assert n(x)[0].shape==(2,80,2)
 print('PASS: causality, finite backward, all six variants',flush=True)

class Windows(torch.utils.data.Dataset):
 def __init__(self,x,y,v,valid,ids,starts):self.x=x;self.y=y;self.v=v;self.valid=valid;self.ids=ids;self.starts=starts
 def __len__(self):return len(self.ids)
 def __getitem__(self,k):
  end=self.ids[k];idx=np.maximum(np.arange(end-79,end+1),self.starts[end]);mask=self.valid[idx].copy();mask[:64]=False
  return self.x[idx],self.y[idx],self.v[idx],mask

def run(args):
 torch.set_num_threads(4);random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');out=R/'results/physio_transformer_randomtrial_v4'/args.name;out.mkdir(parents=True,exist_ok=True)
 x20,y,w,meta,trial_table=prepare();trial_table.to_csv(out/'trial_split.csv',index=False);x=x20[:,:,-1].copy();del x20
 starts=np.zeros(len(x),int);valid=np.zeros(len(x),bool);vel=np.zeros_like(y)
 for ids in meta.groupby('trial_id',sort=False).indices.values():
  starts[ids]=ids[0];good=meta.shared_input_valid.to_numpy()[ids];valid[ids]=good;vel[ids[1:]]=np.diff(y[ids],axis=0)/.025
 tr=(meta.split=='train').to_numpy();va=(meta.split=='val').to_numpy();xm=x[tr].mean(0);xs=x[tr].std(0).clip(.001);ym=y[tr].mean(0);ys=y[tr].std(0).clip(1);vs=vel[tr&valid].std(0).clip(1)
 xn=((x-xm)/xs).astype('float32');yn=((y-ym)/ys).astype('float32');vn=(vel/vs).astype('float32')
 trainids=np.flatnonzero(tr&valid&((np.arange(len(x))-starts)%16==15));valids=np.flatnonzero(va&valid&meta.training_stride.to_numpy())
 assert len(trainids) and len(valids)
 for a,b in [('train','val')]:assert not set(meta.loc[meta.split==a,'trial_id'])&set(meta.loc[meta.split==b,'trial_id'])
 assert all(meta.trial_id.iloc[max(starts[j],j-79)]==meta.trial_id.iloc[j] for j in trainids)
 dl=torch.utils.data.DataLoader(Windows(xn,yn,vn,valid,trainids,starts),batch_size=32,shuffle=True)
 net=PhysioTransformer(args.modality,args.ablation).to(device);opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=1e-5)
 config=vars(args)|{'device':str(device),'parameters':sum(p.numel() for p in net.parameters()),'window':80,'hz':40,'supervised_tail':16,'train_windows':len(trainids),'val_frames':len(valids),'split':'Per-action shuffled whole trials seed42:40train/10validation; no test split; extra3d separate','targets':'all repaired + smoothed labels weight1; padded startup included in loss; only original missing/stale input mask excluded','loss':'angle SmoothL1 + .1 normalized velocity SmoothL1 + .05 velocity consistency','cross_attention':'one reciprocal pair, local past 0..300ms, learned lag bias; no_lag removes bias only','activation':'latent sigmoid excitation; separate rise/fall tau bounded25..300ms; not calibrated muscle activation','position':'learned absolute window positions','selection':'raw validation angle MAE, validation used for selection and reporting; no test split','normalization':'training frames only','output':'independent rolling80-frame window every25ms; full timeline preserved; optional offline Gaussian sigma50ms','torch':torch.__version__}
 (out/'config.json').write_text(json.dumps(config,indent=2));print(args.name,json.dumps(config),flush=True)
 def predict(ids):
  net.eval();parts=[]
  with torch.no_grad():
   for st in range(0,len(ids),256):
    ends=ids[st:st+256];ix=np.maximum(ends[:,None]+np.arange(-79,1),starts[ends,None]);p,_=net(torch.from_numpy(xn[ix]).to(device));parts.append(p[:,-1].cpu().numpy()*ys+ym)
  return np.concatenate(parts)
 best=float('inf');wait=0;hist=[];beg=time.time();yst=torch.tensor(ys,device=device);vst=torch.tensor(vs,device=device)
 for ep in range(args.epochs):
  net.train();losses=[]
  for a,b,c,mask in dl:
   a,b,c,mask=[z.to(device) for z in (a,b,c,mask)];opt.zero_grad();p,v=net(a);ang=F.smooth_l1_loss(p[mask],b[mask]);vl=F.smooth_l1_loss(v[mask],c[mask]);dv=(p[:,1:]-p[:,:-1])*yst/(.025*vst);cm=mask[:,1:]&mask[:,:-1];cl=F.smooth_l1_loss(dv[cm],v[:,1:][cm]) if cm.any() else p.sum()*0;loss=ang+.1*vl+.05*cl;assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step();losses.append(float(loss.detach()))
  sched.step();vp=predict(valids);score=float(np.abs(vp-y[valids]).mean());hist.append({'epoch':ep+1,'loss':float(np.mean(losses)),'val_mae_deg':score,'seconds':time.time()-beg});pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
  if score<best:
   best=score;wait=0;bestep=ep+1;state=copy.deepcopy(net.state_dict());torch.save({'state_dict':state,'input_mean':xm,'input_std':xs,'target_mean':ym,'target_std':ys,'velocity_std':vs,'config':config},out/'model.pt')
  else:wait+=1
  print(args.name,'epoch',ep+1,'val',round(score,4),'best',round(best,4),'sec',round(time.time()-beg),flush=True)
  if wait>=args.patience:break
 net.load_state_dict(state);pred=predict(np.arange(len(x)));smooth=pred.copy()
 for ids in meta.groupby('trial_id').indices.values():smooth[ids]=gaussian_filter1d(pred[ids],2,axis=0,mode='nearest')
 report={'best_epoch':bestep,'best_val_mae_deg':best,'parameters':config['parameters'],'elapsed_s':time.time()-beg,'raw':{},'smoothed':{},'continuity':{}}
 scopes={s:(meta.split==s).to_numpy() for s in meta.split.unique()};scopes['all_yz20']=(meta.split!='extra_3d').to_numpy();scopes['all22']=np.ones(len(x),bool)
 for scope,mask in scopes.items():
  for style,pr in [('raw',pred),('smoothed',smooth)]:report[style][scope]=metric(y,pr,mask)
 for style,pr in [('raw',pred),('smoothed',smooth)]:
  same=meta.trial_id.to_numpy()[1:]==meta.trial_id.to_numpy()[:-1];mask=same&(meta.split.to_numpy()[1:]=='val');err=(np.diff(pr,axis=0)-np.diff(y,axis=0))/.025;report['continuity'][style]={'velocity_mae_deg_s':np.abs(err[mask]).mean(0).tolist(),'velocity_rmse_deg_s':np.sqrt((err[mask]**2).mean(0)).tolist()}
 f=meta.copy();f['transformer_input_valid']=valid;f['transformer_startup_padded']=np.arange(len(x))-starts<79
 for k,n in enumerate(['shoulder','elbow']):f[n+'_cnn_raw_deg']=pred[:,k];f[n+'_cnn_deg']=smooth[:,k]
 f.to_csv(out/'predictions_all.csv',index=False);f[f.split=='val'].to_csv(out/'validation_predictions.csv',index=False)
 if net.activation is not None:report['latent_activation_tau_ms']=(25+275*torch.sigmoid(net.activation.logits)).detach().cpu().tolist()
 (out/'metrics.json').write_text(json.dumps(report,indent=2));print('DONE',args.name,json.dumps(report),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');p.add_argument('--name',default='imu_semg');p.add_argument('--modality',default='imu_semg',choices=['imu_only','semg_only','imu_semg']);p.add_argument('--ablation',default='full',choices=['full','no_activation','no_lag','shared_head']);p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=100);p.add_argument('--patience',type=int,default=15);a=p.parse_args()
 if a.check:checks()
 else:run(a)
