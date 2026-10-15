"""Exact training model classes extracted for portable inference."""
import math
import torch
from torch import nn
from torch.nn import functional as F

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
