"""Lan-style per-action whole-trial shuffle, 80/20; retain chronological rows."""
import numpy as np
import pandas as pd
from train_smooth_ablation import prepare as original_prepare,R

def prepare_trials():
 x20,y,w,meta=original_prepare();events=pd.read_csv(R/'data/trial_008_completed_groups_20260928/events.csv',encoding='utf-8-sig');meta['trial_id']=-1;meta['trial_repetition']=-1;records=[];tid=0
 for group,ids in meta.groupby('group',sort=False).indices.items():
  z=meta.iloc[ids];action=z.action.iloc[0];setid=int(z['set_index'].iloc[0]);moves=events[(events.action==action)&(events['set_index']==setid)&(events.phase=='move')].sort_values('timestamp_s').drop_duplicates('repetition')
  assert len(moves)==10,(group,len(moves))
  tt=moves.timestamp_s.to_numpy();reps=moves.repetition.to_numpy();which=np.searchsorted(tt,z.timestamp_s.to_numpy()+1e-8,side='right')-1;assert (which>=0).all()
  for j in range(len(moves)):
   rows=ids[which==j];assert len(rows)>80,(group,j,len(rows));meta.loc[rows,'trial_id']=tid;meta.loc[rows,'trial_repetition']=int(reps[j]);records.append({'trial_id':tid,'group':int(group),'action':action,'set_index':setid,'repetition':int(reps[j]),'start_s':float(tt[j]),'last_frame_s':float(meta.loc[rows[-1],'timestamp_s']),'n_frames':len(rows),'split':'extra_3d' if z.split.iloc[0]=='extra_3d' else 'pending'});tid+=1
 table=pd.DataFrame(records);rng=np.random.default_rng(42)
 for action,z in table[table.split!='extra_3d'].groupby('action',sort=True):
  assert len(z)==50,(action,len(z));order=rng.permutation(z.index.to_numpy());table.loc[order[:40],'split']='train';table.loc[order[40:],'split']='val'
 meta['split']=meta.trial_id.map(table.set_index('trial_id').split);assert not (meta.split=='pending').any()
 for trial,ids in meta.groupby('trial_id',sort=False).indices.items():
  assert len(set(meta.loc[ids,'split']))==1;assert len(set(meta.loc[ids,'group']))==1
 return x20,y,w,meta,table

if __name__=='__main__':
 x,y,w,m,t=prepare_trials();print(t.groupby(['action','split']).size().to_string());print(m.groupby('split').size().to_string());print('PASS whole-trial partition, 50 trials/action, 40/10, no shared trial IDs')
