"""Independent shoulder-relative camera XYZ supervision, isolated per complete trial."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

def build_xyz(meta, table, root):
    path=root/'data/trial_008_completed_groups_20260928/depth_skeleton.csv'
    if not path.exists():path=root.parent/'trial_008_completed_groups_20260928/depth_skeleton.csv'
    d=pd.read_csv(path,encoding='utf-8-sig');q=pd.read_csv(root/'results/depth_qc_v1/depth_labels_clean.csv')
    np.testing.assert_allclose(d.timestamp_s,q.timestamp_s,atol=1e-6)
    p=d[[f'right_wrist_{a}_m' for a in 'xyz']].to_numpy()-d[[f'right_shoulder_{a}_m' for a in 'xyz']].to_numpy()
    good=(d.valid.to_numpy()==1)&np.isfinite(p).all(1)&(q.shoulder_qc.to_numpy()=='unchanged')&(q.elbow_qc.to_numpy()=='unchanged')
    gpath=path.parent/'completed_groups.csv';ends=pd.read_csv(gpath,encoding='utf-8-sig').set_index('group_index').end_s.to_dict()
    out=np.full((len(meta),3),np.nan);velocity=out.copy();repaired=np.zeros(len(meta),bool);records=[]
    for row in table.itertuples():
        ids=np.flatnonzero(meta.trial_id.to_numpy()==row.trial_id);grid=meta.loc[ids,'timestamp_s'].to_numpy()
        later=table[(table.group==row.group)&(table.start_s>row.start_s)]
        end=float(later.start_s.min()) if len(later) else ends[row.group]
        take=(d.timestamp_s.to_numpy()>=row.start_s)&(d.timestamp_s.to_numpy()<end)
        ix=np.flatnonzero(take&good);t=d.timestamp_s.to_numpy()[ix];_,unique=np.unique(t,return_index=True);ix=ix[unique];t=t[unique]
        assert len(t)>=4,(row.trial_id,len(t))
        pos=PchipInterpolator(t,p[ix],axis=0)(np.clip(grid,t[0],t[-1]));pos=gaussian_filter1d(pos,2,axis=0,mode='nearest')
        out[ids]=pos;velocity[ids]=np.gradient(pos,.025,axis=0,edge_order=2)
        right=np.minimum(np.searchsorted(t,grid),len(t)-1);left=np.maximum(right-1,0);bad=d.timestamp_s.to_numpy()[take&~good]
        bridged=np.searchsorted(bad,t[right],side='left')-np.searchsorted(bad,t[left],side='right')>0
        repaired[ids]=bridged|(t[right]-t[left]>.100001)|(grid<t[0])|(grid>t[-1])
        records.append({'trial_id':row.trial_id,'split':row.split,'anchors':len(t),'frames':len(ids),'repaired_frames':int(repaired[ids].sum()),'max_anchor_gap_s':float(np.diff(t).max())})
    assert np.isfinite(out).all() and np.isfinite(velocity).all()
    return out.astype('float32'),velocity.astype('float32'),repaired,pd.DataFrame(records)
