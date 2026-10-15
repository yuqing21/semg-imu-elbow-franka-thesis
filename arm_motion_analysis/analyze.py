"""Reproducible log segmentation and descriptive camera-reference errors."""
import argparse
import bisect
import csv
import hashlib
import html
import json
import math
import statistics
import sys
from pathlib import Path

BASE=Path(__file__).resolve().parent
FIELDS=['timestamp_s','relative_s','segment_time_s','phase','display_shoulder_deg',
        'display_elbow_deg','calibrated_elbow_deg','model_shoulder_deg','model_elbow_deg',
        'gt_timestamp_s','alignment_delta_s','gt_valid','gt_reason','gt_shoulder_deg',
        'gt_elbow_deg','result_latency_ms','buffer_frames','gap_before_s','stage']

def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]

def write_csv(path,rows,fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0])); w.writeheader(); w.writerows(rows)

def metrics(errors):
    if not errors: return {'n':0,'mae_deg':None,'rmse_deg':None,'bias_deg':None,'p95_abs_deg':None}
    absolute=sorted(abs(x) for x in errors)
    return {'n':len(errors),'mae_deg':statistics.mean(absolute),
            'rmse_deg':math.sqrt(statistics.mean(x*x for x in errors)),
            'bias_deg':statistics.mean(errors),'p95_abs_deg':absolute[int(.95*(len(errors)-1))]}

def phases(rows,action,cfg):
    """Rise ends at displayed driver peak; fall needs independent GT descent."""
    driver='display_elbow_deg' if action=='elbow' else 'display_shoulder_deg'
    gtkey='gt_elbow_deg' if action=='elbow' else 'gt_shoulder_deg'
    peak=max(range(len(rows)),key=lambda i:rows[i][driver])
    start=next((i for i in range(peak+1) if rows[i][driver]>10),peak)
    smooth=[]
    for r in rows:
        window=[q[gtkey] for q in rows if abs(q['timestamp_s']-r['timestamp_s'])<=.1 and q['gt_valid']]
        smooth.append(statistics.median(window) if len(window)>=3 else None)
    fall=None; home=None; running_peak=None
    for i in range(start,len(rows)):
        if smooth[i] is None: continue
        running_peak=max(running_peak or smooth[i],smooth[i])
        j=bisect.bisect_left([r['timestamp_s'] for r in rows],rows[i]['timestamp_s']+.25)
        if j>=len(rows) or smooth[j] is None: continue
        dt=rows[j]['timestamp_s']-rows[i]['timestamp_s']
        if dt>.4 or any(q['gap_before_s']>cfg['max_contiguous_gap_s'] for q in rows[i+1:j+1]): continue
        velocity=(smooth[j]-smooth[i])/dt
        if i>peak and fall is None and running_peak-smooth[i]>=cfg['return_drop_deg'] and velocity<cfg['return_velocity_deg_s']:
            fall=i
        if fall is not None and home is None and abs(smooth[i])<=5:
            later=[smooth[k] for k in range(i,j+1) if smooth[k] is not None]
            if len(later)>=3 and max(abs(v) for v in later)<=5: home=i
    for i,r in enumerate(rows):
        r['stage']='preparation' if i<start else 'rise' if i<=peak else 'hold_or_uncertain'
        if fall is not None and i>=fall: r['stage']='fall' if home is None or i<=home else 'recovery'
    return {'rise_start_s':rows[start]['relative_s'],'rise_end_s':rows[peak]['relative_s'],
            'fall_start_s':rows[fall]['relative_s'] if fall is not None else None,
            'fall_end_s':rows[home]['relative_s'] if home is not None else None,
            'return_confirmed':home is not None}

def plot_segment(rows,spec,path):
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,1,figsize=(11,6),sharex=True)
    for ax,joint in zip(axs,('shoulder','elbow')):
        for source in ('display','model','gt'):
            xs=[]; ys=[]
            for r in rows:
                if r['gap_before_s']>.15: xs.append(math.nan); ys.append(math.nan)
                xs.append(r['segment_time_s']); value=r[source+'_'+joint+'_deg']
                ys.append(value if value is not None and (source!='gt' or r['gt_valid']) else math.nan)
            ax.plot(xs,ys,label=source,lw=1)
        for stage,color in [('rise','#dbeafe'),('fall','#fee2e2')]:
            chosen=[r['segment_time_s'] for r in rows if r['stage']==stage]
            if chosen: ax.axvspan(min(chosen),max(chosen),color=color,alpha=.5)
        ax.set_ylabel(joint+' (deg)'); ax.grid(alpha=.2); ax.legend(loc='upper right')
    axs[-1].set_xlabel('seconds from segment start')
    fig.suptitle(spec['id']+' | blue: rise; red: GT-detected fall; blank gaps retained')
    fig.tight_layout(); fig.savefig(path,dpi=130); plt.close(fig)

def main(config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg=json.loads(config.read_text(encoding='utf-8')); source=(BASE/cfg['source_directory']).resolve()
    rawpath=source/(cfg['source_log']+'.jsonl'); displaypath=source/(cfg['source_log']+'.display.jsonl')
    gtpath=source/cfg['ground_truth_directory']/'reference.jsonl'
    displays=[r for r in read_jsonl(displaypath) if r.get('valid') and 'filtered_elbow_deg' in r]
    models={round(r['timestamp_s'],6):r for r in read_jsonl(rawpath)}
    gt=sorted(read_jsonl(gtpath),key=lambda r:r['timestamp_s']); times=[r['timestamp_s'] for r in gt]
    dataset=BASE/'datasets'; results=BASE/'results'; plots=results/'plots'; plots.mkdir(parents=True,exist_ok=True)
    aligned=[]
    for d in displays:
        t=d['timestamp_s']; i=bisect.bisect_left(times,t)
        choices=[gt[j] for j in (i-1,i) if 0<=j<len(gt)]
        ref=min(choices,key=lambda x:abs(x['timestamp_s']-t)) if choices else {}
        delta=abs(ref.get('timestamp_s',math.inf)-t); valid=bool(ref.get('valid') and delta<=cfg['alignment_max_s'])
        m=models.get(round(t,6),{}); mr=m.get('result',{})
        aligned.append({'timestamp_s':t,'relative_s':t-cfg['relative_time_origin_s'],'segment_time_s':0,
                        'phase':d.get('phase'),'display_shoulder_deg':d['filtered_shoulder_deg'],
                        'display_elbow_deg':d['filtered_elbow_deg'],'calibrated_elbow_deg':d.get('calibrated_elbow_deg'),
                        'model_shoulder_deg':mr.get('shoulder_deg'),'model_elbow_deg':mr.get('elbow_deg'),
                        'gt_timestamp_s':ref.get('timestamp_s'),'alignment_delta_s':delta if math.isfinite(delta) else None,
                        'gt_valid':valid,'gt_reason':ref.get('quality_reason') if delta<=cfg['alignment_max_s'] else 'no_reference_within_75ms',
                        'gt_shoulder_deg':ref.get('shoulder_deg') if valid else None,
                        'gt_elbow_deg':ref.get('elbow_deg') if valid else None,
                        'result_latency_ms':m.get('result_latency_ms'),'buffer_frames':mr.get('buffer_frames'),
                        'gap_before_s':0,'stage':''})
    accum={}; detail=[]; manifest=[]
    for spec in cfg['segments']:
        # Half-open intervals avoid duplicating the 255s combined split frame.
        rows=[dict(r) for r in aligned if spec['start_s']-1e-6<=r['relative_s']<spec['end_s']-1e-6]
        if not rows: raise ValueError('Empty segment '+spec['id'])
        for i,r in enumerate(rows):
            r['segment_time_s']=r['timestamp_s']-rows[0]['timestamp_s']
            r['gap_before_s']=r['timestamp_s']-rows[i-1]['timestamp_s'] if i else 0
        bounds=phases(rows,spec['action'],cfg)
        flags=[]
        if max(r['gap_before_s'] for r in rows)>.15: flags.append('display_output_gap')
        if any(r['gt_valid'] and r['gt_elbow_deg']>110 for r in rows): flags.append('GT_elbow_above_110')
        if not bounds['return_confirmed']: flags.append('GT_return_not_confirmed')
        # combined_02/03 boundary is a shoulder-low split, not confirmed display zero.
        if spec['id'] in ('combined_02','combined_03'): flags.append('split_boundary_not_confirmed_stable_elbow_zero')
        manifest.append({**spec,**bounds,'frames':len(rows),'gt_pairs':sum(r['gt_valid'] for r in rows),'flags':flags})
        write_csv(dataset/spec['action']/(spec['id']+'.csv'),rows,FIELDS)
        plot_segment(rows,spec,plots/(spec['id']+'.png'))
        for phase in ('all','rise','fall'):
            selected=rows if phase=='all' else [r for r in rows if r['stage']==phase]
            for source_name in ('display','model'):
                for joint in ('shoulder','elbow'):
                    errors=[r[source_name+'_'+joint+'_deg']-r['gt_'+joint+'_deg'] for r in selected
                            if r['gt_valid'] and r[source_name+'_'+joint+'_deg'] is not None and r['gt_'+joint+'_deg'] is not None]
                    key=(spec['action'],phase,source_name,joint)
                    accum.setdefault(key,[]).extend(errors)
                    detail.append({'segment':spec['id'],'action':spec['action'],'phase':phase,'source':source_name,'joint':joint,**metrics(errors)})
    summary=[{'action':k[0],'phase':k[1],'source':k[2],'joint':k[3],**metrics(v)} for k,v in accum.items()]
    write_csv(results/'summary.csv',summary); write_csv(results/'per_segment.csv',detail)
    for phase in ('all','rise','fall'):
        table=[r for r in summary if r['phase']==phase]; write_csv(results/(phase+'_errors.csv'),table)
        fig,axs=plt.subplots(1,2,figsize=(11,4.8))
        for ax,action in zip(axs,('elbow','combined')):
            labels=[]; vals=[]
            for source_name in ('display','model'):
                for joint in ('shoulder','elbow'):
                    row=next(r for r in table if r['action']==action and r['source']==source_name and r['joint']==joint)
                    labels.append(source_name+'\n'+joint); vals.append(row['mae_deg'] if row['mae_deg'] is not None else math.nan)
            ax.bar(labels,vals,color=['#64748b','#2563eb','#94a3b8','#f59e0b']); ax.set_title(action); ax.set_ylabel('MAE (deg)'); ax.grid(axis='y',alpha=.2)
            for j,v in enumerate(vals):
                if math.isfinite(v): ax.text(j,v+.5,f'{v:.1f}',ha='center')
        fig.suptitle(phase+' | valid camera-paired frames; sources shown separately'); fig.tight_layout(); fig.savefig(plots/(phase+'_errors.png'),dpi=140); plt.close(fig)
    provenance={'source_files':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (rawpath,displaypath,gtpath)},'config':cfg,'segments':manifest,'robot_trajectory_ready':False}
    (dataset/'manifest.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    (results/'metrics.json').write_text(json.dumps({'summary':summary,'segments':detail},ensure_ascii=False,indent=2),encoding='utf-8')
    report=['# 肩肘日志分析结果','','6个单屈肘片段、3个肩肘联合片段。只使用第一份屈肘/联合日志；后来画圈日志不混入这两个动作数据集。','','平均误差为MAE（平均绝对误差），同时输出RMSE和有符号偏差。模型原值和显示值独立计算，未截断负值、未补空档。统计按有效配对帧加权，不是每次动作等权。','','## 阶段与限制','','全程为所选片段全部帧，包含保持、回位和等待。上升为显示驱动角超过10°到该次显示驱动峰值；单屈肘驱动为肘，联合为肩。下落独立用GT驱动角识别：峰值之后下降≥15°且未来0.25秒下降速度<-15°/s，直到GT驱动角稳定接近0。检测不到则标记无数据，不把保持衰减当回程。该规则会略晚于实际回程起点，阶段属于自动候选，边界可在config.json调整。','','GT在阶段识别时用±0.1秒中值，误差计算仍用原始日志里的滤波GT。GT不是独立实验室真值，保留所有valid帧，包括可疑大角度。无效和>75ms时间差不参与误差。此数据标定和评估来自同次录制，不能作为独立泛化性能。','']
    for phase,label in [('all','全程平均误差'),('rise','上升误差'),('fall','下落误差')]:
        report += ['## '+label,'','|动作|角度来源|肩MAE|肘MAE|肩/肘帧数|','|---|---|---|---|---|']
        for action in ('elbow','combined'):
            for source_name in ('display','model'):
                pair=[next(r for r in summary if r['action']==action and r['phase']==phase and r['source']==source_name and r['joint']==j) for j in ('shoulder','elbow')]
                fmt=lambda v:'无有效数据' if v is None else f'{v:.2f}°'
                report.append(f"|{'单屈肘' if action=='elbow' else '肩肘联合'}|{'显示值' if source_name=='display' else '模型原值'}|{fmt(pair[0]['mae_deg'])}|{fmt(pair[1]['mae_deg'])}|{pair[0]['n']}/{pair[1]['n']}|")
        report+=['',f'![{label}](plots/{phase}_errors.png)','']
    report+=['## 片段和质量标记','','|片段|原日志相对起止秒|下落起止秒|标记|','|---|---|---|---|']
    for m in manifest: report.append(f"|{m['id']}|{m['start_s']}–{m['end_s']}|{m['fall_start_s']}–{m['fall_end_s']}|{', '.join(m['flags']) or '无上述自动告警'}|")
    report+=['','## 分段曲线','']
    for m in manifest: report += [f"### {m['id']}",'',f"![{m['id']}](plots/{m['id']}.png)",'']
    (results/'REPORT.md').write_text('\n'.join(report),encoding='utf-8')
    print('\n'.join(report[:report.index('## 片段和质量标记')]))
    return summary,manifest

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(); parser.add_argument('--config',type=Path,default=BASE/'config.json')
    main(parser.parse_args().config)
