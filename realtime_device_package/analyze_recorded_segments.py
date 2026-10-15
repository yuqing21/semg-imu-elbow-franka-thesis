"""Read-only source-log analysis; exports candidates, never robot commands."""
import bisect
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / '.artifact_build/viewer_before_session_logging_20261007/logs'
OUT = ROOT / 'offline_log_review_20261007'

def read(path):
    result = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return result

def main():
    OUT.mkdir(exist_ok=True)
    refs = sorted([r for p in LOG.glob('ground_truth_*/reference.jsonl') for r in read(p)
                   if r.get('timestamp_s') is not None], key=lambda r:r['timestamp_s'])
    times = [r['timestamp_s'] for r in refs]
    def gt(t):
        i = bisect.bisect_left(times,t)
        choices = [refs[j] for j in (i-1,i) if 0 <= j < len(refs)]
        return min(choices,key=lambda r:abs(r['timestamp_s']-t)) if choices and min(abs(r['timestamp_s']-t) for r in choices)<=.075 else {}
    summaries=[]
    diagnostics=[]
    for name in ['realtime','realtime_20261007_182435_974904Z','realtime_20261007_183201_723108Z','realtime_20261007_183552_978586Z']:
        allrows=read(LOG/(name+'.display.jsonl'))
        model_rows={round(r['timestamp_s'],6):r.get('result',{}) for r in read(LOG/(name+'.jsonl')) if 'timestamp_s' in r}
        rows=[r for r in allrows if r.get('valid') is True and 'filtered_elbow_deg' in r]
        if not rows: continue
        origin=min(r['timestamp_s'] for r in allrows if 'timestamp_s' in r)
        # A zero interval must persist >=0.75 s, with no output gap >0.15 s.
        runs=[]; start=None
        for i,r in enumerate(rows):
            ok=-5<=r['filtered_elbow_deg']<=5
            contiguous=i==0 or r['timestamp_s']-rows[i-1]['timestamp_s']<=.15
            if start is not None and (not ok or not contiguous):
                if rows[i-1]['timestamp_s']-rows[start]['timestamp_s']>=.75: runs.append((start,i-1))
                start=None
            if ok and start is None: start=i
        if start is not None and rows[-1]['timestamp_s']-rows[start]['timestamp_s']>=.75: runs.append((start,len(rows)-1))
        diagnostics.append({'log':name,'valid_display_frames':len(rows),'span_s':rows[-1]['timestamp_s']-origin,'stable_zero_intervals':[[round(rows[a]['timestamp_s']-origin,3),round(rows[b]['timestamp_s']-origin,3)] for a,b in runs]})
        for (a,b),(c,d) in zip(runs,runs[1:]):
            chunk=rows[b:c+1]
            peak=max(chunk,key=lambda r:r['filtered_elbow_deg'])
            if peak['filtered_elbow_deg']<60: continue
            # Stable-zero crossings while GT elbow remains bent are false home.
            before=[gt(rows[j]['timestamp_s']) for j in range(a,b+1)]
            after=[gt(rows[j]['timestamp_s']) for j in range(c,d+1)]
            def median_gt(items,key):
                values=sorted(x[key] for x in items if x.get('valid') and x.get(key) is not None)
                return values[len(values)//2] if values else None
            gt_before=median_gt(before,'elbow_deg'); gt_after=median_gt(after,'elbow_deg')
            gap=max((y['timestamp_s']-x['timestamp_s'] for x,y in zip(chunk,chunk[1:])),default=0)
            validgt=[gt(r['timestamp_s']) for r in chunk]; validgt=[r for r in validgt if r.get('valid')]
            sid=f'{name}_segment_{sum(s["log"]==name for s in summaries)+1:02d}'
            shoulder=max(r['filtered_shoulder_deg'] for r in chunk)
            item={'id':sid,'log':name,'start_s':chunk[0]['timestamp_s'],'end_s':chunk[-1]['timestamp_s'],'start_relative_s':round(chunk[0]['timestamp_s']-origin,3),'end_relative_s':round(chunk[-1]['timestamp_s']-origin,3),'duration_s':round(chunk[-1]['timestamp_s']-chunk[0]['timestamp_s'],3),'display_elbow_peak_deg':round(peak['filtered_elbow_deg'],2),'display_elbow_min_deg':round(min(r['filtered_elbow_deg'] for r in chunk),2),'display_shoulder_peak_deg':round(shoulder,2),'model_elbow_peak_deg':round(max(r['model_elbow_deg'] for r in chunk),2),'gt_start_elbow_median_deg':gt_before,'gt_end_elbow_median_deg':gt_after,'gt_elbow_peak_deg':max((r['elbow_deg'] for r in validgt if r.get('elbow_deg') is not None),default=None),'max_output_gap_s':round(gap,3),'candidate_type':'single_elbow' if shoulder<25 else 'shoulder_involved','status':'candidate','notes':[]}
            if gt_before is not None and abs(gt_before)>15: item['notes'].append('start_display_zero_but_GT_not_home')
            if gt_after is not None and abs(gt_after)>15: item['notes'].append('end_display_zero_but_GT_not_home')
            if gap>.15: item['notes'].append('model_output_gap')
            if peak['filtered_elbow_deg']>120: item['notes'].append('peak_above_expected_90')
            if not validgt: item['notes'].append('no_valid_GT')
            if item['gt_elbow_peak_deg'] is not None and item['gt_elbow_peak_deg']>120: item['notes'].append('GT_peak_above_expected_90_check_pose')
            if item['duration_s']>30: item['notes'].append('long_interval_may_contain_multiple_actions')
            item['status']='review_required' if item['notes'] else 'candidate'
            summaries.append(item)
            exported=[]
            for r in chunk:
                ref=gt(r['timestamp_s'])
                model=model_rows.get(round(r['timestamp_s'],6),{})
                exported.append({'timestamp_s':r['timestamp_s'],'segment_time_s':r['timestamp_s']-chunk[0]['timestamp_s'],'phase':r.get('phase'),'display_shoulder_deg':r['filtered_shoulder_deg'],'display_elbow_deg':r['filtered_elbow_deg'],'calibrated_elbow_deg':r.get('calibrated_elbow_deg'),'model_elbow_deg':r.get('model_elbow_deg'),'model_shoulder_deg':model.get('shoulder_deg'),'gt_valid':ref.get('valid',False),'gt_shoulder_deg':ref.get('shoulder_deg') if ref.get('valid') else None,'gt_elbow_deg':ref.get('elbow_deg') if ref.get('valid') else None})
            with (OUT/(sid+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(exported[0])); writer.writeheader(); writer.writerows(exported)
        if name in ('realtime','realtime_20261007_183552_978586Z'):
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,axes=plt.subplots(2,1,figsize=(15,7),sharex=True)
            x=[]; y=[]; shoulder=[]
            for i,r in enumerate(rows):
                if i and r['timestamp_s']-rows[i-1]['timestamp_s']>.15:
                    x.append(math.nan); y.append(math.nan); shoulder.append(math.nan)
                x.append(r['timestamp_s']-origin); y.append(r['filtered_elbow_deg']); shoulder.append(r['filtered_shoulder_deg'])
            axes[0].plot(x,y,label='Displayed elbow',lw=1)
            axes[0].axhspan(-5,5,color='green',alpha=.15); axes[0].axhline(90,color='gray',ls='--')
            axes[1].plot(x,shoulder,label='Displayed shoulder',lw=1)
            gr=[r for r in refs if rows[0]['timestamp_s']<=r['timestamp_s']<=rows[-1]['timestamp_s']]
            for ax,key in zip(axes,('elbow_deg','shoulder_deg')):
                ax.plot([r['timestamp_s']-origin for r in gr],[r.get(key) if r.get('valid') and r.get(key) is not None else math.nan for r in gr],label='Camera GT',alpha=.65,lw=.8)
                for s in [s for s in summaries if s['log']==name]:
                    ax.axvspan(s['start_relative_s'],s['end_relative_s'],alpha=.08,color='orange')
                ax.legend(); ax.set_ylabel('degrees'); ax.grid(alpha=.2)
            axes[-1].set_xlabel('seconds from first timestamp in display log')
            fig.suptitle(name+' | gaps are not interpolated; shaded regions are candidates')
            fig.tight_layout(); fig.savefig(OUT/(name+'_overview.png'),dpi=140); plt.close(fig)
    report={'method':'display zero [-5,5] lasting >=0.75s; adjacent zero intervals with peak >=60; GT flags do not overwrite data','robot_trajectory_ready':False,'diagnostics':diagnostics,'segments':summaries}
    (OUT/'segment_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 日志动作候选整理','', '原始日志未改动，程序未修改。这里是候选片段，不是Gazebo关节指令。', '', '时间为相对各自display日志第一个时间戳的秒数。零位要求显示肘角−5～5°连续至少0.75秒；候选区间最高显示肘角至少60°。负角、保持衰减均保留，不截断。', '', '第一份realtime为多次单屈肘及肩肘联合；183552是随后画圈录制，但仅凭肩肘角不能证明完整圆轨迹。另两份短日志无满足条件的稳定显示零位，因此不强行选段。', '', '|片段|相对起止秒|显示肘峰值|显示肘最小值|模型肘峰值|显示肩峰值|需复核事项|','|---|---|---|---|---|---|---|']
    for s in summaries:
        lines.append(f"|{s['id']}|{s['start_relative_s']}–{s['end_relative_s']}|{s['display_elbow_peak_deg']}|{s['display_elbow_min_deg']}|{s['model_elbow_peak_deg']}|{s['display_shoulder_peak_deg']}|{', '.join(s['notes']) or '无上述自动告警（不等于确认准确）'}|")
    lines += ['', 'single_elbow分类依据显示肩峰值<25°，是启发式候选分类。肩肘联合应取CSV中的model_shoulder_deg及model_elbow_deg；单屈肘取display_elbow_deg。GT异常峰值须结合视频检查，不能当绝对真值直接覆盖。', '', '长区间可能含多个动作；模型输出空档不能视为连续轨迹。没有两侧稳定零位的尾段不在完整候选列表内。此阶段没有平滑、补点、90°强制缩放或机器人关节映射。']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
