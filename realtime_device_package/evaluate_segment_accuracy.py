"""Descriptive paired-log errors, not independent sensor validation."""
import csv
import json
import math
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'offline_log_review_20261007'

def metrics(errors):
    if not errors: return {'n':0}
    ordered=sorted(abs(e) for e in errors)
    return {'n':len(errors),'mae_deg':round(statistics.mean(ordered),2),'rmse_deg':round(math.sqrt(statistics.mean(e*e for e in errors)),2),'bias_deg':round(statistics.mean(errors),2),'p95_abs_deg':round(ordered[int(.95*(len(ordered)-1))],2),'within_10_deg_pct':round(100*sum(e<=10 for e in ordered)/len(ordered),1)}

def number(row,key):
    try: return float(row[key])
    except (ValueError,TypeError,KeyError): return None

def main():
    review=json.loads((OUT/'segment_review.json').read_text(encoding='utf-8'))
    groups={}; segments=[]
    for item in review['segments']:
        rows=list(csv.DictReader((OUT/(item['id']+'.csv')).open(encoding='utf-8-sig')))
        kind=('first_single' if item['candidate_type']=='single_elbow' else 'first_combined') if item['log']=='realtime' else 'second_mixed'
        grouped=groups.setdefault(kind,{'frames':0,'gt_pairs':0,'GT_above_110':0,'display_elbow':[],'model_elbow':[],'model_shoulder':[],'display_shoulder':[],'display_hold':[],'model_hold':[],'display_home':[],'model_home':[],'display_mid':[],'model_mid':[],'display_elbow_GT_0_110':[],'model_elbow_GT_0_110':[]})
        local={k:[] for k in ('display_elbow','model_elbow','model_shoulder','display_shoulder','display_hold','model_hold','display_home','model_home')}
        paired=0
        for i,r in enumerate(rows):
            grouped['frames']+=1
            if r['gt_valid']!='True': continue
            ge=number(r,'gt_elbow_deg'); gs=number(r,'gt_shoulder_deg')
            if ge is None or gs is None: continue
            paired+=1; grouped['gt_pairs']+=1
            if ge>110: grouped['GT_above_110']+=1
            for field,gtval in [('display_elbow',ge),('model_elbow',ge),('display_shoulder',gs),('model_shoulder',gs)]:
                value=number(r,field+'_deg')
                if value is not None:
                    grouped[field].append(value-gtval); local[field].append(value-gtval)
            # Holding: GT elbow >=70, local 0.5s GT range <=5 degrees,
            # at least 5 paired samples; no elapsed output gap >0.15s.
            window=[q for q in rows[max(0,i-20):i+1] if number(q,'timestamp_s')>=number(r,'timestamp_s')-.5]
            valid=[q for q in window if q['gt_valid']=='True' and number(q,'gt_elbow_deg') is not None]
            vals=[number(q,'gt_elbow_deg') for q in valid]
            hold=(ge>=70 and len(vals)>=5 and max(vals)-min(vals)<=5 and number(valid[-1],'timestamp_s')-number(valid[0],'timestamp_s')>=.35 and max((number(b,'timestamp_s')-number(a,'timestamp_s') for a,b in zip(valid,valid[1:])),default=0)<=.15)
            category='hold' if hold else ('home' if abs(ge)<=5 and abs(gs)<=10 else 'mid' if 10<ge<70 else None)
            for source in ('display','model'):
                value=number(r,source+'_elbow_deg')
                if value is None: continue
                if category:
                    grouped[source+'_'+category].append(value-ge)
                    if source+'_'+category in local: local[source+'_'+category].append(value-ge)
                if 0<=ge<=110: grouped[source+'_elbow_GT_0_110'].append(value-ge)
        segments.append({'id':item['id'],'group':kind,'frames':len(rows),'paired_frames':paired,'gt_pair_pct':round(100*paired/len(rows),1),'metrics':{k:metrics(v) for k,v in local.items()},'notes':item['notes']})
    result={'interpretation':'frame-weighted error to nearest valid camera reference within 75ms; filtered GT, same-session calibration, descriptive only; holding is GT-local plateau, not user-confirmed intention','groups':{k:{a:(metrics(b) if isinstance(b,list) else b) for a,b in v.items()} for k,v in groups.items()},'segments':segments}
    (OUT/'accuracy.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 候选片段准确度分析','','这是对相机参考的帧级描述误差，不是独立测试集准确率。只纳入相机valid且时间差≤75ms的配对帧；未删掉负角或大误差。两侧零位和候选选择依赖显示值，会产生选择偏差。','','|分组|显示肘MAE/RMSE|模型肘MAE/RMSE|显示肩MAE|模型肩MAE|有效GT配对|','|---|---|---|---|---|---|']
    for k,g in result['groups'].items():
        lines.append(f"|{k}|{g['display_elbow']['mae_deg']} / {g['display_elbow']['rmse_deg']}°|{g['model_elbow']['mae_deg']} / {g['model_elbow']['rmse_deg']}°|{g['display_shoulder']['mae_deg']}°|{g['model_shoulder']['mae_deg']}°|{g['gt_pairs']}/{g['frames']}|")
    lines+=['','first_single为第一份6个单屈肘候选；first_combined为第一份2个联合候选区间（后者可能含多个动作）；second_mixed为第二份2个候选区间，尚未证实圆轨迹。','','保持定义：GT肘≥70°且最近0.5秒有效参考范围≤5°、跨度≥0.35秒、至少5帧、最大间隔≤0.15秒。该定义不等于你的主观保持时刻。回零定义：GT肘绝对值≤5°且GT肩绝对值≤10°。','','|分组|保持显示/模型MAE|回零显示/模型MAE|中间角显示/模型MAE|GT肘>110°帧数|','|---|---|---|---|---|']
    for k,g in result['groups'].items():
        def pair(cat): return f"{g['display_'+cat].get('mae_deg','无')} / {g['model_'+cat].get('mae_deg','无')}°"
        lines.append(f"|{k}|{pair('hold')}|{pair('home')}|{pair('mid')}|{g['GT_above_110']}|")
    lines+=['','完整帧数、偏差、95%绝对误差、±10°比例、逐段误差和GT限制至0～110°的敏感性结果见accuracy.json。敏感性结果不是修正后的真实准确度；GT异常姿态、滤波延迟、遮挡、同会话标定和显示空档仍然存在。不能从这些片段外推科研测试集性能。']
    (OUT/'ACCURACY.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(result['groups'],ensure_ascii=False,indent=2))

if __name__=='__main__': main()
