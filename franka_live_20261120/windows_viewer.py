"""Original Windows input UI + opt-in remote telemetry; robot motion remains separate."""
import os
from pathlib import Path
import sys
import time
import math
import json
from datetime import datetime,timezone
from one_button import ActionFlow,SingleElbowFlow,source_is_neutral
from voice_cues import VoiceCues
from collections import OrderedDict
import tkinter as tk
from tkinter import ttk,messagebox
from network_sender import Sender
from experiment_mapping import ExperimentMapping,MappingComparison,SINGLE,COMBINED,DIRECT,RELATIVE

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'realtime_device_package'))
from realtime_viewer import RealtimeViewer,MODEL_CONTEXT_FRAMES,POSE_SETTLING_SECONDS,CAPTURE_SECONDS
from elbow_calibration import summarize_anchor,TwoPointElbowCalibration
from dynamic_reference import select_dynamic_ninety
from manual_reference import LinuxViewer
from camera_reference import capture_start_reference


class NetworkViewer(RealtimeViewer):
    def __init__(self,root):
        self.sender=Sender()
        self.active_mapping=None;self.active_reference=None;self.mapping_cache=OrderedDict();self.settings_widgets=[]
        self.auto_flow=None;self.last_gt=None;self.last_mapped=None;self.zero_only_ready=False
        self.camera_zero=None
        self.voice=VoiceCues();self.last_voice_state=None
        super().__init__(root)
        self.root.title('FR3实时输入 · 最简演示 · J4肩/J6肘')
        self.begin_action_button.configure(text='开始跟随（标定后）')
        self.network_status=tk.StringVar(value='正在连接控制电脑，只发送角度')
        ttk.Label(root,textvariable=self.network_status).pack(side='bottom',fill='x')
        self.experiment_var=tk.StringVar(value='单独屈肘：标定显示值' if os.environ.get('FRANKA_EXPERIMENT_MODE')==SINGLE else '肩肘联合：模型原值')
        self.combined_zero_var=tk.StringVar(value='减本次0°参考：增益1')
        self.reference_var=tk.StringVar(value='相机动态90°' if os.environ.get('REFERENCE_MODE','camera')=='camera' else '人工确认90°')
        self.single_duration_var=tk.StringVar(value='一次屈肘后结束')
        self.finish_policy_value=tk.StringVar()
        self.camera_reference_value=tk.StringVar(value='相机相对肘角：等待自动记录伸直起点；原始读数保留')
        self.mapping_value=tk.StringVar(value='映射目标：等待校准')
        self.mapping_gt=tk.StringVar(value='映射与相机误差：等待参考')
        self.formula_value=tk.StringVar()
        self.robot_value=tk.StringVar(value='实机反馈：未连接；此窗口不会自动启动机器人')
        before=root.winfo_children()[0]
        bar=ttk.LabelFrame(root,text='实验设置（开始采集后锁定，换模式需停止并新建一轮）')
        bar.pack(side='top',fill='x',padx=20,pady=5,before=before)
        for col,(label,var,values,width) in enumerate([
            ('动作模式',self.experiment_var,['单独屈肘：标定显示值','肩肘联合：模型原值'],27),
            ('联合零位处理',self.combined_zero_var,['原值直映：有偏置时拒绝开始','减本次0°参考：增益1'],30),
            ('90°参考',self.reference_var,['相机动态90°','人工确认90°'],19)]):
            ttk.Label(bar,text=label).grid(row=0,column=col*2,padx=5)
            combo=ttk.Combobox(bar,textvariable=var,values=values,state='readonly',width=width)
            combo.grid(row=0,column=col*2+1,padx=5,pady=4);combo.bind('<<ComboboxSelected>>',self.settings_changed)
            self.settings_widgets.append(combo)
        ttk.Label(bar,textvariable=self.formula_value).grid(row=1,column=0,columnspan=6,sticky='w',padx=8)
        ttk.Label(bar,textvariable=self.mapping_value).grid(row=2,column=0,columnspan=3,sticky='w',padx=8)
        ttk.Label(bar,textvariable=self.mapping_gt).grid(row=2,column=3,columnspan=3,sticky='w',padx=8)
        ttk.Label(bar,textvariable=self.robot_value).grid(row=3,column=0,columnspan=6,sticky='w',padx=8)
        self.top_start_button=ttk.Button(bar,text='▶ 一键准备联合动作（下垂置零）',command=self.start,style='Accent.TButton')
        self.top_start_button.grid(row=4,column=0,columnspan=3,sticky='ew',padx=8,pady=8)
        self.top_stop_button=ttk.Button(bar,text='■ 安全停止',command=self.stop,state='disabled')
        self.top_stop_button.grid(row=4,column=3,columnspan=2,sticky='ew',padx=8,pady=8)
        self.finish_demo_button=ttk.Button(bar,text='结束动作并回零',command=self.finish_demo,state='disabled')
        self.finish_demo_button.grid(row=4,column=5,sticky='ew',padx=8,pady=8)
        ttk.Label(bar,text='正式动作结束方式').grid(row=5,column=0,padx=5,sticky='w')
        self.single_duration_combo=ttk.Combobox(bar,textvariable=self.single_duration_var,
            values=['一次屈肘后结束','20秒','60秒','120秒','手动结束'],state='disabled',width=16)
        self.single_duration_combo.grid(row=5,column=1,padx=5,sticky='w')
        ttk.Label(bar,textvariable=self.finish_policy_value).grid(row=5,column=2,columnspan=4,sticky='w')
        ttk.Label(bar,textvariable=self.camera_reference_value,font=('Microsoft YaHei UI',13,'bold')).grid(row=6,column=0,columnspan=6,padx=8,pady=4,sticky='w')
        ttk.Label(bar,textvariable=self.calibration_var,font=('Microsoft YaHei UI',13,'bold')).grid(row=7,column=0,columnspan=6,padx=8,pady=4,sticky='w')
        self.settings_changed()
        self.duration_var.set('3600')
        self.output_var.set(str(ROOT/'logs/windows_live.jsonl'))
        self.root.after(250,self.poll_network)

    def selected_mapping(self):
        return ExperimentMapping(SINGLE if self.experiment_var.get().startswith('单独') else COMBINED,
            RELATIVE if self.combined_zero_var.get().startswith('减') else DIRECT)

    def settings_changed(self,event=None):
        profile=self.selected_mapping()
        if profile.mode==SINGLE:
            text='单屈肘一键：先标定，再正式做一次；只有J6跟随校准肘角，J4固定；相机仅辅助标定、结束判定和录像。'
            if self.single_duration_var.get()=='由操作者结束':self.single_duration_var.set('一次屈肘后结束')
            self.finish_policy_value.set('标定一次 → 放下 → 听到正式开始后再屈肘一次 → 放下稳定，自动收尾保存')
        elif profile.combined_zero==DIRECT:
            text='联合：模型肘角原值直映；下垂若超±5°则等待，不自动扣偏移。'
        else:text='联合增量：模型原值减本次静止基准，增益1；控制端1.5°去抖，准备完自动跟随。'
        if profile.mode==COMBINED:
            self.single_duration_var.set('由操作者结束')
            self.finish_policy_value.set('下垂准备 → 肩肘跟随；操作者结束接收后执行队尾、回零和保存，无90°增益校准')
        self.formula_value.set(text)
        self.action_var.set('quzhou_live' if profile.mode==SINGLE else 'jianzhou_live')
        label='一键准备联合动作（下垂置零）' if profile.mode==COMBINED else '一键准备单屈肘（语音0/90°标定）'
        self.start_button.configure(text=label)
        self.top_start_button.configure(text='▶ '+label)
        self.single_duration_combo.configure(state='readonly' if profile.mode==SINGLE else 'disabled')
        if profile.mode==SINGLE and self.gt_process is None:
            self.gt_value.set('相机自动记录伸直起点，用相对90°参考；原始角度与RGB保留')
        self.capture_ninety_button.configure(text=self.reference_var.get())
        self.settings_widgets[1].configure(state='readonly' if profile.mode==COMBINED else 'disabled')
        self.settings_widgets[2].configure(state='disabled' if profile.mode==COMBINED else 'readonly')

    def start(self):
        if self.process is not None or self.exporting_log:return
        self.active_mapping=self.selected_mapping()
        single_seconds=None
        one_repetition=False
        if self.active_mapping.mode==SINGLE:
            value=self.single_duration_var.get()
            if value not in ('一次屈肘后结束','20秒','手动结束','60秒','120秒'):
                messagebox.showerror('结束方式无效','请选择一次屈肘后结束、固定时长或手动结束');return
            one_repetition=value=='一次屈肘后结束'
            single_seconds=None if value in ('手动结束','一次屈肘后结束') else float(value[:-1])
            if one_repetition and self.reference_var.get()!='相机动态90°':
                messagebox.showerror('需要相机','一次动作自动结束需要相机确认回落，避免肌电掉角误判。请选择相机动态90°。');return
            if self.reference_var.get()=='人工确认90°' and not messagebox.askyesno('人工90°参考',
                '请选择有相机的自动参考，或提前准备量角器/直角参照。\n人工模式按语音屈肘至外部确认90°，模型读数不能作为参考。是否已准备好？'):return
        self.active_reference='no_camera_zero_or_gate' if self.active_mapping.mode==COMBINED else self.reference_var.get()
        self.mapping_cache.clear()
        self.zero_only_ready=False;self.last_mapped=None;self.last_gt=None;self.imu_zero_vector=None
        self.camera_zero=None
        self.camera_reference_value.set('相机相对肘角：等待自动记录伸直起点；原始读数保留')
        self.auto_flow=None
        self.auto_camera_attempted=False
        self.last_voice_state=None
        # Each trial gets independent source/video files; never overwrite a previous trial.
        stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')
        self.output_var.set(str(ROOT/'logs'/f'{self.action_var.get()}_{stamp}.jsonl'))
        self.sender.new_trial()
        if self.active_mapping.mode==SINGLE:self.duration_var.set('600')
        super().start()
        if self.process is None:self.active_mapping=None;return
        self.auto_flow=(SingleElbowFlow(time.monotonic(),record_seconds=single_seconds,one_repetition=one_repetition)
                        if self.active_mapping.mode==SINGLE else ActionFlow(time.monotonic(),auto_finish=False))
        self._stop_gt()
        if self.gt_process is not None and self.gt_process.poll() is None:
            self.status_var.set('等待上次相机退出后自动重新连接')
        else:
            self.auto_camera_attempted=True;self._start_gt()
        for widget in self.settings_widgets:widget.configure(state='disabled')
        self.single_duration_combo.configure(state='disabled')
        configuration=dict(self.active_mapping.describe(),reference_mode=self.active_reference,
                           camera_zero_applied=False,camera_gates_robot=False,
                           robot_increment_hysteresis_deg=1.5,robot_increment_zero_band_deg=1.,
                           robot_target_semantics='fixed_robot_zero_plus_session_relative_offset_not_integrated_differences')
        configuration.update(one_button_preparation=True,automatic_finish_seconds=single_seconds,
                             camera_reference_basis='camera_start_relative' if self.active_mapping.mode==SINGLE and self.active_reference=='相机动态90°' else 'original',
                             camera_required_for_ninety_reference=self.active_mapping.mode==SINGLE and self.active_reference=='相机动态90°',
                             end_requires_explicit_confirmation=single_seconds is None and not one_repetition,
                             automatic_finish_repetitions=1 if one_repetition else None,
                             completion_reference='camera_relative_cycle_and_decoded_neutral' if one_repetition else None,
                             incomplete_repetition_timeout_seconds=120 if one_repetition else None)
        if self.session_log:
            self.session_log.metadata['experiment_mapping']=configuration
            self.session_log._manifest('recording')
        self._write_display_log(dict(event='experiment_configuration',timestamp_s=time.monotonic(),**configuration))

    def poll_network(self):
        self.network_status.set(self.sender.status)
        if self.last_gt is not None:self._show_camera_relative(self.last_gt)
        busy=self.process is not None or self.exporting_log
        self.top_start_button.configure(state='disabled' if busy else 'normal')
        self.top_stop_button.configure(state='normal' if self.process is not None else 'disabled')
        self.finish_demo_button.configure(state='normal' if self.phase=='running' and self.sender.controller_state=='following' else 'disabled')
        feedback=getattr(self.sender,'feedback',None)
        if feedback and time.monotonic()-getattr(self.sender,'feedback_received',0)<.5:
            sh=math.degrees(feedback['actual_j4_rad']-feedback['zero_j4_rad'])
            el=math.degrees(feedback['actual_j6_rad']-feedback['zero_j6_rad'])
            t_sh=math.degrees(feedback['target_j4_rad']-feedback['zero_j4_rad'])
            t_el=math.degrees(feedback['target_j6_rad']-feedback['zero_j6_rad'])
            self.robot_value.set(f'实机增量反馈：肩 {sh:.1f}° / 肘 {el:.1f}°；限幅后目标：肩 {t_sh:.1f}° / 肘 {t_el:.1f}°')
        else:self.robot_value.set('实机反馈：未连接或过期，不沿用旧反馈')
        if self.process is None and not self.exporting_log:
            for widget in self.settings_widgets:widget.configure(state='readonly')
            if self.selected_mapping().mode==SINGLE:self.settings_widgets[1].configure(state='disabled')
            else:self.settings_widgets[2].configure(state='disabled')
            self.single_duration_combo.configure(state='readonly' if self.selected_mapping().mode==SINGLE else 'disabled')
        self._automatic_tick()
        self.root.after(100,self.poll_network)

    def _automatic_tick(self):
        flow=self.auto_flow
        if flow is None or self.process is None or self.phase=='stopping':return
        now=time.monotonic()
        finish_request=Path(self.output_var.get()).with_suffix('.finish')
        if self.phase=='running' and self.sender.controller_state=='following' and finish_request.exists():
            finish_request.unlink();self.finish_demo()
        if flow.stage in ('walk','zeroing') and (self.gt_process is None or self.gt_process.poll() is not None):
            if not getattr(self,'auto_camera_attempted',False):
                self.auto_camera_attempted=True;self._start_gt()
        row=self.last_mapped or {}
        fresh_row=0<=now-row.get('timestamp_s',0)<.25 and row.get('mapping_valid') is True
        neutral=source_is_neutral(row,now)
        single=self.active_mapping.mode==SINGLE
        if single:
            # Mapping locks the shoulder; readiness must still check the actual
            # upper-arm tilt instead of accepting that synthetic zero as posture.
            tilt=row.get('filtered_shoulder_deg')
            neutral=neutral and type(tilt) in (int,float) and math.isfinite(tilt) and abs(tilt)<=5
        feedback=self.sender.feedback or {}
        fresh_robot=0<=now-self.sender.controller_received<.5
        state=self.sender.controller_state if fresh_robot else None
        robot_ready=(state=='holding_zero_waiting_windows' and bool(feedback)
                     and abs(feedback['actual_j4_rad']-feedback['zero_j4_rad'])<.001
                     and abs(feedback['actual_j6_rad']-feedback['zero_j6_rad'])<.001)
        motion=(fresh_row and max(abs(row.get('mapping_shoulder_deg',0)),abs(row.get('mapping_elbow_deg',0)))>10)
        extra={}
        if single:
            gt=self.last_gt or {}
            if self.active_reference=='相机动态90°' and self.elbow_zero_anchor is not None and self.camera_zero is None:
                self._capture_camera_start(now)
            extra=dict(reference_ready=self.active_reference=='人工确认90°' or
                       (self.camera_zero is not None and gt.get('valid') is True and 0<=now-gt.get('timestamp_s',0)<.5),
                       ninety_ready=self.elbow_calibration is not None,
                       calibration_failed=flow.stage in ('ninety_prepare','ninety_move') and
                       self.phase=='calibration_ninety_ready' and not getattr(self,'dynamic_ninety',False))
            if gt.get('valid') is True and self.camera_zero is not None and type(gt.get('elbow_deg')) in (int,float):
                extra.update(camera_relative_elbow=gt['elbow_deg']-self.camera_zero.elbow_deg,
                             camera_timestamp=gt.get('timestamp_s'))
        recording_before=getattr(flow,'record_started',None)
        action=flow.tick(now,imu_ready=self.phase=='calibration_zero_ready',
                         zero_ready=self.elbow_zero_anchor is not None if single else self.zero_only_ready,
                         neutral=neutral,robot_ready=robot_ready,controller_state=state,motion=motion,**extra)
        if single and recording_before is None and flow.record_started is not None:
            self._write_display_log(dict(event='formal_recording_started',timestamp_s=now,
                controller_confirmed_following=True,automatic_finish_seconds=flow.record_seconds,
                automatic_finish_repetitions=1 if flow.one_repetition else None))
        if action=='start_imu':
            self.phase='zeroing';self.zero_samples.clear();self.orientation_samples.clear();self.zero_started_timestamp=None
            self.preparation_started_wall=now
        elif action=='capture_zero':
            self.phase='capture_zero';self.capture_after_timestamp=now;self.capture_samples.clear()
        elif action=='capture_ninety':
            self._begin_automatic_ninety(now)
        elif action=='start_stream':
            self.phase='running';self.preparation_started_wall=None
            self.action_started_wall=now;self.action_started_timestamp=now
            if self.session_log:self.session_log.begin_segment(self.action_var.get(),now,automatic=True)
            self._write_display_log(dict(event='action_start',timestamp_s=now,calibration_revision=self.calibration_revision,zero_only=not single))
        elif action=='seal':
            self.sender.seal(return_to_zero=True);self.phase='draining';self.preparation_started_wall=None
            self._write_display_log(dict(event='trajectory_sealed',timestamp_s=now,terminal_robot_zero_appended=True,
                finish_reason=getattr(flow,'finish_reason',None),
                camera_peak_relative_deg=getattr(flow,'rep_peak_deg',None),
                decoded_motion_seen=getattr(flow,'decoded_motion_seen',None)))
        elif action=='finish_warning':
            self.voice.say('十秒后结束接收，请放下手臂。机器人会执行剩余轨迹后回零。')
        elif action=='complete':
            self.sender.finish_completed();super().stop();self._stop_gt()
            self.status_var.set('未检测到完整屈肘，本轮已收尾回零并保存，不能算动作成功'
                if getattr(flow,'finish_reason',None)=='incomplete_repetition_timeout' else
                '相机检测到动作，但模型未解码出明显运动；本轮已收尾保存，不能算跟随成功'
                if single and flow.one_repetition and not flow.decoded_motion_seen else
                '轨迹已完成并回到机器人0位，正在保存RGB和日志')
        elif action=='abort':
            self._write_display_log(dict(event='automatic_abort',timestamp_s=now,
                reason='controller_terminal_or_stale_status',controller_state=state,
                preparation_failure=getattr(flow,'failure_reason',None),
                controller_status_age_s=now-self.sender.controller_received))
            self.stop();self._stop_gt();self.status_var.set('控制端停止或故障；本轮取消，不自动重启')
        labels={'walk':f'请回到相机前，右臂自然下垂伸直 · {max(0,math.ceil(flow.until-now))}秒后自动置零',
                'zeroing':'保持下垂伸直：正在置零IMU；相机仅录像，无需置零',
                'anchor':'保持下垂伸直：记录模型0°参考，不做90°增益校准',
                'ready':'保持下垂：等待有效IMU、模型及机器人0位反馈；相机不限制启动',
                'countdown':f'保持下垂 · {max(0,math.ceil(flow.until-now))}秒后开始发送',
                'stream':'演示跟随中：做完点击“结束动作并回零”；安全停止会取消队尾' if state=='following' else '保持下垂：等待机器人确认跟随',
                'drain':'人体动作已结束：机器人按顺序执行队尾，请等待完成'}
        if single:
            labels.update(anchor='保持下垂伸直：自动记录肘0°参考',
                reference_wait='保持伸直下垂：自动记录相机起点，机器人不跟随校准动作',
                ninety_prepare=f'保持下垂伸直 · {max(0,math.ceil(flow.until-now))}秒后按提示屈肘',
                ninety_move='看相机相对肘角抬到90°后正常放下；相对85～95°自动记录',
                ready='请回到下垂伸直，等待标定后肘角接近0°及机器人零位反馈')
            if flow.stage=='stream' and state=='following' and flow.record_seconds is not None:
                remaining=max(0,math.ceil(flow.record_seconds-(now-flow.record_started)))
                labels['stream']=f'正式屈肘：剩余{remaining}秒；到时自动执行队尾、回零并保存'
            if flow.stage=='stream' and state=='following' and flow.one_repetition:
                labels['stream']=('现在做正式屈肘一次；标定动作不回放，尚未检测到正式抬起'
                    if flow.rep_stage=='waiting_flexion' else
                    '已检测到正式抬起；放下到起点并稳定1.5秒，自动收尾、回零和保存')
            if flow.stage=='drain' and flow.finish_reason=='incomplete_repetition_timeout':
                labels['drain']='120秒内未检测到完整屈肘，本轮不算成功；正在执行队尾并回零'
        if flow.stage in labels:self.calibration_var.set(labels[flow.stage])
        cue=(flow.stage,state=='following')
        if cue!=self.last_voice_state:
            spoken={'walk':'请回到相机前，右臂自然下垂伸直。十五秒后开始置零。',
                    'zeroing':'开始置零，请保持下垂伸直不动。',
                    'anchor':'正在记录零位，请继续保持不动。',
                    'countdown':'三秒后准备发送，请保持伸直。',
                    'stream':'现在开始肩肘联合动作。做完后点击结束动作并回零。' if state=='following' else '请保持下垂，等待机器人确认。',
                    'drain':'动作已记录。请等待机器人走完剩余轨迹。',
                    'done':'机器人轨迹已完成，正在保存录像。',
                    'failed':'本轮已停止，请查看错误信息。'}
            if single:
                end=('请再做一次正式屈肘，然后放下伸直并保持。检测到回位后自动收尾，不用碰电脑。' if flow.one_repetition else
                     '做完后点击结束动作并回零。' if flow.record_seconds is None
                     else f'{flow.record_seconds:g}秒后自动结束接收并回零。')
                spoken.update(reference_wait='请保持下垂伸直，正在记录相机起点。',
                    ninety_prepare='伸直不动，五秒后屈肘。',
                    ninety_move='现在看相机相对肘角，抬到九十度后正常放下。',
                    ready='参考已记录，请伸直下垂，等待机器人就绪。',
                    stream=('现在开始单独屈肘动作，上臂保持下垂。'+end) if state=='following' else '请保持下垂，等待机器人确认。')
            if flow.stage in spoken:self.voice.say(spoken[flow.stage])
            self.last_voice_state=cue
        self._update_calibration_buttons()

    def _capture_camera_start(self,now):
        reference=capture_start_reference(self.gt_matcher.samples,self.capture_after_timestamp+POSE_SETTLING_SECONDS,now)
        if reference is None:return
        self.camera_zero=reference
        if isinstance(self.gt_matcher,MappingComparison):self.gt_matcher.camera_zero=reference
        record=dict(event='camera_start_reference',timestamp_s=now,reference=reference.as_record())
        self._write_display_log(record)
        if self.session_log is not None:
            self.session_log.metadata['camera_start_reference']=reference.as_record()
            self.session_log._manifest('recording')
        if self.gt_output_dir is not None:
            output=Path(self.gt_output_dir)/'camera_relative_reference.json'
            temporary=output.with_suffix('.tmp')
            temporary.write_text(json.dumps(reference.as_record(),ensure_ascii=False,indent=2),encoding='utf-8')
            temporary.replace(output)
        self._show_camera_relative(self.last_gt or {})

    def _show_camera_relative(self,sample):
        original=sample.get('elbow_deg')
        timestamp=sample.get('timestamp_s')
        if type(timestamp) not in (int,float) or not 0<=time.monotonic()-timestamp<=.5:
            self.camera_reference_value.set('相机相对肘角：参考已过期，等待新帧');return
        if not sample.get('valid') or type(original) not in (int,float) or not math.isfinite(original):
            self.camera_reference_value.set('相机相对肘角：当前无有效参考');return
        if self.camera_zero is None:
            self.camera_reference_value.set(f'相机原始肘角 {original:.1f}° · 等待记录伸直起点');return
        relative=original-self.camera_zero.elbow_deg
        self.camera_reference_value.set(f'相机相对肘角 {relative:.1f}° / 目标90° · 原始 {original:.1f}° · 起点 {self.camera_zero.elbow_deg:.1f}°')

    def _begin_automatic_ninety(self,now):
        # The flow has already checked the selected reference. No modal dialog
        # is opened once the wearer has walked away from the computer.
        self.elbow_calibration=None;self.dynamic_ninety=True;self.dynamic_pairs=[];self.capture_samples.clear()
        self.capture_after_timestamp=now;self.dynamic_start=now+POSE_SETTLING_SECONDS
        self.dynamic_end=self.dynamic_start+20.;self.phase='capture_ninety';self.elbow_filter.reset()
        self.dynamic_shoulder_field=None
        self.dynamic_elbow_field='gt_elbow_relative_deg' if self.active_reference=='相机动态90°' else 'gt_elbow_deg'
        self.dynamic_result_max_age_ms=250.
        self.auto_ninety_observed=False;self.last_ninety_candidate=None
        source='camera_confirmed_dynamic' if self.active_reference=='相机动态90°' else 'user_confirmed_dynamic_peak_no_camera'
        self._write_display_log(dict(event='calibration_capture_start',reference_deg=90,
            reference_source=source,timestamp_s=now,sampling_start_s=self.dynamic_start,
            sampling_end_s=self.dynamic_end,gt_band_deg=[85,95] if source=='camera_confirmed_dynamic' else None,
            upper_arm_reference='record_only_fixed_robot_shoulder',upper_arm_max_deg=None,
            maximum_result_age_ms=self.dynamic_result_max_age_ms,
            automatic_capture_on_camera90=True,hold_required=False,
            camera_elbow_reference_field=self.dynamic_elbow_field,
            camera_start_reference=self.camera_zero.as_record() if self.camera_zero else None,
            automatic=True))

    def _update_calibration_buttons(self):
        super()._update_calibration_buttons()
        if self.auto_flow is not None:
            for button in (self.capture_zero_button,self.capture_ninety_button,self.begin_action_button,self.skip_calibration_button):
                button.configure(state='disabled')

    def finish_demo(self):
        if self.phase!='running' or self.auto_flow is None or self.sender.controller_state!='following':return
        self.sender.seal(return_to_zero=True);self.auto_flow.stage='drain';self.phase='draining'
        self.preparation_started_wall=None
        self._write_display_log(dict(event='manual_demo_finish',timestamp_s=time.monotonic(),terminal_robot_zero_appended=True))

    def _handle_message(self,message):
        if message.get('event')=='worker_exit':
            result=super()._handle_message(message)
            self.calibration_var.set('本轮采集已结束，当前不在跟随；重新开始需点击一键准备')
            return result
        if message.get('event')=='gt_sample':
            self.last_gt=dict(message);self._show_camera_relative(message)
        if self.auto_flow is not None:
            if message.get('event')=='start':
                super()._handle_message(message)
                if self.auto_flow.stage=='walk':self.phase='automatic_wait'
                return
            if self.phase=='automatic_wait' and 'result' in message:return
            if self.phase in ('automatic_ready_wait','draining') and 'result' in message:
                phase=self.phase;self.phase='calibration_ninety_ready'
                try:return super()._handle_message(message)
                finally:self.phase=phase
        return super()._handle_message(message)

    def _write_display_log(self,record):
        record=dict(record)
        if 'valid' in record and not record.get('event') and self.active_mapping is not None:
            if self.auto_flow is not None and self.zero_only_ready:
                record['calibration_revision']=self.calibration_revision
                if self.auto_flow.stage=='drain':record['phase']='draining'
            zero=self.elbow_zero_anchor.model_deg if self.elbow_zero_anchor else None
            record.update(self.active_mapping.apply(record,zero),mapping_reference_mode=self.active_reference)
            self.last_mapped=dict(record)
            timestamp=record.get('timestamp_s')
            if timestamp is not None:
                self.mapping_cache[timestamp]=dict(record)
                while len(self.mapping_cache)>1000:self.mapping_cache.popitem(last=False)
            if hasattr(self,'mapping_value'):
                if record.get('mapping_valid'):
                    self.mapping_value.set(f"本次相对增量：肩 {record['mapping_shoulder_deg']:.1f}° / 肘 {record['mapping_elbow_deg']:.1f}° · 静止模型基准 {zero:.1f}°；控制端另做去抖与限幅")
                else:self.mapping_value.set('映射目标：等待有效校准/数据')
        super()._write_display_log(record)
        self.sender.submit(record,self.session_demo,
            shoulder_zeroed=getattr(self,'imu_zero_vector',None) is not None,
            elbow_calibrated=self.elbow_calibration is not None,elbow_zero_ready=self.zero_only_ready)

    def _begin_dynamic_ninety(self):
        if (self.active_reference or self.reference_var.get())=='人工确认90°':return LinuxViewer._begin_dynamic_ninety(self)
        return super()._begin_dynamic_ninety()

    def _collect_capture(self,message):
        if (self.active_reference or self.reference_var.get())=='人工确认90°' and self.phase=='capture_ninety' and self.dynamic_ninety:
            return LinuxViewer._collect_capture(self,message)
        result=self._collect_automatic_zero(message) if self.auto_flow is not None and self.phase=='capture_zero' else super()._collect_capture(message)
        if (self.auto_flow is not None and self.active_mapping.mode==COMBINED
            and self.elbow_zero_anchor is not None and not self.zero_only_ready):
            self.zero_only_ready=True;self.calibration_revision+=1;self.phase='automatic_ready_wait'
            record=dict(event='combined_zero_only_calibration',timestamp_s=time.monotonic(),
                        model_zero_deg=self.elbow_zero_anchor.model_deg,calibration_revision=self.calibration_revision,
                        gain=1.,ninety_reference_used=False,**self.active_mapping.describe())
            self._write_display_log(record)
            self.display_log_path.with_suffix('.calibration.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        return result

    def _collect_automatic_zero(self,message):
        timestamp=float(message['timestamp_s'])
        if timestamp<self.capture_after_timestamp+POSE_SETTLING_SECONDS:return
        result=message.get('result',{});features=message.get('features',{})
        gyro=[features.get(f'gyro_{a}_deg_s_2') for a in 'xyz']
        acc=[features.get(f'acc_{a}_m_s2_2') for a in 'xyz']
        values=gyro+acc
        source_age=time.monotonic()-timestamp
        reason=None
        if not result.get('valid') or int(result.get('buffer_frames',0))<MODEL_CONTEXT_FRAMES:
            reason='等待完整有效模型历史'
        elif (not 0<=source_age<=.25 or message.get('result_latency_ms',999)>250):
            reason='结果超过250毫秒，等待新鲜数据'
        elif any(type(v) not in (int,float) or not math.isfinite(v) for v in values):
            reason='等待有效IMU'
        elif math.sqrt(sum(v*v for v in gyro))>5 or abs(math.sqrt(sum(v*v for v in acc))-9.80665)>1.5:
            reason='上臂正在移动，请保持下垂伸直'
        angle=result.get('elbow_deg')
        if type(angle) not in (int,float) or not math.isfinite(angle):reason='等待有效模型肘角'
        if reason:
            if self.capture_samples:self._write_display_log(dict(event='automatic_zero_window_reset',timestamp_s=timestamp,reason=reason))
            self.capture_samples.clear();self.calibration_var.set(reason);return
        if self.capture_samples and (timestamp<=self.capture_samples[-1][0] or timestamp-self.capture_samples[-1][0]>.1):
            self.capture_samples.clear()
        self.capture_samples.append((timestamp,angle))
        if timestamp-self.capture_samples[0][0]<CAPTURE_SECONDS:return
        try:
            anchor=summarize_anchor(self.capture_samples,min_samples=20,min_duration_s=CAPTURE_SECONDS,max_gap_s=.1)
        except ValueError as exc:
            self._write_display_log(dict(event='automatic_zero_window_reset',timestamp_s=timestamp,reason=str(exc)))
            self.capture_samples.clear();return
        self.elbow_zero_anchor=anchor;self.capture_samples.clear();self.phase='calibration_ninety_ready'
        self._write_display_log(dict(event='calibration_zero_anchor',timestamp_s=timestamp,model_deg=anchor.model_deg,
                                    sample_count=anchor.count,spread_deg=anchor.spread_deg,reference_deg=0,
                                    reference_source='automatic_downward_pose',maximum_source_age_ms=250))

    def _finish_dynamic_ninety(self):
        if (self.active_reference or self.reference_var.get())=='人工确认90°':return LinuxViewer._finish_dynamic_ninety(self)
        return super()._finish_dynamic_ninety()

    def _poll_gt_comparisons(self,force=False):
        if not isinstance(self.gt_matcher,MappingComparison):self.gt_matcher=MappingComparison(self.gt_matcher,self.mapping_cache)
        self.gt_matcher.camera_zero=self.camera_zero
        super()._poll_gt_comparisons(force)
        self._try_camera_ninety_capture()
        compared=self.gt_matcher.last
        if hasattr(self,'mapping_gt') and compared:
            error=compared.get('mapped_minus_camera_relative_deg') if self.camera_zero else compared.get('selected_elbow_error_deg')
            if time.monotonic()-compared.get('timestamp_s',0)>.75:
                error=None
            label='映射与相机相对参考差：' if self.camera_zero else '映射与相机原始参考差：'
            self.mapping_gt.set(label+(f"肘 {error:+.1f}°" if error is not None else '无有效对齐参考'))

    def _try_camera_ninety_capture(self):
        if (self.auto_flow is None or self.active_mapping is None or self.active_mapping.mode!=SINGLE
            or self.active_reference!='相机动态90°' or self.phase!='capture_ninety'
            or not self.dynamic_ninety):return
        try:anchor,evidence=select_dynamic_ninety(self.dynamic_pairs,shoulder_field=None,
                                                elbow_field=getattr(self,'dynamic_elbow_field','gt_elbow_deg'))
        except ValueError:return
        if not self.auto_ninety_observed:
            self.auto_ninety_observed=True
            self._write_display_log(dict(event='camera_ninety_observed',timestamp_s=time.monotonic(),
                reference_timestamp_s=anchor.timestamp_s,model_elbow_deg=anchor.model_deg,
                selected_reference=evidence['selected_frames'][0],hold_required=False))
        try:
            TwoPointElbowCalibration.fit(self.elbow_zero_anchor,anchor,allow_single_ninety=True)
        except ValueError as exc:
            # Record detection immediately, but do not fabricate a gain from a
            # negligible/reversed model span. Later camera-confirmed frames can
            # supply a usable candidate during the remaining maximum window.
            if anchor.timestamp_s!=self.last_ninety_candidate:
                self.last_ninety_candidate=anchor.timestamp_s
                self._write_display_log(dict(event='camera_ninety_candidate_rejected',
                    timestamp_s=time.monotonic(),reference_timestamp_s=anchor.timestamp_s,
                    model_elbow_deg=anchor.model_deg,reason=str(exc)))
            return
        self._write_display_log(dict(event='camera_ninety_auto_capture',timestamp_s=time.monotonic(),
            reference_timestamp_s=anchor.timestamp_s,hold_required=False,
            upper_arm_policy='record_only_fixed_robot_shoulder'))
        self._finish_dynamic_ninety()

    def stop(self):
        if getattr(self,'display_log_path',None) is not None:
            self._write_display_log(dict(event='windows_stop_requested',timestamp_s=time.monotonic(),
                phase=self.phase,automatic_stage=self.auto_flow.stage if self.auto_flow else None,
                controller_state=getattr(self.sender,'controller_state',None)))
        self.sender.stop_following()
        super().stop()
        self._stop_gt()

    def _skip_calibration(self):
        from tkinter import messagebox
        messagebox.showinfo('实机实时输入', '本入口要求完成IMU置零和肘角两点标定。跳过标定不会发送实机跟随角度。')


if __name__=='__main__':
    root=tk.Tk();NetworkViewer(root);root.mainloop()
