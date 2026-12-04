"""Ubuntu sensor GUI with RealSense recording and camera-relative 90 calibration."""
from collections import OrderedDict
import json
import math
import os
import time
import tkinter as tk
from tkinter import messagebox,ttk
from realtime_viewer import RealtimeViewer, POSE_SETTLING_SECONDS, GREEN, MUTED, YELLOW
from elbow_calibration import CalibrationAnchor,TwoPointElbowCalibration
from manual_reference import LinuxViewer as ManualReference
from camera_reference import capture_start_reference, capture_display_start_reference
from experiment_mapping import MappingComparison
from dynamic_reference import select_dynamic_ninety
from arm_geometry import align_forward, forward_heading


class LinuxViewer(RealtimeViewer):
    def __init__(self,root):
        self.experiment_mode = os.environ.get('EXPERIMENT_MODE', 'shoulder_elbow')
        labels = {'single_elbow': '单屈肘：两点标定', 'shoulder_elbow': '肩肘联合：本次零偏，增益1',
                  'spatial_shoulder_elbow': '肩部画圈：IMU三维方向，肘角减零偏'}
        if self.experiment_mode not in labels:
            raise ValueError('Unknown EXPERIMENT_MODE')
        self.spatial_forward = None
        self.spatial_sample = None
        self.ninety_reference=os.environ.get('NINETY_REFERENCE','camera')
        if self.ninety_reference not in ('camera','manual'):
            raise ValueError('NINETY_REFERENCE must be camera or manual')
        self.camera_zero=None;self.mapping_cache=OrderedDict();self.last_gt=None
        self.camera_display_zero = None
        super().__init__(root)
        label = labels[self.experiment_mode]
        self.root.title('Gazebo实时输入 · ' + label)
        self.action_var.set(self.experiment_mode)
        self.capture_ninety_button.configure(text='相机动态90°参考' if self.ninety_reference=='camera' else '手动动态90°参考')
        if self.experiment_mode == 'shoulder_elbow':
            self.begin_action_button.configure(text='联合：0°记录后开始')
            self.skip_calibration_button.configure(text='仅看原值（不驱动）')
        elif self.experiment_mode == 'spatial_shoulder_elbow':
            self.capture_ninety_button.configure(text='记录上臂正前方', command=self._capture_spatial_forward)
            self.begin_action_button.configure(text='回到下垂后开始画圈')
            self.skip_calibration_button.configure(text='仅看原值（不驱动）')
        self.status_var.set(label + ' · 模式在本轮固定，换模式请停止后重开')
        self.mapping_value=tk.StringVar(value='Gazebo映射目标：等待本轮参考')
        self.action_cue = tk.StringVar(value='等待开始')
        self.action_cue_label = ttk.Label(self.gt_status_label.master, textvariable=self.action_cue,
                                          font=('TkDefaultFont', 25, 'bold'), anchor='center',
                                          foreground=MUTED)
        self.action_cue_label.pack(before=self.gt_status_label, fill='x', pady=(2, 5))
        self.camera_reference_value = tk.StringVar(value='深度相机 GT  ·  肩 —  /  肘 —  ·  未连接')
        ttk.Label(self.gt_status_label.master, textvariable=self.camera_reference_value,
                  font=('TkDefaultFont', 14, 'bold')).pack(before=self.gt_status_label, fill='x', pady=(1, 5))
        ttk.Label(root,textvariable=self.mapping_value).pack(fill='x',padx=20)

    def start(self):
        if self.process is not None or self.exporting_log:return
        self.camera_zero=None;self.mapping_cache.clear()
        self.camera_display_zero = None
        self.spatial_forward = None
        self.spatial_sample = None
        super().start()
        if self.process is not None and os.environ.get('AUTO_CAMERA','1')=='1':
            self._start_gt()

    def _start_gt(self):
        previous=self.gt_process
        super()._start_gt()
        if self.gt_process is not previous:
            self.camera_zero=None
            self.camera_display_zero = None
            self.last_gt = None
            self.gt_matcher=MappingComparison(self.gt_matcher,self.mapping_cache)

    def _zero_gt(self):
        messagebox.showinfo('相机参考',
            '相机原始角度和RGB一直保留，不修改其原始测量。\n'
            '单屈肘：记录模型0°后，保持下垂，自动记录稳定相机起点；之后相对起点90°用于增益标定。\n'
            '肩肘联合与画圈：在伸直0°时记录画面显示起点，同时保留原始参考。')

    def _handle_message(self,message):
        if message.get('event')=='gt_sample':self.last_gt=message
        super()._handle_message(message)
        if message.get('event')=='worker_exit':self._stop_gt()

    def _poll_messages(self):
        previous = self.phase
        super()._poll_messages()
        self._update_action_cue()
        if previous == self.phase or self.experiment_mode == 'single_elbow':
            return
        if self.phase == 'calibration_zero_ready':
            self.status_var.set('请保持自然下垂，点击“记录伸直0°”')
        elif self.phase == 'calibration_ninety_ready':
            if self.experiment_mode == 'spatial_shoulder_elbow':
                self.calibration_var.set('0°已记录。请向正前方抬上臂约30～60°，停稳后记录方向。')
            else:
                self.calibration_var.set('0°已记录。请在自然下垂姿势下开始本轮动作。')

    def _update_action_cue(self):
        if self.phase == 'running':
            text, color = '可以开始做动作了', GREEN
        elif self.phase == 'action_countdown':
            remaining = max(1, math.ceil(self.action_countdown_until - time.monotonic()))
            text, color = f'保持准备姿势 · {remaining}', YELLOW
        elif self.phase in ('idle', 'stopping') and self.action_started_wall is not None:
            text, color = '动作已结束', MUTED
        elif self.phase == 'idle':
            text, color = '等待开始', MUTED
        else:
            text, color = '准备中 · 请等开始提示', YELLOW
        if text != self.action_cue.get():
            self.action_cue.set(text)
            self.action_cue_label.configure(foreground=color)

    def stop(self):
        super().stop()
        self._stop_gt()

    def _poll_gt_comparisons(self,force=False):
        if not isinstance(self.gt_matcher,MappingComparison):
            self.gt_matcher=MappingComparison(self.gt_matcher,self.mapping_cache)
        if (self.experiment_mode=='single_elbow' and self.ninety_reference=='camera'
            and self.phase=='calibration_ninety_ready' and self.elbow_zero_anchor is not None
            and self.camera_zero is None):
            reference=capture_start_reference(self.gt_matcher.samples,
                self.capture_after_timestamp+POSE_SETTLING_SECONDS,time.monotonic())
            if reference is not None:
                self.camera_zero=reference
                self._write_display_log(dict(event='camera_start_reference',timestamp_s=time.monotonic(),reference=reference.as_record()))
                if self.gt_output_dir is not None:
                    path=self.gt_output_dir/'camera_relative_reference.json'
                    path.write_text(json.dumps(reference.as_record(),ensure_ascii=False,indent=2),encoding='utf-8')
                self.calibration_var.set('模型0°和相机起点已记录；点击相机动态90°，按提示屈肘')
                self._update_calibration_buttons()
        self.gt_matcher.camera_zero=self.camera_zero
        self._update_camera_display_reference()
        super()._poll_gt_comparisons(force)
        self._show_camera_reference()
        if self.phase=='capture_ninety' and self.dynamic_ninety and self.ninety_reference=='camera':
            try:
                anchor,_=select_dynamic_ninety(self.dynamic_pairs,shoulder_field=None,elbow_field='gt_elbow_relative_deg')
                TwoPointElbowCalibration.fit(self.elbow_zero_anchor,anchor,allow_single_ninety=True)
            except ValueError:return
            self._write_display_log(dict(event='camera_ninety_auto_capture',timestamp_s=time.monotonic(),
                selected_model_deg=anchor.model_deg,reference_timestamp_s=anchor.timestamp_s,hold_required=False))
            self._finish_dynamic_ninety()

    def _update_camera_display_reference(self):
        anchor = self.elbow_zero_anchor
        if (self.experiment_mode == 'single_elbow' or self.phase != 'calibration_ninety_ready'
                or anchor is None or self.camera_display_zero is not None
                or self.gt_process is None or self.gt_process.poll() is not None):
            return
        reference = capture_display_start_reference(self.gt_matcher.samples,
                                                    self.capture_after_timestamp,
                                                    anchor.timestamp_s)
        if reference is not None:
            self.camera_display_zero = reference
            data = dict(reference.as_record(), use='display_only', robot_gate=False)
            if self.gt_output_dir is not None:
                (self.gt_output_dir/'camera_relative_reference.json').write_text(
                    json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
            self._write_display_log(dict(event='camera_display_start_reference',
                                         timestamp_s=time.monotonic(), reference=data))

    def _show_camera_reference(self):
        if not hasattr(self,'camera_reference_value'):return
        sample = self.last_gt
        now = time.monotonic()
        if self.gt_process is None:
            state = '未连接'
        elif self.gt_process.poll() is not None:
            state = '已停止'
        elif sample is None:
            state = '等待相机帧'
        elif not 0 <= now - sample['timestamp_s'] <= .5:
            state = '数据过期'
        elif not sample.get('valid'):
            state = 'LOST'
        else:
            state = None
        if state is not None:
            self.camera_reference_value.set(f'深度相机 GT  ·  肩 —  /  肘 —  ·  {state}')
            return
        shoulder, elbow = sample['shoulder_deg'], sample['elbow_deg']
        text = f'深度相机 GT  ·  RAW 肩 {shoulder:.1f}°  /  肘 {elbow:.1f}°'
        reference = self.camera_zero or self.camera_display_zero
        if reference is not None:
            text += (f'\n相对起点  ·  肩 {shoulder - reference.shoulder_deg:+.1f}°'
                     f'  /  肘 {elbow - reference.elbow_deg:+.1f}°')
        self.camera_reference_value.set(text)

    def _update_calibration_buttons(self):
        super()._update_calibration_buttons()
        if self.experiment_mode != 'single_elbow':
            ready = self.phase == 'calibration_ninety_ready' and self.elbow_zero_anchor is not None
            spatial = self.experiment_mode == 'spatial_shoulder_elbow'
            self.capture_ninety_button.configure(state='normal' if spatial and ready else 'disabled')
            ready = ready and (not spatial or self.spatial_forward is not None)
            self.begin_action_button.configure(state='normal' if ready else 'disabled')
        elif self.ninety_reference=='camera' and self.camera_zero is None:
            self.capture_ninety_button.configure(state='disabled')

    def _begin_action(self):
        if self.experiment_mode == 'single_elbow':
            return super()._begin_action()
        if self.phase != 'calibration_ninety_ready' or self.elbow_zero_anchor is None:
            return
        if self.experiment_mode == 'spatial_shoulder_elbow' and self.spatial_forward is None:
            return
        self.calibration_revision += 1
        self._write_display_log(dict(event='combined_zero_only_calibration',
            timestamp_s=time.monotonic(), zero_model_deg=self.elbow_zero_anchor.model_deg,
            gain=1.0, calibration_revision=self.calibration_revision))
        self._start_action_countdown()

    def _capture_spatial_forward(self):
        if self.phase != 'calibration_ninety_ready' or self.spatial_sample is None:
            return
        timestamp, direction = self.spatial_sample
        now = time.monotonic()
        if not 0 <= now - timestamp <= .5:
            self.calibration_var.set('IMU姿态已过期，请等实时数据恢复')
            return
        try:
            self.spatial_forward = forward_heading(direction)
        except ValueError:
            self.calibration_var.set('请将上臂向正前方抬约30～60°、短暂停稳，再记录方向')
            return
        self._write_display_log(dict(event='spatial_forward_reference', timestamp_s=now,
                                     imu_upper_arm_xyz=direction, imu_heading_rad=self.spatial_forward))
        self.calibration_var.set('已记录正前方。请回到自然下垂，然后开始画圈。')
        self._update_calibration_buttons()

    def _begin_capture(self,reference_deg):
        if reference_deg==0:
            self.camera_zero=None
            self.spatial_forward = None
            self.spatial_sample = None
            self._update_calibration_buttons()
        super()._begin_capture(reference_deg)
        if reference_deg == 0 and self.phase == 'capture_zero':
            self.camera_display_zero = None

    def _write_display_log(self, record):
        record = dict(record, experiment_mode=self.experiment_mode)
        if 'valid' in record:
            anchor = self.elbow_zero_anchor
            record['zero_model_deg'] = anchor.model_deg if anchor else None
            record['mapping_ready'] = False
            if record.get('valid') and self.experiment_mode == 'single_elbow' and self.elbow_calibration is not None:
                record.update(mapping_ready=True, mapping_id='single_display',
                    mapping_shoulder_deg=0.0, mapping_elbow_deg=record['filtered_elbow_deg'])
            elif record.get('valid') and self.experiment_mode == 'shoulder_elbow' and anchor is not None:
                record.update(mapping_ready=True, mapping_id='combined_model_zero_relative',
                    mapping_shoulder_deg=record['filtered_shoulder_deg'],
                    mapping_elbow_deg=max(0.0, record['model_elbow_deg']-anchor.model_deg))
            elif self.experiment_mode == 'spatial_shoulder_elbow':
                direction = record.get('imu_upper_arm_xyz') if record['valid'] else None
                self.spatial_sample = (record['timestamp_s'], direction) if direction is not None else None
                if direction is not None and anchor is not None and self.spatial_forward is not None:
                    record.update(mapping_ready=True, mapping_id='spatial_imu_forward_reference_model_zero',
                        mapping_upper_arm_xyz=align_forward(direction, self.spatial_forward),
                        mapping_shoulder_deg=record['filtered_shoulder_deg'],
                        mapping_elbow_deg=max(0.0, record['model_elbow_deg']-anchor.model_deg))
            record['mapping_valid']=record['mapping_ready']
            record['mapping_zero_model_deg']=record['zero_model_deg']
            if record['mapping_ready']:
                self.mapping_cache[record['timestamp_s']]=record
                while len(self.mapping_cache)>2000:self.mapping_cache.popitem(last=False)
                if hasattr(self,'mapping_value'):
                    xyz = record.get('mapping_upper_arm_xyz')
                    shoulder = ('XYZ ' + ', '.join(f'{value:+.2f}' for value in xyz)
                                if xyz is not None else f"{record['mapping_shoulder_deg']:.1f}°")
                    self.mapping_value.set(f"Gazebo人体映射目标：肩 {shoulder} / 肘 {record['mapping_elbow_deg']:.1f}°；仿真端另有限速")
        return super()._write_display_log(record)

    def _begin_dynamic_ninety(self):
        if self.ninety_reference=='manual':return ManualReference._begin_dynamic_ninety(self)
        if self.camera_zero is None or self.gt_process is None or self.gt_process.poll() is not None:
            messagebox.showinfo('相机90°参考','请先连接相机，记录伸直0°后继续下垂，等待稳定相机起点。')
            return
        self.elbow_calibration=None;self.dynamic_ninety=True;self.dynamic_pairs=[]
        self.capture_samples.clear();self.capture_after_timestamp=time.monotonic()
        self.dynamic_start=self.capture_after_timestamp+POSE_SETTLING_SECONDS
        self.dynamic_end=self.dynamic_start+20.;self.phase='capture_ninety'
        self.dynamic_shoulder_field=None;self.dynamic_elbow_field='gt_elbow_relative_deg'
        self.dynamic_result_max_age_ms=500.
        self.elbow_filter.reset();self._update_calibration_buttons()
        self.calibration_var.set('下垂伸直5秒，然后看相机START-REL屈肘到90°；检测到立即记录，无需保持')
        self._write_display_log(dict(event='calibration_capture_start',reference_deg=90,
            reference_source='camera_start_relative_dynamic_peak',hold_required=False,
            sampling_start_s=self.dynamic_start,sampling_end_s=self.dynamic_end,
            timestamp_s=self.capture_after_timestamp))

    def _collect_capture(self,message):
        if self.ninety_reference=='manual' and self.phase=='capture_ninety' and self.dynamic_ninety:
            return ManualReference._collect_capture(self,message)
        return super()._collect_capture(message)

    def _finish_dynamic_ninety(self):
        if getattr(self,'ninety_reference','manual')=='manual':return ManualReference._finish_dynamic_ninety(self)
        return super()._finish_dynamic_ninety()


if __name__=='__main__':
    root=tk.Tk();LinuxViewer(root);root.mainloop()
