"""Camera-free Ubuntu entry; manual reference is NOT camera ground truth."""
import json
import math
import time
import tkinter as tk
from tkinter import messagebox
from realtime_viewer import RealtimeViewer,POSE_SETTLING_SECONDS
from elbow_calibration import CalibrationAnchor,TwoPointElbowCalibration


class LinuxViewer(RealtimeViewer):
    def __init__(self,root):
        super().__init__(root)
        self.capture_ninety_button.configure(text='手动动态90°参考')

    def _begin_dynamic_ninety(self):
        if not messagebox.askyesno('无相机：用户提供90°参考',
            '请用量角器/直角参照确认实际90°，不能用模型读数确认。\n'
            '开始后先下垂伸直5秒，再在8秒内屈肘到真实90°，上臂不抬起。\n'
            '取此窗口内模型最大值作为参考，尖峰可能影响结果，不能解决保持掉角。是否开始？'):
            return
        self.elbow_calibration=None;self.dynamic_ninety=True;self.dynamic_pairs=[]
        self.capture_samples.clear();self.capture_after_timestamp=time.monotonic()
        self.dynamic_start=self.capture_after_timestamp+POSE_SETTLING_SECONDS
        self.dynamic_end=self.dynamic_start+8.;self.phase='capture_ninety'
        self.elbow_filter.reset();self._update_calibration_buttons()
        self.calibration_var.set('下垂伸直5秒，然后按提示屈肘到外部确认的90°')
        self._write_display_log(dict(event='calibration_capture_start',reference_deg=90,
            reference_source='user_confirmed_dynamic_peak_no_camera',
            timestamp_s=self.capture_after_timestamp))

    def _collect_capture(self,message):
        if self.phase!='capture_ninety' or not self.dynamic_ninety:
            return super()._collect_capture(message)
        now=time.monotonic();timestamp=message['timestamp_s'];r=message.get('result',{})
        if now<self.dynamic_start:
            self.calibration_var.set(f'保持下垂伸直；{self.dynamic_start-now:.1f}秒后屈肘')
        elif now<=self.dynamic_end:
            self.calibration_var.set(f'屈肘至外部确认90°；剩余{self.dynamic_end-now:.1f}秒')
        angle=r.get('elbow_deg')
        if (self.dynamic_start<=timestamp<=self.dynamic_end and r.get('valid') is True
            and int(r.get('buffer_frames',0))>=200 and now-timestamp<=.3
            and isinstance(angle,(float,int)) and math.isfinite(angle)):
            self.dynamic_pairs.append((timestamp,float(angle)))

    def _finish_dynamic_ninety(self):
        self.dynamic_ninety=False
        try:
            if len(self.dynamic_pairs)<10:raise ValueError('动态窗口有效结果不足10帧')
            timestamp,angle=max(self.dynamic_pairs,key=lambda item:item[1])
            anchor=CalibrationAnchor(angle,1,0.,0.,timestamp)
            calibration=TwoPointElbowCalibration.fit(self.elbow_zero_anchor,anchor,allow_single_ninety=True)
        except ValueError as exc:
            self._capture_failure(str(exc),time.monotonic());return
        self.elbow_calibration=calibration;self.calibration_revision+=1;self.phase='return_ready'
        record=calibration.as_record()
        record.update(timestamp_s=time.monotonic(),calibration_revision=self.calibration_revision,
                      reference_source='user_confirmed_dynamic_peak_no_camera',
                      window_valid_samples=len(self.dynamic_pairs),imu_zero_vector=self.imu_zero_vector)
        record['reference']['source']='user_confirmed_dynamic_peak_no_camera'
        self._write_display_log(record)
        if self.display_log_path:
            self.display_log_path.with_suffix('.calibration.json').write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8')
        self.calibration_var.set(f'手动动态参考完成，增益{calibration.gain:.3f}；回到下垂后开始')
        self._update_calibration_buttons()


if __name__=='__main__':
    root=tk.Tk();LinuxViewer(root);root.mainloop()
