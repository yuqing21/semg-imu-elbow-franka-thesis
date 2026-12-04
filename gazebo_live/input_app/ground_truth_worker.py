"""Isolated existing RealSense/YOLO reference worker; shares host monotonic clock."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.stdout.reconfigure(encoding='utf-8')

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'camera_support'))
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'runtime/yolo_reference_settings'))


def begin_uncalibrated_reference(camera,output,emit):
    if not camera.ready_event.is_set():return False
    camera.begin(0.0)
    (output/'reference_mode.json').write_text(json.dumps(dict(camera_zero_applied=False,
        elbow='3D angle between upper-arm and forearm; no offset',
        shoulder='3D upper-arm angle to fixed camera +Y axis; not torso-relative',
        robot_gate=False),ensure_ascii=False,indent=2),encoding='utf-8')
    emit({'event':'gt_status','message':'相机录像与无置零参考测量已开始'})
    return True


def apply_preview_reference(camera,output,emit):
    path=output/'camera_relative_reference.json'
    if not path.exists():return False
    try:
        reference=json.loads(path.read_text(encoding='utf-8'))
        if reference.get('schema')!='camera-start-relative/v1':return False
        camera.set_preview_start_reference(reference['shoulder_deg'],reference['elbow_deg'])
    except (OSError,ValueError,TypeError,KeyError):return False
    (output/'preview_reference_mode.json').write_text(json.dumps(dict(
        display='START-REL plus RAW',measurement='original camera geometry preserved',
        camera_start_reference=reference),indent=2),encoding='utf-8')
    emit({'event':'gt_status','message':'相机预览：上行为起点相对角，下行为原始角；原始测量和RGB保留'})
    return True


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output-dir',required=True)
    args=p.parse_args()
    output=Path(args.output_dir)
    output.mkdir(parents=True,exist_ok=True)
    def emit(row):
        print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
    import cv2
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    requested_device = os.environ.get('YOLO_DEVICE', 'auto')
    emit(dict(event='gt_runtime', device=requested_device, cuda_available=torch.cuda.is_available(),
              acquisition_fps=30, capture_independent_of_pose=True))
    from multimodal_dataset_recorder.camera import DepthAngleWorker
    camera=DepthAngleWorker(output/'depth_angles.csv',0.0,Path('unused.task'),
        pose_backend='yolo_pose',yolo_model_path=ROOT/'models/yolo26n-pose.pt',
        fps=30,yolo_image_size=320,yolo_maximum_prediction_frames=6,
        show_preview=True, video_fps=30, preview_fps=30, sample_callback=emit,save_rgb=True,
        use_zero_calibration=False)
    camera.preview_title = 'RealSense GT | Right shoulder and elbow'
    camera.start()
    begun=False
    ready_reported=False
    reference_path = output/'camera_relative_reference.json'
    preview_reference_stamp = None
    emit({'event':'gt_status','message':'相机初始化：自动录像和原始角度参考，无需相机置零'})
    try:
        while not (output/'stop').exists():
            if camera.failure is not None:
                raise RuntimeError(str(camera.failure))
            if camera.ready_event.is_set() and not ready_reported:
                emit({'event':'gt_status','message':'相机就绪：自动录像，无置零；不作为联合动作启动或结束条件'})
                ready_reported=True
            if not begun:begun=begin_uncalibrated_reference(camera,output,emit)
            try:
                reference_stamp = reference_path.stat().st_mtime_ns
            except FileNotFoundError:
                reference_stamp = None
            if reference_stamp is not None and reference_stamp != preview_reference_stamp:
                if apply_preview_reference(camera,output,emit):
                    preview_reference_stamp = reference_stamp
            time.sleep(.02)
    finally:
        camera.stop();camera.join(timeout=8)


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        print(json.dumps({'event':'gt_status','message':'相机错误：'+str(e)},ensure_ascii=False),flush=True)
        raise
