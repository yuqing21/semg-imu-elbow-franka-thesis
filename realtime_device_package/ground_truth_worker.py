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
sys.path.insert(0,str(ROOT/'cali/src'))
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.artifact_build/yolo_reference_settings'))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output-dir',required=True)
    args=p.parse_args()
    output=Path(args.output_dir)
    output.mkdir(parents=True,exist_ok=True)
    def emit(row):
        print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
    from multimodal_dataset_recorder.camera import DepthAngleWorker
    camera=DepthAngleWorker(output/'depth_angles.csv',0.0,Path('unused.task'),
        pose_backend='yolo_pose',yolo_model_path=ROOT/'models/yolo26n-pose.pt',
        fps=30,yolo_image_size=320,yolo_maximum_prediction_frames=6,
        show_preview=True, video_fps=30, preview_fps=30, sample_callback=emit)
    camera.start()
    requested=False
    begun=False
    ready_reported=False
    emit({'event':'gt_status','message':'相机初始化：站直、右臂下垂；就绪后点击相机置零'})
    try:
        while not (output/'stop').exists():
            if camera.failure is not None:
                raise RuntimeError(str(camera.failure))
            if camera.ready_event.is_set() and not ready_reported:
                emit({'event':'gt_status','message':'相机就绪：请站直下垂，点击相机下垂置零'})
                ready_reported=True
            if camera.ready_event.is_set() and not requested and (output/'zero').exists():
                camera.request_zero_calibration();requested=True
                emit({'event':'gt_status','message':'相机置零中：右臂下垂、肘伸直保持3秒'})
            if camera.zero_ready_event.is_set() and not begun:
                camera.begin(0.0);begun=True
                emit({'event':'gt_status','message':'相机已置零，开始独立参考测量'})
            time.sleep(.02)
    finally:
        camera.stop();camera.join(timeout=8)


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        print(json.dumps({'event':'gt_status','message':'相机错误：'+str(e)},ensure_ascii=False),flush=True)
        raise
