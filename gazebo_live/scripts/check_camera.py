"""List RealSense devices; optional short RGB-D capture, without any ROS command."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'camera_support'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',action='store_true',help='Start camera briefly and capture five RGB-D frames')
    args=parser.parse_args()
    import cv2
    import pyrealsense2 as rs
    import torch
    import ultralytics
    from msc_cali.realsense import RealSenseD435f,RealSenseConfig
    devices=rs.context().query_devices()
    infos=[]
    for device in devices:
        infos.append({key:device.get_info(getattr(rs.camera_info,key)) for key in ('name','serial_number','firmware_version','usb_type_descriptor')
                      if device.supports(getattr(rs.camera_info,key))})
    report=dict(devices=infos,torch=torch.__version__,cuda=torch.cuda.is_available(),
                opencv=cv2.__version__,ultralytics=ultralytics.__version__,
                pose_weight_exists=(ROOT/'models/yolo26n-pose.pt').is_file())
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    if not infos:raise SystemExit('No RealSense found. Check USB3, cable, udev permissions and the official SDK installation.')
    if args.capture:
        camera=RealSenseD435f(RealSenseConfig())
        try:
            camera.start()
            for _ in range(5):
                frame=camera.capture()
            print(json.dumps(dict(capture=True,rgb_shape=list(frame.rgb.shape),depth_shape=list(frame.depth_m.shape),
                camera_frame_number=frame.frame_number),indent=2),flush=True)
        finally:camera.stop()
    print('Device/SDK check only; YOLO accuracy and Gazebo tracking were not tested.',flush=True)


if __name__=='__main__':main()
