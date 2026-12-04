"""Timestamped raw-color video, with explicit repeats for constant-rate playback."""
import csv
import json
from pathlib import Path


class RgbVideoRecorder:
    def __init__(self,directory,cv2,fps=30):
        self.directory=Path(directory);self.cv2=cv2;self.fps=float(fps)
        self.path=self.directory/'rgb_video.mp4';self.csv_path=self.directory/'rgb_frames.csv'
        if self.path.exists() or self.csv_path.exists():raise FileExistsError('Refuse existing RGB video/timestamps')
        self.writer=None;self.handle=None;self.index=0;self.sources=0;self.closed=False
        self.first=None;self.next_time=None;self.last=None;self.last_written_source=None

    def _write(self,image,target_time,source_time,frame_number,camera_ms):
        self.writer.write(image)
        self.rows.writerow([self.index,f'{target_time:.9f}',f'{source_time:.9f}',frame_number,
                            camera_ms,int(source_time==self.last_written_source)])
        self.last_written_source=source_time;self.index+=1

    def add(self,rgb,timestamp_s,frame_number,camera_ms):
        if self.closed:raise RuntimeError('RGB recorder already closed')
        if self.last is not None and timestamp_s<=self.last[1]:raise ValueError('RGB timestamps must increase')
        bgr=self.cv2.cvtColor(rgb,self.cv2.COLOR_RGB2BGR)
        if self.writer is None:
            self.directory.mkdir(parents=True,exist_ok=True)
            h,w=bgr.shape[:2]
            self.writer=self.cv2.VideoWriter(str(self.path),self.cv2.VideoWriter_fourcc(*'mp4v'),self.fps,(w,h))
            if not self.writer.isOpened():raise RuntimeError('Cannot create RGB video: '+str(self.path))
            self.handle=self.csv_path.open('x',encoding='utf-8',newline='',buffering=1)
            self.rows=csv.writer(self.handle)
            self.rows.writerow(['video_frame','video_host_monotonic_s','source_host_monotonic_s',
                                'camera_frame_number','camera_timestamp_ms','repeated_source_frame'])
            self.first=timestamp_s;self.next_time=timestamp_s
        # Use only the latest already-observed source at each video timestamp.
        if self.last is not None:
            while self.next_time<timestamp_s-1e-9:
                self._write(self.last[0],self.next_time,*self.last[1:]);self.next_time+=1/self.fps
        if abs(self.next_time-timestamp_s)<1e-9:
            self._write(bgr,self.next_time,timestamp_s,frame_number,camera_ms);self.next_time+=1/self.fps
        self.last=(bgr.copy(),timestamp_s,frame_number,camera_ms);self.sources+=1

    def close(self):
        if self.closed:return
        self.closed=True
        if self.writer:self.writer.release()
        if self.handle:self.handle.close()
        if self.first is not None:
            metadata=dict(video='rgb_video.mp4',timestamps='rgb_frames.csv',fps=self.fps,
                video_frames=self.index,source_frames=self.sources,first_host_monotonic_s=self.first,
                last_host_monotonic_s=self.last[1],color='RGB source converted to BGR for encoding',
                resampling='causal hold; repeated frames explicitly marked; encoded fps is not pose inference fps')
            with (self.directory/'rgb_video_metadata.json').open('x',encoding='utf-8') as f:json.dump(metadata,f,indent=2)
