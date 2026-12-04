"""Windows inference GUI telemetry. No robot-control API or arming command."""
import json
import socket
import threading
import time
import uuid
from collections import deque
from protocol import SCHEMA,finite

# Read-only status polling must be comfortably faster than the GUI's .5s
# freshness gate; equal periods can reset the neutral countdown on every poll.
HELLO_INTERVAL_S=.1


class Sender:
    def __init__(self,host='127.0.0.1',port=50160,elbow_source='display'):
        if elbow_source not in ('display','model_raw'):raise ValueError('Bad elbow source')
        self.source=elbow_source;self.peer=(host,port);self.session=uuid.uuid4().hex
        self.lock=threading.RLock();self.latest=None;self.stop_event=threading.Event()
        self.frames=deque();self.pending=None;self.finish_requested=False;self.end_acked=False
        self.abort_requested=False;self.last_queued_source=None;self.last_acked_source=None
        self.controller_state=None;self.controller_received=0.;self.completed=False
        self.last_live_heartbeat=0.;self.heartbeat_sequence=2**52;self.return_to_zero=False;self.live_heartbeats=True
        self.last_data_ack=0.
        self.status='等待控制电脑预览连接';self.sequence=0
        self.feedback=None;self.feedback_received=0.
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()

    def submit(self,record,demo,shoulder_zeroed=False,elbow_calibrated=False,elbow_zero_ready=False):
        if 'valid' not in record or record.get('event'):return
        with self.lock:
            if self.finish_requested or self.abort_requested or self.completed:return
            if record.get('phase')!='running' or demo:return
            source=record.get('timestamp_s')
            if source==self.last_queued_source:return
            row=dict(record,mode='LIVE',shoulder_zeroed=shoulder_zeroed,
                     elbow_calibrated=elbow_calibrated,elbow_zero_ready=elbow_zero_ready)
            if record.get('valid') is not True and record.get('reason')=='short_input_gap_hold':
                # A known transient acquisition gap is an absent command, not
                # a zero angle or explicit STOP. Do not allocate a sequence or
                # refresh liveness from this invalid sample. Valid DATA can
                # resume within the existing500ms lease; otherwise it expires.
                self.latest=row
                self.status='短暂采集缺口：等待有效角度，500毫秒无有效通信则停止'
                return
            if len(self.frames)>=256:
                self.abort_requested=True;self.status='发送缓冲区溢出，本轮停止';return
            self.frames.append(row);self.last_queued_source=source;self.latest=row

    def stop_following(self):
        with self.lock:
            self.latest=None;self.frames.clear();self.pending=None;self.abort_requested=True
        self.status='已请求停止：取消未执行轨迹并减速停止'

    def seal(self,return_to_zero=False):
        with self.lock:self.finish_requested=True;self.return_to_zero=return_to_zero

    def finish_completed(self):
        with self.lock:self.completed=True;self.frames.clear();self.pending=None

    def new_trial(self):
        with self.lock:
            self.latest=None;self.session=uuid.uuid4().hex;self.sequence=0
            self.frames.clear();self.pending=None;self.finish_requested=False;self.end_acked=False
            self.abort_requested=False;self.last_queued_source=None;self.last_acked_source=None;self.completed=False
            self.last_live_heartbeat=0.;self.heartbeat_sequence=2**52;self.return_to_zero=False
            self.last_data_ack=0.
            self.controller_state=None;self.controller_received=0.
            self.feedback=None;self.feedback_received=0.

    def packet_for_record(self,record,nonce,now):
        if (record.get('mode')!='LIVE' or record.get('phase')!='running'
            or record.get('shoulder_zeroed') is not True
            or not (record.get('elbow_calibrated') is True or
                    (record.get('elbow_zero_ready') is True and record.get('mapping_id','').startswith('combined_')))):
            return None
        timestamp=record.get('timestamp_s');age=now-timestamp if finite(timestamp) else 999.
        packet=dict(schema=SCHEMA,type='angles',session=self.session,nonce=nonce,
            sequence=self.sequence,source_timestamp_s=timestamp,source_age_s=max(0.,age),
            valid=record.get('valid') is True and record.get('mapping_valid') is True and 0<=age<=1.,
            shoulder_zeroed=record.get('shoulder_zeroed'),elbow_calibrated=record.get('elbow_calibrated'),
            elbow_zero_ready=record.get('elbow_zero_ready',False),
            phase=record.get('phase'),mode=record.get('mode'),elbow_source=record.get('mapping_source'),
            shoulder_deg=record.get('mapping_shoulder_deg'),elbow_deg=record.get('mapping_elbow_deg'),
            mapping_id=record.get('mapping_id'),experiment_mode=record.get('experiment_mode'),
            mapping_formula=record.get('mapping_formula'),zero_model_deg=record.get('mapping_zero_model_deg'),
            calibration_revision=record.get('calibration_revision'),reference_mode=record.get('mapping_reference_mode'),
            raw_model_elbow_deg=record.get('model_elbow_deg'),display_elbow_deg=record.get('filtered_elbow_deg'))
        self.sequence+=1
        return packet

    def next_packet(self,nonce,now):
        with self.lock:
            if self.completed:return None
            if self.abort_requested:
                return dict(schema=SCHEMA,type='stop',session=self.session,nonce=nonce,sequence=self.sequence)
            data_waiting=bool(self.frames) or (self.pending is not None and self.pending.get('type')=='angles')
            # Accepted DATA already renews the control lease. Prioritise the
            # ordered angle stream; unconditional20Hz heartbeats used challenge
            # slots while old source frames accumulated toward the1s cutoff.
            # Keep a fallback heartbeat if DATA acknowledgements stall, without
            # changing source timestamps, dropping frames or relaxing freshness.
            heartbeat_needed=not data_waiting or now-getattr(self,'last_data_ack',0.)>=.1
            if (heartbeat_needed and getattr(self,'live_heartbeats',False) and not self.end_acked and not self.finish_requested and self.last_acked_source is not None
                and now-self.last_live_heartbeat>=.05):
                self.last_live_heartbeat=now;self.heartbeat_sequence+=1
                latest=self.latest or {};source=latest.get('timestamp_s')
                age=now-source if finite(source) else 999.
                return dict(schema=SCHEMA,type='heartbeat',session=self.session,nonce=nonce,
                    sequence=self.heartbeat_sequence,latest_source_age_s=max(0.,age),
                    source_live_valid=latest.get('valid') is True and latest.get('mapping_valid') is True and 0<=age<=.5)
            if self.pending is None:
                if self.frames:
                    self.pending=self.packet_for_record(self.frames[0],nonce,now)
                    if self.pending is None:
                        self.abort_requested=True
                        return self.next_packet(nonce,now)
                elif self.finish_requested:
                    kind='heartbeat' if self.end_acked else 'finish'
                    self.pending=dict(schema=SCHEMA,type=kind,session=self.session,nonce=nonce,
                        sequence=self.sequence,last_source_timestamp_s=self.last_acked_source,return_to_zero=self.return_to_zero)
                    self.sequence+=1
                else:return None
            packet=dict(self.pending,nonce=nonce)
            if packet['type']=='angles':
                age=now-packet['source_timestamp_s'];packet['source_age_s']=max(0.,age)
                packet['valid']=packet['valid'] and 0<=age<=1.
            return packet

    def acknowledge(self,p,now):
        with self.lock:
            self.feedback=p.get('robot_feedback');self.feedback_received=now
            self.controller_state=p.get('controller_state');self.controller_received=now
            if p.get('type')!='ack' or self.pending is None:return
            if p.get('ack_sequence')!=self.pending['sequence']:return
            if p.get('status') not in ('accepted','already_accepted'):
                self.abort_requested=True;self.pending=None;return
            kind=self.pending['type']
            if kind=='angles':
                self.last_acked_source=self.pending['source_timestamp_s'];self.last_data_ack=now;self.frames.popleft()
            elif kind=='finish':self.end_acked=True
            self.pending=None

    def ingest_replies(self,packets,now):
        newest=None;acked=False
        for p in packets:
            if not isinstance(p,dict) or p.get('schema')!=SCHEMA or p.get('session')!=self.session:continue
            if p.get('type') in ('ack','hello_ack'):
                acked=True;self.acknowledge(p,now)
                self.status=f"控制端：{p.get('controller_state','preview_only')} / {p.get('status')} · 时效上界{p.get('age_ms',0):.0f}ms"
            elif p.get('type')=='challenge':
                issued=p.get('issued_monotonic_s',0.)
                old=newest.get('issued_monotonic_s',0.) if newest else -1.
                if finite(issued) and issued>=old:newest=p
        return newest,acked

    def run(self):
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
            s.settimeout(.1);last_hello=0.;last_ack=0.
            while not self.stop_event.is_set():
                now=time.monotonic()
                try:
                    # Calibration needs frequent status replies. During an
                    # active stream DATA acknowledgements carry that feedback.
                    hello_interval=HELLO_INTERVAL_S if self.latest is None else .5
                    if now-last_hello>=hello_interval:
                        s.sendto(json.dumps(dict(schema=SCHEMA,type='hello',session=self.session)).encode(),self.peer)
                        last_hello=now
                    datagrams=[s.recvfrom(8192)]
                    # Drain a bounded burst before replying. Old queued challenges
                    # must not inflate RTT while newer ones already await reading.
                    s.setblocking(False)
                    try:
                        while len(datagrams)<64:
                            try:datagrams.append(s.recvfrom(8192))
                            except BlockingIOError:break
                    finally:s.settimeout(.1)
                    replies=[]
                    for data,address in datagrams:
                        if address!=self.peer:continue
                        try:replies.append(json.loads(data))
                        except (ValueError,UnicodeDecodeError):continue
                    challenge,acked=self.ingest_replies(replies,time.monotonic())
                    if acked:last_ack=time.monotonic()
                    if challenge is None:continue
                    packet=self.next_packet(challenge.get('nonce'),time.monotonic())
                    if packet is None:continue
                    s.sendto(json.dumps(packet,allow_nan=False).encode(),self.peer)
                except socket.timeout:
                    if time.monotonic()-last_ack>.5:self.feedback=None
                    if time.monotonic()-last_ack>2:self.status='等待有效实时帧/控制端预览回执'
                except (OSError,ValueError,TypeError) as exc:self.status='发送状态：'+str(exc)

    def close(self):self.stop_event.set()
