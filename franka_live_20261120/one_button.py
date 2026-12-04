"""Hardware-free preparation lifecycles; never enable or connect to a robot."""
import math
def source_is_neutral(row,now):
    return (0<=now-row.get('timestamp_s',0)<.25 and row.get('mapping_valid') is True
            and abs(row.get('mapping_shoulder_deg',999))<=5
            and abs(row.get('mapping_elbow_deg',999))<=5)


class ActionFlow:
    def __init__(self,now,walk_seconds=15.,auto_finish=True):
        self.stage='walk';self.until=now+walk_seconds;self.since=None;self.motion_seen=False
        self.auto_finish=auto_finish

    def tick(self,now,imu_ready=False,zero_ready=False,neutral=False,robot_ready=False,
             controller_state=None,motion=False):
        if controller_state in ('braking_latched','finished','fault','controller_status_stale'):
            if self.stage not in ('done','failed'):
                self.stage='failed';return 'abort'
        if self.stage=='walk' and now>=self.until:
            self.stage='zeroing';return 'start_imu'
        if self.stage=='zeroing' and imu_ready:
            self.stage='anchor';return 'capture_zero'
        if self.stage=='anchor' and zero_ready:self.stage='ready';self.since=None
        if self.stage in ('ready','countdown'):
            if not(neutral and robot_ready):
                self.stage='ready';self.since=None;return None
            if self.since is None:self.since=now
            if self.stage=='ready' and now-self.since>=2:
                self.stage='countdown';self.until=now+3
            elif self.stage=='countdown' and now>=self.until:
                self.stage='stream';self.since=None;return 'start_stream'
        if self.stage=='stream' and controller_state=='following' and self.auto_finish:
            if motion:self.motion_seen=True
            if self.motion_seen and neutral:
                if self.since is None:self.since=now
                if now-self.since>=3:
                    self.stage='drain';return 'seal'
            else:self.since=None
        if self.stage=='drain' and controller_state=='completed_path':
            self.stage='done';return 'complete'
        return None


class SingleElbowFlow(ActionFlow):
    """Voice-guided0/90 calibration, then the same neutral/robot readiness gate.

    A model falling tozero never ends a trial. One-repetition mode uses fresh
    camera observations only for experiment completion, never robot targets.
    """
    def __init__(self,now,walk_seconds=15.,record_seconds=20.,one_repetition=False):
        super().__init__(now,walk_seconds,auto_finish=False)
        if record_seconds is not None and (not math.isfinite(record_seconds) or not 10<=record_seconds<=300):
            raise ValueError('Recording duration must be10..300seconds or manual')
        self.record_seconds=record_seconds;self.record_started=None;self.finish_warning=False
        self.reference_deadline=None;self.ninety_deadline=None;self.failure_reason=None
        self.one_repetition=one_repetition;self.finish_reason=None
        self.rep_stage='waiting_flexion';self.rep_since=None;self.rep_last_sample=None
        self.rep_peak_deg=0.;self.decoded_motion_seen=False

    def _observe_repetition(self,now,angle,timestamp,neutral,motion):
        self.decoded_motion_seen=self.decoded_motion_seen or motion
        fresh=(type(angle) in (int,float) and math.isfinite(angle)
               and type(timestamp) in (int,float) and math.isfinite(timestamp)
               and self.record_started<=timestamp<=now and now-timestamp<=.5)
        if not fresh:
            self.rep_since=None;return False
        if self.rep_last_sample is not None and timestamp<=self.rep_last_sample:return False
        if self.rep_last_sample is not None and timestamp-self.rep_last_sample>.200001:self.rep_since=None
        self.rep_last_sample=timestamp;self.rep_peak_deg=max(self.rep_peak_deg,angle)
        # A substantial flexion must be observed continuously before accepting a
        # return. A single camera spike or calibration frame cannot complete it.
        if self.rep_stage=='waiting_flexion':
            if angle>=45:
                if self.rep_since is None:self.rep_since=timestamp
                if timestamp-self.rep_since>=.2-1e-6:
                    self.rep_stage='waiting_return';self.rep_since=None
            else:self.rep_since=None
        elif abs(angle)<=10 and neutral:
            if self.rep_since is None:self.rep_since=timestamp
            if timestamp-self.rep_since>=1.5-1e-6:return True
        else:self.rep_since=None
        return False

    def tick(self,now,imu_ready=False,zero_ready=False,neutral=False,robot_ready=False,
             controller_state=None,motion=False,reference_ready=False,ninety_ready=False,
             calibration_failed=False,camera_relative_elbow=None,camera_timestamp=None):
        if controller_state in ('braking_latched','finished','fault','controller_status_stale'):
            return super().tick(now,controller_state=controller_state)
        if self.stage=='anchor' and zero_ready:
            self.stage='reference_wait';self.reference_deadline=now+30.
        if self.stage=='reference_wait':
            if reference_ready:
                self.stage='ninety_prepare';self.until=now+5.;self.ninety_deadline=now+27.
                return 'capture_ninety'
            if now>=self.reference_deadline:
                self.failure_reason='30秒内未获得有效90°参考相机';self.stage='failed';return 'abort'
            return None
        if self.stage in ('ninety_prepare','ninety_move'):
            if calibration_failed or now>=self.ninety_deadline:
                self.failure_reason='90°标定未通过';self.stage='failed';return 'abort'
            if ninety_ready:
                self.stage='ready';self.since=None
            else:
                if self.stage=='ninety_prepare' and now>=self.until:self.stage='ninety_move'
                return None
        action=super().tick(now,imu_ready=imu_ready,zero_ready=False,neutral=neutral,
                            robot_ready=robot_ready,controller_state=controller_state,motion=motion)
        if action:return action
        if self.stage=='stream' and controller_state=='following':
            if self.record_started is None:self.record_started=now
            if self.one_repetition:
                if self._observe_repetition(now,camera_relative_elbow,camera_timestamp,neutral,motion):
                    self.finish_reason='camera_cycle_complete';self.stage='drain';return 'seal'
                if now-self.record_started>=120:
                    self.finish_reason='incomplete_repetition_timeout';self.stage='drain';return 'seal'
                return None
            if self.record_seconds is not None:
                remaining=self.record_seconds-(now-self.record_started)
                if remaining<=0:self.stage='drain';return 'seal'
                if remaining<=10 and not self.finish_warning:
                    self.finish_warning=True;return 'finish_warning'
        return None
