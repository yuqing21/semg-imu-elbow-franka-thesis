"""Challenge-bound freshness checks across two independent monotonic clocks."""
import math
import secrets

SCHEMA='franka-live-angles/v1'


def finite(x):return type(x) in (int,float) and math.isfinite(x)


class Gate:
    def __init__(self,max_age=.25,max_source_age=None):
        self.max_age=max_age;self.challenges={};self.session=None;self.sequence=-1;self.last_source=None
        self.max_source_age=max_age if max_source_age is None else max_source_age
        self.mapping_identity=None
        self.sealed=False;self.accepted_count=0;self.last_frame=None;self.last_fingerprint=None

    def challenge(self,session,now):
        if session!=self.session:
            self.session=session;self.sequence=-1;self.last_source=None;self.challenges.clear()
            self.mapping_identity=None
            self.sealed=False;self.accepted_count=0;self.last_frame=None;self.last_fingerprint=None
        self.challenges={k:v for k,v in self.challenges.items() if now-v<self.max_age}
        nonce=secrets.token_hex(12);self.challenges[nonce]=now
        return dict(schema=SCHEMA,type='challenge',session=session,nonce=nonce,issued_monotonic_s=now)

    def accept(self,p,now):
        if not isinstance(p,dict) or p.get('schema')!=SCHEMA or p.get('type') not in ('angles','finish','heartbeat','stop'):
            raise ValueError('wrong_schema')
        issued=self.challenges.pop(p.get('nonce'),None)
        if issued is None or p.get('session')!=self.session:raise ValueError('expired_or_reused_challenge')
        sequence=p.get('sequence')
        if type(sequence) is not int or sequence<0:raise ValueError('sequence_rejected')
        if not 0<=now-issued<=self.max_age:raise ValueError('stale_frame')
        kind=p['type']
        if kind!='angles':
            if kind=='stop':return dict(kind='STOP',age_upper_s=now-issued,sequence=sequence,raw=p)
            if kind=='finish':
                if (self.accepted_count<10 or self.last_frame is None
                    or p.get('last_source_timestamp_s')!=self.last_source
                    or (p.get('return_to_zero') is not True and
                        (abs(self.last_frame['shoulder_deg'])>5 or abs(self.last_frame['elbow_deg'])>5))):
                    raise ValueError('finish_requires_received_neutral_endpoint')
                self.sealed=True
                return dict(kind='END',age_upper_s=now-issued,sequence=sequence,raw=p,source_timestamp_s=self.last_source)
            if not self.sealed:
                live_age=p.get('latest_source_age_s')
                if (self.last_frame is None or p.get('source_live_valid') is not True
                    or not finite(live_age) or live_age<0 or live_age+now-issued>self.max_age):
                    raise ValueError('heartbeat_requires_fresh_live_source')
            return dict(kind='HEARTBEAT',age_upper_s=now-issued,sequence=sequence,raw=p)
        fingerprint=tuple(p.get(k) for k in ('source_timestamp_s','shoulder_deg','elbow_deg','mapping_id','zero_model_deg','calibration_revision','reference_mode','raw_model_elbow_deg','display_elbow_deg'))
        if sequence==self.sequence and fingerprint==self.last_fingerprint and self.last_frame is not None:
            # This exact command was already validated and enqueued. ACK its
            # retransmission even if the source is now old; receiver drops
            # duplicate frames without enqueueing or renewing the live lease.
            # The challenge/session above must still be fresh and valid.
            return dict(self.last_frame,duplicate=True)
        if sequence<=self.sequence:raise ValueError('sequence_rejected')
        if self.sequence>=0 and sequence!=self.sequence+1:raise ValueError('missing_source_packet')
        if self.sealed:raise ValueError('trajectory_already_sealed')
        self.sequence=sequence
        if p.get('valid') is not True or p.get('mode')!='LIVE' or p.get('phase')!='running':
            raise ValueError('preparing_or_invalid_or_demo')
        zero_ready=p.get('elbow_zero_ready') is True or p.get('elbow_calibrated') is True
        if p.get('shoulder_zeroed') is not True or not zero_ready:
            raise ValueError('windows_calibration_not_complete')
        age=p.get('source_age_s');source=p.get('source_timestamp_s')
        if not finite(age) or not finite(source) or age<0:raise ValueError('bad_source_clock')
        if self.last_source is not None and source<=self.last_source:raise ValueError('duplicate_source_frame')
        upper_age=age+now-issued
        if now<issued or upper_age>self.max_source_age:raise ValueError('stale_frame')
        shoulder=p.get('shoulder_deg');elbow=p.get('elbow_deg')
        if not finite(shoulder) or not finite(elbow) or not -10<=shoulder<=180 or not -90<=elbow<=180:
            raise ValueError('invalid_angle')
        mapping=p.get('mapping_id');zero=p.get('zero_model_deg');revision=p.get('calibration_revision')
        if mapping not in ('single_display','combined_model_direct','combined_model_zero_relative'):
            raise ValueError('unknown_experiment_mapping')
        if mapping=='single_display' and p.get('elbow_calibrated') is not True:
            raise ValueError('single_requires_two_point_calibration')
        if mapping=='single_display' and abs(shoulder)>1e-9:
            raise ValueError('single_requires_fixed_shoulder')
        if not finite(zero) or type(revision) is not int or revision<1:raise ValueError('invalid_calibration_evidence')
        if mapping=='single_display':expected=p.get('display_elbow_deg')
        else:
            expected=p.get('raw_model_elbow_deg')
            if finite(expected) and mapping=='combined_model_zero_relative':expected=max(0.,expected-zero)
        if not finite(expected) or abs(elbow-expected)>1e-6:raise ValueError('mapping_formula_mismatch')
        identity=(mapping,zero,revision,p.get('reference_mode'))
        if self.mapping_identity is not None and identity!=self.mapping_identity:
            raise ValueError('mapping_changed_requires_new_trial')
        self.mapping_identity=identity
        self.last_source=source
        self.accepted_count+=1;self.last_fingerprint=fingerprint
        self.last_frame=dict(kind='DATA',source_timestamp_s=source,shoulder_deg=shoulder,elbow_deg=elbow,age_upper_s=upper_age,lease_age_s=now-issued,
                    challenge_roundtrip_s=now-issued,sequence=sequence,source=p.get('elbow_source'),
                    raw=p)
        return self.last_frame
