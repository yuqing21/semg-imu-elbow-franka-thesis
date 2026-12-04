"""Pure-Python local-live input validation, mapping and bounded simulation targets."""
import math


MAPPING_IDS = {
    'single_elbow': 'single_display',
    'shoulder_elbow': 'combined_model_zero_relative',
    'spatial_shoulder_elbow': 'spatial_imu_forward_reference_model_zero',
}


def finite(x):
    return not isinstance(x,bool) and isinstance(x,(int,float)) and math.isfinite(x)


def load_mapping(data):
    if data.get('simulation_only') is not True or data.get('enabled') is not True:
        raise ValueError('Mapping must explicitly enable simulation_only')
    names=data['robot_joint_names']
    if len(names)!=7 or len(set(names))!=7 or not all(isinstance(n,str) and n for n in names):
        raise ValueError('Require seven unique joint names')
    for key in ('robot_home_positions_rad','robot_joint_min_rad','robot_joint_max_rad',
                'robot_velocity_limits_rad_s','robot_acceleration_limits_rad_s2'):
        if len(data[key])!=7 or not all(finite(x) for x in data[key]):
            raise ValueError('Bad mapping vector: '+key)
    for lo,q,hi,v,a in zip(data['robot_joint_min_rad'],data['robot_home_positions_rad'],
                          data['robot_joint_max_rad'],data['robot_velocity_limits_rad_s'],
                          data['robot_acceleration_limits_rad_s2']):
        if not lo<=q<=hi or v<=0 or a<=0:
            raise ValueError('Invalid home/limit/derivative bounds')
    indices=[names.index(data['human_'+role+'_to_robot_joint']) for role in ('shoulder','elbow')]
    if indices[0]==indices[1]:raise ValueError('Shoulder and elbow joints must differ')
    for role in ('shoulder','elbow'):
        if data[role+'_sign'] not in (-1,1) or not finite(data[role+'_scale']) or data[role+'_scale']<=0:
            raise ValueError('Bad sign or scale')
    return data


class LiveInput:
    def __init__(self,source='display',max_age=.5,allow_demo=False,allow_replay=False,experiment_mode=None):
        if source not in ('display','model_raw','mapped'):raise ValueError('Bad elbow source')
        if not finite(max_age) or not 0 < max_age <= 2.:raise ValueError('max_age must be in (0, 2] seconds')
        self.source=source;self.max_age=max_age;self.allow_demo=allow_demo
        self.allow_replay=allow_replay;self.experiment_mode=experiment_mode
        self.session=None;self.sequence=-1;self.old_sessions=set()
        self.latest=None;self.reason='waiting_input'

    def accept(self,p,now):
        self.latest=None
        self.reason='invalid_packet'
        if not isinstance(p,dict) or p.get('schema')!='semg-gazebo-angles/v1':return False
        sequence=p.get('sequence');session=p.get('session')
        if type(sequence) is not int or sequence<0 or not isinstance(session,str) or not session:return False
        if session in self.old_sessions:return False
        if self.session!=session:
            if self.session is not None:self.old_sessions.add(self.session)
            self.session=session;self.sequence=-1
        if sequence<=self.sequence:
            self.reason='duplicate_or_out_of_order';return False
        self.sequence=sequence
        if p.get('mode') not in ('LIVE','DEMO','REPLAY'):
            self.reason='unknown_input_mode';return False
        if p['mode']=='DEMO' and not self.allow_demo:
            self.reason='demo_not_enabled';return False
        if p['mode']=='REPLAY' and not self.allow_replay:
            self.reason='replay_not_enabled';return False
        if self.experiment_mode == 'spatial_shoulder_elbow' and p['mode'] == 'REPLAY':
            self.reason='spatial_recording_unavailable';return False
        if p.get('phase')!='running' or p.get('valid') is not True:
            self.reason='preparation_or_invalid_prediction';return False
        sent=p.get('sent_monotonic_s');acquired=p.get('timestamp_s')
        if not finite(sent) or not finite(acquired):return False
        # Both processes run locally on Ubuntu. Do not use this formula across hosts.
        age=now-(acquired if p['mode']=='LIVE' else sent)
        if age<-.05 or age>self.max_age or now-sent<-.05 or now-sent>self.max_age:
            self.reason='stale_or_wrong_clock';return False
        shoulder=p.get('filtered_shoulder_deg')
        elbow=p.get('filtered_elbow_deg' if self.source=='display' else 'model_elbow_deg')
        if self.source=='mapped':
            if p.get('mapping_ready') is not True or p.get('experiment_mode')!=self.experiment_mode:
                self.reason='mapping_not_ready_or_experiment_mode_mismatch';return False
            expected=MAPPING_IDS.get(self.experiment_mode)
            if p['mode']=='REPLAY':expected='recorded_human_targets'
            if p.get('mapping_id')!=expected:
                self.reason='mapping_id_mismatch';return False
            shoulder=p.get('mapping_shoulder_deg');elbow=p.get('mapping_elbow_deg')
        if self.experiment_mode=='single_elbow':shoulder=0.0
        if not finite(shoulder) or not finite(elbow):return False
        direction = None
        if self.experiment_mode == 'spatial_shoulder_elbow':
            direction = p.get('mapping_upper_arm_xyz')
            if (not isinstance(direction, list) or len(direction) != 3
                    or not all(finite(value) and abs(value) <= 1.001 for value in direction)
                    or not .98 <= math.hypot(*direction) <= 1.02):
                self.reason = 'invalid_spatial_shoulder_direction'
                return False
        self.latest=dict(shoulder_deg=shoulder,elbow_deg=elbow,age_s=max(0.,age),
                         acquisition=acquired,received=now,raw=p,upper_arm_xyz=direction)
        self.reason='live' if p['mode']=='LIVE' else p['mode']
        return True

    def current(self,now):
        if self.latest is None:return None
        if now-self.latest['received']>self.max_age:
            self.reason='input_timeout';return None
        if self.latest['raw']['mode']=='LIVE' and now-self.latest['acquisition']>self.max_age:
            self.reason='source_timeout';return None
        return self.latest


def map_angles(mapping,shoulder_deg,elbow_deg):
    q=mapping['robot_home_positions_rad'][:];clipped=[]
    for role,angle in (('shoulder',shoulder_deg),('elbow',elbow_deg)):
        if angle<0. or angle>90.:clipped.append(role+'_human_range')
        j=mapping['robot_joint_names'].index(mapping['human_'+role+'_to_robot_joint'])
        requested=q[j]+mapping[role+'_sign']*mapping[role+'_scale']*math.radians(max(0.,min(90.,angle)))
        q[j]=max(mapping['robot_joint_min_rad'][j],min(mapping['robot_joint_max_rad'][j],requested))
        if abs(q[j]-requested)>1e-9:clipped.append(role+'_joint_limit')
    return q,clipped


def check_spatial_mapping(mapping):
    if (mapping['robot_joint_names'][:4] != [f'fr3_joint{i}' for i in range(1, 5)]
            or mapping['robot_home_positions_rad'][:3] != [0, math.pi / 2, 0]
            or mapping['human_shoulder_to_robot_joint'] != 'fr3_joint2'
            or mapping['human_elbow_to_robot_joint'] != 'fr3_joint4'
            or mapping['shoulder_sign'] != -1 or mapping['shoulder_scale'] != 1):
        raise ValueError('Spatial mode requires the original gazebo_video FR3 shoulder geometry')


def map_spatial_angles(mapping, direction, elbow_deg, previous):
    """Map human right/forward/up into the rotated FR3's J1/J2 shoulder."""
    x, y, z = direction
    targets, clipped = map_angles(mapping, 0., elbow_deg)
    lo, hi = mapping['robot_joint_min_rad'], mapping['robot_joint_max_rad']
    radial = math.hypot(x, z)
    pitch = math.atan2(radial, y)
    if radial < .05:  # The azimuth is undefined close to the J1 axis.
        candidates = [(previous[0], pitch), (previous[0], -pitch)]
    else:
        roll = math.atan2(-x, -z)
        other_roll = roll - math.pi if roll >= 0 else roll + math.pi
        candidates = [(roll, pitch), (other_roll, -pitch)]
    feasible = [q for q in candidates if all(lo[j] <= q[j] <= hi[j] for j in range(2))]
    requested = min(feasible or candidates,
                    key=lambda q: math.hypot(q[0] - previous[0], q[1] - previous[1]))
    for j in range(2):
        targets[j] = max(lo[j], min(hi[j], requested[j]))
        if targets[j] != requested[j]:
            clipped.append(f'spatial_joint{j + 1}_limit')
    return targets, clipped


class Slew:
    def __init__(self,mapping,initial):
        self.m=mapping;self.q=list(initial);self.v=[0.]*7
        if len(initial)!=7 or any(not finite(q) or not lo<=q<=hi for q,lo,hi in
                zip(initial,mapping['robot_joint_min_rad'],mapping['robot_joint_max_rad'])):
            raise ValueError('Feedback outside mapping bounds')

    def step(self,target,dt):
        dt=min(.02,max(0.,dt))
        for j in range(7):
            a=self.m['robot_acceleration_limits_rad_s2'][j]
            vmax=self.m['robot_velocity_limits_rad_s'][j]
            error=0. if target is None else target[j]-self.q[j]
            desired=0. if target is None else math.copysign(min(vmax,6*abs(error),
                    max(0.,math.sqrt(2*a*abs(error))-a*dt)),error)
            old=self.v[j]
            self.v[j]+=max(-a*dt,min(a*dt,desired-old))
            self.q[j]+=.5*(old+self.v[j])*dt
            lo,hi=self.m['robot_joint_min_rad'][j],self.m['robot_joint_max_rad'][j]
            if self.q[j]<lo or self.q[j]>hi:
                self.q[j]=max(lo,min(hi,self.q[j]));self.v[j]=0.
        return self.q[:]
