"""Local UDP angles -> ROS2 Gazebo joint trajectory; no libfranka/robot IP/API."""
import json
import socket
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.clock import Clock,ClockType
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import Trigger
from sensor_msgs.msg import JointState
from rosgraph_msgs.msg import Clock as ClockMessage
from trajectory_msgs.msg import JointTrajectory,JointTrajectoryPoint
from .core import (MAPPING_IDS, LiveInput, Slew, check_spatial_mapping, finite,
                   load_mapping, map_angles, map_spatial_angles)


class Bridge(Node):
    def __init__(self):
        super().__init__('semg_gazebo_realtime')
        defaults=dict(mapping_file='',port=50150,enable_commands=False,allow_demo=False,allow_replay=False,
                      elbow_source='mapped',experiment_mode='shoulder_elbow',max_age_s=.5,
                      command_topic='/joint_trajectory_controller/joint_trajectory',audit_file='')
        for k,v in defaults.items():self.declare_parameter(k,v)
        self.p={k:self.get_parameter(k).value for k in defaults}
        self.m=load_mapping(json.loads(Path(self.p['mapping_file']).read_text()))
        if self.p['experiment_mode'] not in MAPPING_IDS:
            raise ValueError('Bad experiment_mode')
        if self.p['experiment_mode'] == 'spatial_shoulder_elbow':
            check_spatial_mapping(self.m)
            if self.p['elbow_source'] != 'mapped' or self.p['allow_replay']:
                raise ValueError('Spatial mode requires mapped input with a 3D shoulder direction')
        self.live=LiveInput(self.p['elbow_source'],self.p['max_age_s'],self.p['allow_demo'],
                            self.p['allow_replay'],self.p['experiment_mode'])
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.sock.bind(('127.0.0.1',self.p['port']));self.sock.setblocking(False)
        self.pub=self.create_publisher(JointTrajectory,self.p['command_topic'],1)
        self.status=self.create_publisher(String,'/semg_gazebo/status',10)
        self.create_subscription(JointState,'/joint_states',self.feedback,qos_profile_sensor_data)
        self.create_subscription(ClockMessage,'/clock',self.clock,qos_profile_sensor_data)
        self.create_service(Trigger,'~/home',self.home)
        self.create_service(Trigger,'~/stop',self.stop)
        self.create_service(Trigger,'~/resume',self.resume)
        self.feedback_q=None;self.feedback_wall=0.;self.clock_ns=None;self.clock_wall=0.
        self.slew=None;self.mode='homing';self.last_tick=time.monotonic();self.last_report=0.
        self.last_status=None;self.stopped=False;self.audit=None
        if self.p['audit_file']:
            path=Path(self.p['audit_file']);path.parent.mkdir(parents=True,exist_ok=True)
            self.audit=path.open('x',encoding='utf-8',buffering=1)
        self.create_timer(.02,self.tick,clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info('SIMULATION ONLY; local UDP127.0.0.1; waiting for /clock and joint feedback')

    def clock(self,msg):
        ns=msg.clock.sec*10**9+msg.clock.nanosec
        if self.clock_ns is not None and ns<self.clock_ns:
            self.stopped=True;self.mode='clock_reset_requires_resume';self.slew=None;self.live.latest=None
        if self.clock_ns is None or ns>self.clock_ns:self.clock_wall=time.monotonic()
        self.clock_ns=ns

    def feedback(self,msg):
        values=dict(zip(msg.name,msg.position))
        try:q=[values[n] for n in self.m['robot_joint_names']]
        except KeyError:return
        if all(finite(x) for x in q):self.feedback_q=q;self.feedback_wall=time.monotonic()

    def home(self,request,response):
        self.stopped=False;self.mode='homing';self.slew=None;self.live.latest=None
        response.success=True;response.message='Home requested; waits for advancing simulation clock and fresh feedback'
        return response

    def stop(self,request,response):
        self.stopped=True;response.success=True;response.message='Decelerating to hold; no return-to-zero on loss/stop'
        return response

    def resume(self,request,response):
        return self.home(request,response)

    def tick(self):
        now=time.monotonic();dt=now-self.last_tick;self.last_tick=now
        for _ in range(128):
            try:data,_=self.sock.recvfrom(8192)
            except BlockingIOError:break
            try:self.live.accept(json.loads(data.decode('utf-8')),now)
            except (ValueError,UnicodeDecodeError):self.live.latest=None;self.live.reason='malformed_json'
        incoming=self.live.current(now)
        ready=(self.clock_ns is not None and self.clock_ns>0 and now-self.clock_wall<.3
               and self.feedback_q is not None and now-self.feedback_wall<.3)
        clipped=[];q=None;status='waiting_simulation_clock_or_feedback'
        if ready:
            try:
                if self.slew is None:self.slew=Slew(self.m,self.feedback_q)
                if self.stopped:target=None;status='stopped_decelerating_or_holding'
                elif self.mode=='homing':
                    target=self.m['robot_home_positions_rad'];status='homing'
                    if max(abs(a-b) for a,b in zip(self.feedback_q,target))<.01 and max(abs(v) for v in self.slew.v)<.02:
                        self.mode='live';self.live.latest=None
                elif incoming is not None:
                    if incoming['upper_arm_xyz'] is None:
                        target,clipped=map_angles(self.m,incoming['shoulder_deg'],incoming['elbow_deg'])
                    else:
                        target,clipped=map_spatial_angles(self.m,incoming['upper_arm_xyz'],
                                                         incoming['elbow_deg'],self.slew.q)
                    status=self.live.reason
                else:target=None;status=self.live.reason
                if self.p['enable_commands']:
                    q=self.slew.step(target,dt)
                    msg=JointTrajectory();msg.joint_names=self.m['robot_joint_names']
                    # Slew already generates a bounded position stream. An interpolated
                    # future stop point is continually replaced before it can be reached.
                    point=JointTrajectoryPoint();point.positions=q
                    msg.points=[point];self.pub.publish(msg)
                else:status='diagnostics_only_'+status
            except ValueError as exc:status=str(exc);self.slew=None
        if now-self.last_report>=.1:
            record=dict(simulation_only=True,status=status,mode=self.mode,elbow_source=self.p['elbow_source'],
                        experiment_mode=self.p['experiment_mode'],simulation_time_ns=self.clock_ns,
                        enable_commands=self.p['enable_commands'],received_monotonic_s=now,
                        source_age_s=incoming['age_s'] if incoming else None,
                        input=incoming['raw'] if incoming else None,
                        target_positions=q,actual_positions=self.feedback_q,clipped_joints=clipped)
            self.status.publish(String(data=json.dumps(record,allow_nan=False)))
            if self.audit:self.audit.write(json.dumps(record,allow_nan=False)+'\n')
            if status!=self.last_status:self.get_logger().info(status);self.last_status=status
            self.last_report=now

    def destroy_node(self):
        self.sock.close()
        if self.audit:self.audit.close()
        return super().destroy_node()


def main():
    rclpy.init();node=None
    try:node=Bridge();rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        if node:node.destroy_node()
        rclpy.try_shutdown()
