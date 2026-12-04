#!/usr/bin/env python3
import importlib.util,json,time,subprocess,re,sys,math
from pathlib import Path
import cv2
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile,ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from builtin_interfaces.msg import Time
from capture_x11 import Capture
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('player',ROOT/'src/gazebo_arm_demo_player/scripts/offline_arm_demo_player.py');player=importlib.util.module_from_spec(spec);spec.loader.exec_module(player)
mapping=player.load_and_validate_mapping(ROOT/'src/gazebo_arm_demo_player/config/joint_mapping.json')
class Recorder(Node):
 def __init__(self):
  super().__init__('comparison_recorder');self.sim=None;self.joints={}
  qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
  self.create_subscription(Clock,'/clock',self.clock,qos)
  self.create_subscription(JointState,'/joint_states',self.state,qos)
  self.client=ActionClient(self,FollowJointTrajectory,'/joint_trajectory_controller/follow_joint_trajectory')
 def clock(self,msg):self.sim=msg.clock.sec+msg.clock.nanosec/1e9
 def state(self,msg):self.joints=dict(zip(msg.name,msg.position))
 def wait(self,future,timeout=20):
  end=time.monotonic()+timeout
  while not future.done():
   if time.monotonic()>end:raise RuntimeError('ROS future timeout')
   rclpy.spin_once(self,timeout_sec=.02)
  return future.result()
 def send(self,points,lead=.5):
  stamp=self.sim+lead
  goal=FollowJointTrajectory.Goal();goal.trajectory.joint_names=mapping['robot_joint_names']
  sec=int(stamp);goal.trajectory.header.stamp=Time(sec=sec,nanosec=int((stamp-sec)*1e9))
  for t,q in points:
   point=JointTrajectoryPoint();point.positions=list(q);point.time_from_start=player.seconds_to_duration(t+.02);goal.trajectory.points.append(point)
  handle=self.wait(self.client.send_goal_async(goal))
  if not handle.accepted:raise RuntimeError('Goal rejected')
  return handle.get_result_async(),stamp+.02
rclpy.init();node=Recorder()
if not node.client.wait_for_server(timeout_sec=30):raise RuntimeError('Controller missing')
end=time.monotonic()+20
while node.sim is None or not node.joints:
 rclpy.spin_once(node,timeout_sec=.05)
 if time.monotonic()>end:raise RuntimeError('Clock or joint state missing')
text=subprocess.check_output(['xwininfo','-root','-tree'],text=True)
match=re.search(r'(0x[0-9a-f]+) "Gazebo":.*? (\d+)x(\d+)\+',text)
if not match:raise RuntimeError('Gazebo window missing')
cap=Capture(int(match[1],16),int(match[2]),int(match[3]))
cv2.imwrite(str(OUT/'view_check.png'),cap.grab())
if '--preview' in sys.argv:
 rclpy.shutdown();sys.exit(0)
manifest=[]
for group,prefix in [('elbow','quzhou'),('combined','jianzhou2')]:
 for index in range(1,6):
  name=f'{prefix}_{index:02d}';path=ROOT/'src/gazebo_arm_demo_player/trajectories'/group/(name+'.json')
  if (OUT/'raw'/f'{name}.json').exists():
   manifest.append(json.loads((OUT/'raw'/f'{name}.json').read_text()));print('RESUME',name,flush=True);continue
  home,stamp=node.send([(0,node.joints.get(j,0)) for j in []] if False else [(0,[node.joints.get(j,q) for j,q in zip(mapping['robot_joint_names'],mapping['robot_home_positions_rad'])]),(2,mapping['robot_home_positions_rad'])])
  result=node.wait(home,30)
  if result.result.error_code!=0:raise RuntimeError(str(result.result))
  for _ in range(15):rclpy.spin_once(node,timeout_sec=.03)
  human=player.load_human_points(path);mapped=player.map_and_validate(human,mapping)
  writer=cv2.VideoWriter(str(OUT/'raw'/f'{name}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(cap.width,cap.height))
  if not writer.isOpened():raise RuntimeError('Video encoder unavailable')
  future,start=node.send(mapped)
  frames=[];next_frame=time.monotonic();deadline=time.monotonic()+max(60,mapped[-1][0]*4)
  print('RECORDING',name,'duration',round(mapped[-1][0],3),flush=True)
  while True:
   rclpy.spin_once(node,timeout_sec=.001)
   if time.monotonic()>=next_frame:
    image=cap.grab();writer.write(image);frames.append({'time_s':node.sim-start,'joint2':node.joints.get('fr3_joint2'),'joint4':node.joints.get('fr3_joint4')});next_frame=time.monotonic()+1/30
   if future.done() and node.sim>=start+mapped[-1][0]+.15:break
   if time.monotonic()>deadline:raise RuntimeError('Recording timed out')
  writer.release();result=future.result().result
  if result.error_code!=0:raise RuntimeError(str(result))
  data={'name':name,'group':group,'trajectory_file':str(path),'sim_start_s':start,'duration_s':mapped[-1][0],'fps':30,'frames':frames,'controller_error_code':result.error_code,'mapping':mapping}
  (OUT/'raw'/f'{name}.json').write_text(json.dumps(data,indent=2));manifest.append(data)
  print('COMPLETE',name,'frames',len(frames),flush=True)
(OUT/'recording_manifest.json').write_text(json.dumps(manifest,indent=2))
node.destroy_node();rclpy.shutdown()
