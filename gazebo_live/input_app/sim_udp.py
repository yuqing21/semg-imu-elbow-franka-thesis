"""Local Ubuntu GUI -> ROS2 simulation packets; never controls a robot directly."""
import json
import os
import socket
import time
import uuid


class SimulationSender:
    def __init__(self):
        self.socket=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.address=('127.0.0.1',int(os.environ.get('SEMG_SIM_PORT','50150')))
        self.session=uuid.uuid4().hex
        self.sequence=0
        self.last_error=None

    def send(self,record):
        if 'valid' not in record or record.get('event'):
            return
        packet=dict(record,schema='semg-gazebo-angles/v1',session=self.session,
                    sequence=self.sequence,sent_monotonic_s=time.monotonic())
        self.sequence+=1
        try:
            self.socket.sendto(json.dumps(packet,allow_nan=False).encode('utf-8'),self.address)
            self.last_error=None
        except (OSError,ValueError,TypeError) as exc:
            # ROS diagnostics detects loss; GUI inference/recording must continue.
            self.last_error=str(exc)
