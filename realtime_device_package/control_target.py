"""Simulation/demo target smoothing, separate from measured/predicted angles."""
import math

class ElbowControlTarget:
    def __init__(self, max_speed=60., max_acceleration=180.):
        self.max_speed=max_speed
        self.max_acceleration=max_acceleration
        self.reset()

    def reset(self):
        self.timestamp=None
        self.angle=0.
        self.velocity=0.

    def update(self,timestamp,target):
        if not math.isfinite(timestamp) or not math.isfinite(target):
            raise ValueError('nonfinite control target')
        target=max(0.,target)
        if self.timestamp is None:
            self.timestamp=timestamp
            return self.angle
        elapsed=timestamp-self.timestamp
        if elapsed<=0: raise ValueError('control timestamps must increase')
        self.timestamp=timestamp
        # A gap must not advance the command instantly by its whole duration.
        elapsed=min(elapsed,.1)
        steps=max(1,math.ceil(elapsed/.005)); dt=elapsed/steps
        for _ in range(steps):
            error=target-self.angle
            braking=max(0.,math.sqrt(2*self.max_acceleration*abs(error))-
                        self.max_acceleration*dt)
            desired=math.copysign(min(self.max_speed,braking,8*abs(error)),error)
            old=self.velocity
            delta=max(-self.max_acceleration*dt,min(self.max_acceleration*dt,desired-old))
            self.velocity=max(-self.max_speed,min(self.max_speed,old+delta))
            self.angle+=.5*(old+self.velocity)*dt
            if self.angle<0:
                # Numerical boundary projection; logs retain the unconstrained input.
                self.angle=0.; self.velocity=0.
        return self.angle
