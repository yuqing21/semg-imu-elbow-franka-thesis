"""Three-dimensional schematic, using IMU rotation and model elbow flexion."""
import math


def multiply(a, b):
    w,x,y,z=a; v,i,j,k=b
    return (w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v)


def rotate(q, p):
    norm=math.sqrt(sum(v*v for v in q))
    q=tuple(v/norm for v in q)
    return multiply(multiply(q,(0,*p)),(q[0],-q[1],-q[2],-q[3]))[1:]


def arm_points(baseline, current, elbow_deg, upper=.27, forearm=.23):
    delta=multiply(current,(baseline[0],-baseline[1],-baseline[2],-baseline[3]))
    elbow=rotate(delta,(0,0,-upper))
    angle=math.radians(elbow_deg)
    fore=rotate(delta,(0,forearm*math.sin(angle),-forearm*math.cos(angle)))
    return elbow,tuple(elbow[i]+fore[i] for i in range(3))


def forward_heading(direction):
    """Use a comfortable forward raise to align the IMU horizontal axes."""
    x, y, z = direction
    lift = math.degrees(math.atan2(math.hypot(x, y), -z))
    if not 25 <= lift <= 65:
        raise ValueError('Use a forward raise of roughly 30–60 degrees')
    return math.atan2(x, y)


def align_forward(direction, heading):
    x, y, z = direction
    c, s = math.cos(heading), math.sin(heading)
    return (c*x - s*y, s*x + c*y, z)
