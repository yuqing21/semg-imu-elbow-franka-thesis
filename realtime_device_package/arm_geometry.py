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
