"""Allocation-free RK4 and reorthogonalized QR for the four-state Duffing flow.

The independent LAPACK/RK4 reference is retained in numeric_reference.py.
All state and tangent calculations use float64. Observations are quantized
to float32 only after a fully verified simulation is accepted.
"""
import numpy as np
from numba import njit

@njit(cache=True,inline='always')
def rhs_into(out,z,p,t):
    d,a1,b1,a2,b2,k,g,w=p
    x1,v1,x2,v2=z[0],z[1],z[2],z[3]
    out[0]=v1
    out[1]=-d*v1+a1*x1-b1*x1**3+k*(x2-x1)+g*np.cos(w*t)
    out[2]=v2
    out[3]=-d*v2-a2*x2-b2*x2**3-k*(x2-x1)
    c1=a1-k-3*b1*x1**2;c2=-a2-k-3*b2*x2**2
    for j in range(4):
        q0,q1,q2,q3=z[4+j],z[8+j],z[12+j],z[16+j]
        out[4+j]=q1;out[8+j]=c1*q0-d*q1+k*q2
        out[12+j]=q3;out[16+j]=k*q0+c2*q2-d*q3

@njit(cache=True,inline='always')
def qr_reorthogonalize(z,logs):
    # Two-pass modified Gram-Schmidt. The second pass controls loss of
    # orthogonality; the diagonal R values are the residual column norms.
    for j in range(4):
        for repeat in range(2):
            for i in range(j):
                dot=0.
                for row in range(4):dot+=z[4+4*row+i]*z[4+4*row+j]
                for row in range(4):z[4+4*row+j]-=dot*z[4+4*row+i]
        norm=0.
        for row in range(4):norm+=z[4+4*row+j]**2
        norm=np.sqrt(norm)
        if not np.isfinite(norm) or norm<1e-200:return 3
        logs[j]+=np.log(norm)
        for row in range(4):z[4+4*row+j]/=norm
    return 0

@njit(cache=True)
def advance(x,q,p,t0,h,duration,qr_interval=.5,save_dt=.1):
    n=int(round(duration/h));qr_steps=int(round(qr_interval/h));save_steps=int(round(save_dt/h))
    z=np.empty(20);z[:4]=x;z[4:]=q.ravel();a=np.empty(20);b=np.empty(20);c=np.empty(20);d=np.empty(20);temp=np.empty(20)
    logs=np.zeros(4);observations=np.empty((n//save_steps,4));ci=0
    for step in range(n):
        t=t0+step*h;rhs_into(a,z,p,t)
        for j in range(20):temp[j]=z[j]+.5*h*a[j]
        rhs_into(b,temp,p,t+.5*h)
        for j in range(20):temp[j]=z[j]+.5*h*b[j]
        rhs_into(c,temp,p,t+.5*h)
        for j in range(20):temp[j]=z[j]+h*c[j]
        rhs_into(d,temp,p,t+h)
        for j in range(20):z[j]+=h*(a[j]+2*b[j]+2*c[j]+d[j])/6
        if not np.isfinite(z[0]+z[1]+z[2]+z[3]) or max(abs(z[0]),abs(z[1]),abs(z[2]),abs(z[3]))>100.:
            return z[:4],q,logs,observations,1
        if (step+1)%qr_steps==0:
            code=qr_reorthogonalize(z,logs)
            if code:return z[:4],q,logs,observations,code
        if (step+1)%save_steps==0:
            for j in range(4):observations[ci,j]=z[j]
            ci+=1
    return z[:4].copy(),z[4:].copy().reshape((4,4)),logs,observations,0

@njit(cache=True)
def integrate_augmented_no_qr(z,p,h,duration):
    a=np.empty(20);b=np.empty(20);c=np.empty(20);d=np.empty(20);temp=np.empty(20);z=z.copy()
    for step in range(int(round(duration/h))):
        t=step*h;rhs_into(a,z,p,t)
        for j in range(20):temp[j]=z[j]+.5*h*a[j]
        rhs_into(b,temp,p,t+.5*h)
        for j in range(20):temp[j]=z[j]+.5*h*b[j]
        rhs_into(c,temp,p,t+.5*h)
        for j in range(20):temp[j]=z[j]+h*c[j]
        rhs_into(d,temp,p,t+h)
        for j in range(20):z[j]+=h*(a[j]+2*b[j]+2*c[j]+d[j])/6
    return z
