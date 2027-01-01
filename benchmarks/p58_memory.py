"""P58 CPU experiments, single dimensionless history per example."""
import json
import sys
from pathlib import Path

import numpy as np
import scipy
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp, quad_vec
from scipy.special import exprel, gammaln, hyp1f1
from scipy.stats import poisson


def peak(x):
    return float(np.max(np.abs(x)))


def history(v, nu, beta, tol=1e-12):
    """Unequal detector rates on the same reversible nearest-neighbour ring."""
    v=np.asarray(v,dtype=float)
    b=np.asarray(beta,dtype=float)
    if (not np.isfinite(nu) or not 0<=nu<=256 or not 1e-14<=tol<=1e-3
            or v.ndim!=1 or len(v)<3 or not np.all((0<=v)&(v<=1))
            or b.ndim!=1 or not len(b) or not np.all((0<=b)&(b<=10000))):
        raise ValueError("unsupported history")
    m=int(poisson.isf(tol,nu))
    # Inverse CDF near one can undershoot the requested survival cutoff.
    # This checks truncation only. FP64 coefficient error remains separate.
    while poisson.sf(m,nu)>tol:
        m+=1
    j=np.arange(m+1)
    a=np.vstack([poisson.pmf(j,nu),np.zeros((len(b),m+1))])
    if nu==0:
        a[1:,0]=-np.expm1(-b)
    else:
        for row,r in enumerate(b,1):
            # Negative hypergeometric arguments on both sides of resonance.
            c=1 if r>=nu else j+1
            a[row]=r*np.exp(j*np.log(nu)-gammaln(j+2)-min(r,nu))*hyp1f1(
                c,j+2,-abs(r-nu))
    if not np.isfinite(a).all() or a.min()<0:
        raise ArithmeticError("weight failure")
    result=np.zeros((len(a),len(v)))
    x=v.copy()
    for i in range(m+1):
        result+=a[:,i,None]*x
        if i<m:
            x=(np.roll(x,1)+np.roll(x,-1))*.5
    return result,m,float(poisson.sf(m,nu))


def audit_memory():
    v=(np.arange(64)<11).astype(float)
    out=[]
    for nu in (0.,2.,16.,64.,256.):
        b=np.array([0.,.125,nu,nu+1e-10,2*nu,10000.])
        z,m,tail=history(v,nu,b)
        # Independent Fourier transfer with analytic coalescing exponential limit.
        lam=nu*(np.cos(2*np.pi*np.fft.fftfreq(len(v)))-1)
        amp=b[:,None]*np.exp(np.maximum(-b[:,None],lam))*exprel(-abs(b[:,None]+lam))
        ref=np.fft.ifft(np.vstack([np.exp(lam),amp])*np.fft.fft(v)).real
        out.append(dict(nu=nu,beta=b.tolist(),actions=m,tail=tail,
                        joint_actions=int(poisson.isf(1e-12,max(b.max(),nu))),
                        max_error=peak(z-ref),minimum=float(z.min()),
                        mass_error=peak(z.mean(1)-v.mean()*np.r_[1.,-np.expm1(-b)]),
                        matched_shortcut_error=peak(z[3]-z[-1])))
    return out


def area(x):
    """Signed ordered readout for a constant phase difference."""
    if not np.isfinite(x):
        raise ValueError("nonfinite beat")
    if abs(x)<.01:
        return x*(1/6+x*x*(-1/120+x*x*(1/5040-x*x/362880)))
    return (x-np.sin(x))/x**2


def interference():
    data=[]
    for d in (0.,1e-9,.25,-.25,2*np.pi,18*np.pi):
        def f(t):
            rate=np.exp(1j*d*t)
            j=t if d==0 else np.expm1(1j*d*t)/(1j*d)
            return np.array([rate.real,rate.imag,(np.conj(j)*rate).imag])
        z,_=quad_vec(f,0.,1.,epsabs=1e-13,epsrel=1e-13)
        exact=np.exp(.5j*d)*np.sinc(d/(2*np.pi))
        dt=1/16
        # Wrong-model control. Discard the ordered within-cell integral.
        inc=dt*np.exp(1j*d*dt*(np.arange(16)+.5))
        polygon=float(np.imag(np.vdot(np.cumsum(inc)-inc,inc)))
        data.append(dict(delta=float(d),amplitude=float(abs(exact)),ordered=float(area(d)),
                         error=max(float(abs(exact-complex(*z[:2]))),float(abs(area(d)-z[2]))),
                         naive_area=0. if d==0 else float((d-np.sin(d))/d**2),
                         polygon=polygon))
    # Exact half-step composition retains information absent in a channel count.
    d=.25
    h=.5
    inc=h*np.exp(.5j*d*h)*np.sinc(h*d/(2*np.pi))
    joined=2*h*h*area(h*d)+(inc.conjugate()*inc*np.exp(1j*d*h)).imag
    x=np.array([.5,0.,.5])
    y=np.array([0.,1.,0.])
    t=np.arange(3)*.5
    return dict(cases=data,composition=peak(joined-area(d)),
                window_mean_gap=peak((x-y)@t),
                window_phase_gap=peak((x-y)@np.exp(2j*np.pi*t)),
                rounded_beat=float((1e16+.25)-1e16))


def rates(t,reverse):
    return (8*(1-t),8*t) if reverse else (8*t,8*(1-t))


def cascade(t,reverse,order):
    """Direct positive Duhamel quadrature on [0,t]."""
    if not np.isfinite(t) or not 0<=t<=1 or not isinstance(order,int) or order<1:
        raise ValueError("invalid panel")
    x,w=leggauss(order)
    s=t*(1+x)/2
    a,_=rates(s,reverse)
    A=lambda u: 4*u*(2-u) if reverse else 4*u*u
    rem=4*(t-s)*((t+s) if reverse else (2-t-s))
    born=t*w*a*np.exp(-A(s))/2
    return np.array([np.exp(-A(t)),born@np.exp(-rem),born@(-np.expm1(-rem))])


def audit_cascade():
    t=np.linspace(0,1,101)
    result=[]
    for reverse in (False,True):
        def rhs(s,u):
            a,b=rates(s,reverse)
            return [-a*u[0],a*u[0]-b*u[1],b*u[1]]
        ref=solve_ivp(rhs,(0.,1.),[1.,0.,0.],method="DOP853",t_eval=t,
                      rtol=1e-13,atol=1e-15)
        if not ref.success:
            raise RuntimeError(ref.message)
        for n in (4,8,16):
            z=np.array([cascade(s,reverse,n) for s in t])
            f=z[-1]
            photons=f[1]+2*f[2]
            energy=2*f[1]+3*f[2]
            result.append(dict(reverse=reverse,order=n,final=f.tolist(),
                               photons=float(photons),energy=float(energy),
                               min=float(z.min()),mass=peak(z.sum(1)-1),
                               mismatch=peak(z-ref.y.T),rhs_calls=ref.nfev,
                               frozen_error=peak(f-[np.exp(-4),4*np.exp(-4),1-5*np.exp(-4)])))
    return result


def ray(theta,eps,order):
    """X20-style shared history evaluation for passive null rays."""
    theta=np.asarray(theta)
    if not np.isfinite(theta).all() or not np.isfinite(eps) or abs(eps)>1:
        raise ValueError("invalid ray")
    x,w=leggauss(order)
    t=(x+1)/2
    shear=eps*4*t*(1-t)
    # Axisymmetric scale factors with unit endpoints and constant volume.
    p=np.stack([np.sin(theta),np.cos(theta)],-1)
    metric=np.stack([np.exp(-2*shear),np.exp(4*shear)],1)
    E=np.sqrt((p*p)@metric.T)
    X=((.5*w/E)@metric)*p
    return np.arctan2(X[...,0],X[...,1]),X


def ray_audit():
    theta=np.linspace(0,np.pi,101)
    p=np.stack([np.sin(theta),np.cos(theta)],-1)
    data=[]
    for eps in (0.,.2,-.2,.8):
        def velocity(t):
            u=eps*4*t*(1-t)
            q=p*np.array([np.exp(-2*u),np.exp(4*u)])
            return q/np.sqrt(np.sum(p*q,axis=1,keepdims=True))
        ref,_=quad_vec(velocity,0.,1.,epsabs=1e-13,epsrel=1e-13)
        for n in (4,8,16,32):
            a,X=ray(theta,eps,n)
            data.append(dict(eps=eps,order=n,deflection=peak(a-theta),
                             position_error=peak(X-ref),boundary=peak((a-theta)[[0,50,100]]),
                             min_step=float(np.min(np.diff(a))),
                             temperature_error_from_endpoints=peak(.1*(np.cos(2*a)-np.cos(2*theta)))))
    return data


def run():
    return dict(schema="p58.memory.1",released=False,numpy=np.__version__,
                scipy=scipy.__version__,memory=audit_memory(),interference=interference(),
                cascade=audit_cascade(),ray=ray_audit())


if __name__=="__main__":
    data=run()
    with Path(sys.argv[1]).open("x") as out:
        json.dump(data,out,indent=2,allow_nan=False)
        out.write("\n")
