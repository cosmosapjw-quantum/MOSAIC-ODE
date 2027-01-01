"""Three scalar angular IVP diagnostics for P58. No external data or GPU required."""
import json
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.sparse.linalg import expm_multiply
from scipy.special import eval_legendre, spherical_jn

T = np.linspace(0., 1., 101)
D, K = 1/8, 1/4


def peak(a):
    return float(np.max(np.abs(a)))


def grid(n, m):
    if not isinstance(n, int) or n < 3 or not isinstance(m, int) or m < 5:
        raise ValueError("insufficient angular cells")
    mu = (2*np.arange(n)+1)/n-1
    phi = np.arange(m)*(2*np.pi/m)
    return mu, phi


def coefficients(n, m, fit=False):
    """Symmetric positive face rates. The two pole faces carry zero flux."""
    x, _ = grid(n,m)
    faces = 1-(np.arange(n+1)*(2/n)-1)**2
    faces[[0,-1]] = 0.
    edges = faces[1:-1]*(n/2)**2
    diagonal = -(faces[:-1]+faces[1:])*(n/2)**2
    rate = (m/(2*np.pi))**2/(1-x*x)
    if fit:
        f = np.sqrt(1-x*x)
        w = np.diff(np.r_[0.,edges*np.diff(f),0.])
        rate = (2+w/f)/(4*np.sin(np.pi/m)**2)
    if not np.all(np.isfinite(rate) & (rate>0)):
        raise ValueError("invalid azimuthal rates")
    return edges,diagonal,rate


def rhs(y,fit=False):
    n,m=y.shape
    edges,_,rate=coefficients(n,m,fit)
    flux=np.zeros((n+1,m))
    flux[1:-1]=edges[:,None]*np.diff(y,axis=0)
    return np.diff(flux,axis=0)+rate[:,None]*(np.roll(y,1,1)+np.roll(y,-1,1)-2*y)


def angular_exp(y,times=T,d=D,k=K,fit=False):
    """Solve the semi-discrete IVP using all azimuthal modes. No truncation."""
    y=np.asarray(y)
    t=np.asarray(times,dtype=float)
    if (not np.isrealobj(y) or y.ndim!=2 or not np.isfinite(y).all()
            or t.ndim!=1 or not len(t) or not np.all(np.isfinite(t)&(t>=0))
            or not np.isfinite([d,k]).all() or min(d,k)<0):
        raise ValueError("real state and nonnegative finite rates and times required")
    n,m=y.shape
    edge,diag,b=coefficients(n,m,fit)
    avg=y.mean()
    hats=np.fft.rfft(y-avg,axis=1)
    out=np.empty((len(t),)+hats.shape,dtype=complex)
    for j in range(hats.shape[1]):
        vals,v=eigh_tridiagonal(diag-4*np.sin(np.pi*j/m)**2*b,edge)
        out[:,:,j]=(np.exp(np.outer(t,d*vals-k))*(v.T@hats[:,j]))@v.T
    return np.fft.irfft(out,n=m,axis=2)+avg


def sparse_check(n=8,m=15):
    x,p=grid(n,m)
    e=np.zeros((n,m))
    e[0,0]=1.
    # Assemble independently by adding undirected edges once per face.
    w=sparse.lil_matrix((n*m,n*m))
    for i in range(n):
        for j in range(m):
            a=i*m+j
            b=i*m+(j+1)%m
            w[a,b]=w[b,a]=D/((p[1]-p[0])**2*(1-x[i]**2))
            if i+1<n:
                face=.5*(x[i]+x[i+1])
                w[a,a+m]=w[a+m,a]=D*(1-face**2)/(x[1]-x[0])**2
    w=w.tocsr()
    w-=sparse.diags(np.asarray(w.sum(axis=1)).ravel())
    ref=expm_multiply(w,e.ravel(),start=0,stop=1,num=101).reshape(101,n,m)
    ref=e.mean()+np.exp(-K*T[:,None,None])*(ref-e.mean())
    z=angular_exp(e)
    # No clipping. Forward Euler loses positivity above the outgoing rate.
    hcrit=1/(-float(w[0,0])+K*(1-1/e.size))
    invalid=e+2*hcrit*(D*rhs(e)+K*(e.mean()-e))
    return dict(max_difference=peak(z-ref),mass_error=peak(z.sum((1,2))-1),
                min_after_t0=float(z[1:].min()),euler_hcrit=hcrit,
                twice_critical_min=float(invalid.min()))


def harmonic_case(n):
    x,p=grid(n,2*n)
    q=(1-x[:,None]**2)*np.cos(2*p)
    a=np.broadcast_to(.5*(3*x[:,None]**2-1),q.shape)
    f=np.sqrt(1-x[:,None]**2)*np.cos(p)
    mismatch=rhs(f)+2*f
    exact=1+np.exp(-(6*D+K)*T[:,None,None])*(a/4+q/8)
    z=angular_exp(exact[0])
    return dict(n=n,azimuths=2*n,axis_defect=peak(rhs(a)+6*(a-a.mean())),
                quadrature_bias=float(a.mean()),q_defect=peak(rhs(q)+6*q),
                pole_dipole=peak(mismatch[0]),equator_dipole=peak(mismatch[n//2]),
                fitted_pole=peak(rhs(f,True)+2*f),
                fitted_q_defect=peak(rhs(q,True)+6*q),total_error=peak(z-exact),
                mean_drift=peak(z.mean((1,2))-exact[0].mean()),min=float(z.min()))


def ladder(q,nu,L):
    """Real coefficients F_l in sum (2l+1)(-i)^l F_l P_l. F_{L+1}=0."""
    if not isinstance(L,(int,np.integer)) or L<2 or nu<0 or not np.isfinite([nu,q]).all():
        raise ValueError("invalid multipoles")
    ell=np.arange(L+1)
    h=sparse.diags((q*ell[1:]/(2*ell[1:]+1),-nu*(ell>0),
                    -q*(ell[:-1]+1)/(2*ell[:-1]+1)),(-1,0,1),format="csr")
    return expm_multiply(h,(ell==0).astype(float),start=0.,stop=1.,num=101)


def rays(n,q,nu,axis=(3,4,12),steps=1,reference=False):
    """Full S² ordinates. No Legendre coefficients enter the evolution."""
    if not isinstance(steps,int) or steps<1 or nu<0 or not np.isfinite([q,nu]).all():
        raise ValueError("invalid splitting")
    k=np.asarray(axis,dtype=float)
    if k.shape!=(3,) or not np.isfinite(k).all() or not np.any(k):
        raise ValueError("invalid k direction")
    # Avoid a silent zero wavevector when squaring a large finite input.
    if peak(k)>np.sqrt(np.finfo(float).max/3) or peak(k)<np.sqrt(np.finfo(float).tiny):
        k=k/peak(k)
    x,p=grid(n,2*n)
    r=np.sqrt(1-x[:,None]**2)
    chi=(k[2]*x[:,None]+r*(k[0]*np.cos(p)+k[1]*np.sin(p)))/np.linalg.norm(k)
    chi=chi.ravel()
    y=np.ones_like(chi,dtype=complex)
    if reference:
        sol=solve_ivp(lambda t,z: -1j*q*chi*z+nu*(z.mean()-z),
                      (0.,1.),y,t_eval=T,method="DOP853",rtol=1.e-12,atol=1.e-14)
        if not sol.success or sol.y.shape!=(len(chi),len(T)):
            raise RuntimeError(sol.message)
        state=sol.y.T
    else:
        state=np.empty((len(T),len(y)),dtype=complex)
        state[0]=y
        h=1/(100*steps)
        phase=np.exp(-.5j*h*q*chi)
        loss=-np.expm1(-h*nu)
        for i in range(1,len(T)):
            for _ in range(steps):
                y*=phase
                y+=loss*(y.mean()-y)
                y*=phase
            state[i]=y
    # Postprocessing alone uses Legendre polynomials.
    obs=np.stack([(1j)**ell*(state@eval_legendre(ell,chi))/len(chi) for ell in range(3)],axis=1)
    return obs,float(np.max(np.diff(np.mean(abs(state)**2,axis=1))))


def transport():
    q,nu=8.,1.
    ref=ladder(q,nu,48)[:,:3]
    r,_=rays(16,q,nu,reference=True)
    time=[]
    for steps in (1,2,4,8):
        z,d=rays(16,q,nu,steps=steps)
        time.append(dict(substeps=steps,time_error=peak(z-r),largest_norm_increment=d))
    angles=[]
    for n in (8,16,32,64):
        z,_=rays(n,q,nu,steps=8)
        axial,_=rays(n,q,nu,axis=(0,0,1),steps=8)
        angles.append(dict(n=n,nonaxial=peak(z-ref),axial=peak(axial-ref),
                           rotation_defect=peak(axial-z)))
    close=[]
    for phase in (87,111):
        for L in (70,90,110,160):
            f=ladder(phase,0.,L)
            exact=spherical_jn(np.arange(L+1)[None,:],phase*T[:,None])
            close.append(dict(phase=phase,L=L,low=peak(f[:,:3]-exact[:,:3]),
                              full_error=peak(f-exact),retained70=peak(f[:,:71]-exact[:,:71]),
                              tail_fraction=float(np.linalg.norm(f[-1,-8:])/np.linalg.norm(f[-1]))))
    return dict(q=q,nu=nu,axis=[3,4,12],time=time,angles=angles,free=close,
                ladder_refinement=peak(ladder(q,nu,64)[:,:3]-ref))


def moments(n=32):
    """Degree-four cubature on the same cell centres, k=0, l<=2 only."""
    mu,p=grid(n,2*n)
    r=np.sqrt(1-mu[:,None]**2)
    xyz=np.stack([r*np.cos(p),r*np.sin(p),np.broadcast_to(mu[:,None],(n,2*n))],-1)
    xyz=xyz.reshape(-1,3)
    x,y,z=xyz.T
    c=np.array([np.ones(n),mu**2,mu**4])
    w=np.full(n,1/n)
    w+=c.T@np.linalg.solve(c@c.T,[1.,1/3,1/5]-c@w)
    if np.min(w)<=0:
        raise ValueError("nonpositive cubature")
    w=np.repeat(w/(2*n),2*n)
    h=np.stack([np.ones_like(z),x,y,z,3*z*z-1,x*x-y*y,x*y,y*z,z*x],1)
    gram=h.T@(w[:,None]*h)
    project=np.linalg.solve(gram,h.T*w)
    a=np.array([1,2,-2])/3
    b=np.array([2,-1,2])/3
    init=np.stack([1+eval_legendre(2,xyz@a),1+3*(xyz@b)/8,np.ones(len(w))],1)
    coef=project@init
    if peak(h@coef-init)>1e-13:
        raise ValueError("outside closed subspace")
    def evolve(coef,d,k,k2):
        loss=np.array([0.]+[2*d+k]*3+[6*d+k*(1-k2)]*5)
        return h@(np.exp(-T[:,None,None]*loss[None,:,None])*coef)
    u=evolve(coef,1/32,1.5,.1)
    pressure=np.einsum("ti,ij,ik->tjk",u[:,:,0]*w,xyz,xyz)
    current=(u[:,:,1]*w)@xyz
    expected=np.eye(3)/3+np.exp(-1.5375*T[:,None,None])*(np.outer(a,a)-np.eye(3)/3)/5
    p4=eval_legendre(4,z)
    test=1+eval_legendre(2,z)/4+(x*x-y*y)/8
    z2=evolve((project@test)[:,None],D,K,0.)[:,:,0]
    return dict(min_weight=float(w.min()),pressure_error=peak(pressure-expected),
                axial_excess=float(a@pressure[-1]@a-1/3),
                current_error=peak(current-np.exp(-1.5625*T[:,None])*b/8),
                axial_current=float(current[-1]@b),energy_flux=peak((u[:,:,2]*w)@xyz),
                raw_pressure_error=peak(xyz.T@(init[:,0,None]*xyz)/len(w)-expected[0]),
                mass_drift=peak(w@u-1),p4_residual=peak(h@(project@p4)-p4),
                closed_error=peak(z2-1-np.exp(-T[:,None])*(test-1)))


def run():
    return dict(schema="p58.angular.1",numpy=np.__version__,scipy=scipy.__version__,
                released=False,sparse=sparse_check(),sparse2048=sparse_check(32,64),
                moments=moments(),D=D,K=K,
                grid=[harmonic_case(n) for n in (8,16,32,64)],transport=transport())


if __name__=="__main__":
    with Path(sys.argv[1]).open("x") as f:
        json.dump(run(),f,indent=2,allow_nan=False)
        f.write("\n")
