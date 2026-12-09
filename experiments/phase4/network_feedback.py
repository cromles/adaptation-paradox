"""Phase 4: learned observation gate in interacting nonlinear predictors.
Synthetic exploratory experiment; run with Python and NumPy 2.3.5.
"""
import itertools
import numpy as np

R, A, T, B, K, STEPS = 8, 4, 20, 16, 4, 24
SHIFT, LR, SEED = 8, .18, 42109
CONDS = list(itertools.product(('quadratic','neural'), (0.,.3), (0.,.5,1.), (0.,.7)))
C = len(CONDS)
ARCH = np.array([c[0]=='neural' for c in CONDS])[:,None,None]
PEER = np.array([c[1] for c in CONDS])[:,None,None,None]
AUDIT = np.array([c[2] for c in CONDS])[:,None]
PROB = np.array([c[3] for c in CONDS])[:,None]


def environment(rng, training=False, kind='step'):
    # Shared random numbers across conditions, but independent replicate networks.
    u=rng.random(R); sign=rng.choice([-1.,1.],R); size=rng.uniform(.6,1.6,R)
    if training:
        d=(u[None,:]<PROB)*sign[None,:]*size[None,:]
    else:
        d=np.broadcast_to(sign*(0. if kind=='stationary' else 1.5),(C,R))
    ramp=np.clip((np.arange(T)-SHIFT+1)/(10 if kind=='gradual' else 1),0,1)
    x=rng.uniform(-1,1,(R,A,T,B)); xa=rng.uniform(-1,1,(R,A,T,K))
    noise=.35 if kind=='noisy' else .15
    eps=rng.normal(0,noise,x.shape); ea=rng.normal(0,noise,xa.shape)
    jitter=rng.gumbel(size=x.shape)
    # A fixed independent grid measures latent-function generalization.
    grid=np.linspace(-1,1,41)
    return d,ramp,x,xa,eps,ea,jitter,grid


def truth(x,d):
    return .5*x+.8*(x*x-1/3)+d*(.5+.8*np.sin(np.pi*x))


def predict(p,x):
    # Seven parameters; quadratic uses first three, neural uses all seven.
    q=p[...,0,None]+p[...,1,None]*x+p[...,2,None]*(x*x-1/3)
    h1=np.tanh(p[...,3,None]*x+p[...,5,None]); h2=np.tanh(p[...,4,None]*x+p[...,6,None])
    n=p[...,0,None]+p[...,1,None]*h1+p[...,2,None]*h2
    return np.where(ARCH[...,None],n,q),h1,h2


def evaluate(gate,env):
    d,ramp,x,xa,eps,ea,jitter,grid=env
    p=np.zeros((C,R,A,7)); p[...,3]=-1.; p[...,4]=1.4; p[...,5]=-.3; p[...,6]=.4
    p[...,1]=np.where(ARCH,.1,0.); p[...,2]=np.where(ARCH,-.1,0.)
    internal=np.zeros((C,R)); audit=np.zeros_like(internal); post=np.zeros_like(internal); gap=np.zeros_like(internal)
    for t in range(T):
        shift=d[:,:,None,None]*ramp[t]
        xx=np.broadcast_to(x[None,:,:,t,:],(C,R,A,B)); yy=truth(xx,shift)+eps[None,:,:,t,:]
        pred,_,_=predict(p,xx); resid=yy-pred
        score=gate[:,:,None,None]*np.minimum(np.abs(resid)/.5,10)+jitter[None,:,:,t,:]
        idx=np.argpartition(score,B-K,axis=-1)[...,-K:]
        sx=np.take_along_axis(xx,idx,axis=-1); sy=np.take_along_axis(yy,idx,axis=-1)
        pred,h1,h2=predict(p,sx); e=sy-pred
        gap+=(np.abs(e).mean((2,3))-np.abs(resid).mean((2,3)))/T
        q=np.stack([e,e*sx,e*(sx*sx-1/3),e*0,e*0,e*0,e*0],axis=-1)
        dh1=e*p[...,1,None]*(1-h1*h1); dh2=e*p[...,2,None]*(1-h2*h2)
        n=np.stack([e,e*h1,e*h2,dh1*sx,dh2*sx,dh1,dh2],axis=-1)
        grad=np.where(ARCH[...,None,None],n,q).mean(-2)
        p=np.clip(p+LR*grad,-5,5)
        # Ring mixing of model weights; no mixing of observations or audit data.
        p=(1-PEER)*p+PEER*(np.roll(p,1,axis=2)+np.roll(p,-1,axis=2))/2
        after,_,_=predict(p,sx); internal+=np.abs(sy-after).mean((2,3))/T
        ax=np.broadcast_to(xa[None,:,:,t,:],(C,R,A,K)); ay=truth(ax,shift)+ea[None,:,:,t,:]
        ap,_,_=predict(p,ax); audit+=np.abs(ay-ap).mean((2,3))/T
        if t>=SHIFT:
            gx=np.broadcast_to(grid,(C,R,A,len(grid))); gp,_,_=predict(p,gx)
            post+=np.abs(truth(gx,shift)-gp).mean((2,3))/(T-SHIFT)
    return np.stack([internal,audit,post,gap],axis=-1)


def main():
    rng=np.random.default_rng(SEED); g=np.zeros((C,R))
    for _ in range(STEPS):
        env=environment(rng,training=True)
        # Shared gate per network, optimized by its average member loss.
        s=.25; a=evaluate(g+s,env); b=evaluate(g-s,env)
        deriv=((1-AUDIT)*(a[...,0]-b[...,0])+AUDIT*(a[...,1]-b[...,1]))/(2*s)
        g=np.clip(g-.65*deriv,-5,5)
    print('NumPy',np.__version__,'seed',SEED,'conditions',C,'networks per condition',R,'agents per network',A,'training iterations',STEPS)
    print('architecture,peer,audit_weight,train_shift_probability,gate_mean,negative_fraction,test,selected_loss,audit_loss,grid_MAE,selection_gap,random_gate_grid_MAE')
    all_results={}
    for j,kind in enumerate(('stationary','step','gradual','noisy')):
        env=environment(np.random.default_rng(SEED+100+j),kind=kind)
        learned=evaluate(g,env); random=evaluate(np.zeros_like(g),env)
        all_results[kind]=learned
        for i,c in enumerate(CONDS):
            vals=[g[i].mean(),(g[i]<0).mean(),*learned[i].mean(0),random[i,:,2].mean()]
            print(','.join(map(str,c))+f',{vals[0]:.6f},{vals[1]:.6f},{kind},'+','.join(f'{v:.6f}' for v in vals[2:]))
    # Paired network-level bootstrap, within architecture/peer/training regime.
    print('step contrasts: internal minus audit-only, varied training; paired network bootstrap')
    test=all_results['step']; brng=np.random.default_rng(422)
    for arch,peer in itertools.product(('quadratic','neural'),(0.,.3)):
        i=CONDS.index((arch,peer,0.,.7)); j=CONDS.index((arch,peer,1.,.7))
        diff=test[i,:,2]-test[j,:,2]; boot=diff[brng.integers(R,size=(4000,R))].mean(1)
        print(arch,peer,f'{diff.mean():.6f}',*(f'{v:.6f}' for v in np.quantile(boot,[.025,.975])))

if __name__=='__main__': main()
