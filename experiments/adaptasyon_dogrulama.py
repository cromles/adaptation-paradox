import numpy as np

# Four online mean estimators; matched data count for B, C, D.
# External environment is exogenous, with Gaussian observation noise.
N, T, SHIFT, BATCH, K, ALPHA = 1000, 100, 40, 128, 32, 0.25

def run(delta=2., fraction=.25, seed=20261209, restore=False, noise=.5):
    rng=np.random.default_rng(seed)
    k=int(BATCH*fraction)
    m=np.zeros((4,N)); err=np.zeros((4,N,T)); obs=np.zeros_like(err)
    for t in range(T):
        x=0. if t<SHIFT else delta
        y=x+rng.normal(0,noise,(N,BATCH))
        synthetic=rng.normal(0,noise,(N,k))
        # First k independently generated observations are an unbiased random subset.
        a=y-m[0,:,None]; b=y-m[1,:,None]; d=y[:,:k]-m[3,:,None]
        b=np.take_along_axis(b,np.argpartition(np.abs(b),k-1,axis=1)[:,:k],axis=1)
        c=synthetic # samples centered at C's own current estimate
        residuals=[a,b,c,d]
        if restore and t>=70:
            residuals=[a,y[:,:k]-m[1,:,None],y[:,:k]-m[2,:,None],d]
        for j,r in enumerate(residuals):
            # Error metrics refer to the estimate BEFORE observing/updating.
            err[j,:,t]=np.abs(x-m[j]); obs[j,:,t]=np.mean(np.abs(r),axis=1)
            m[j]+=ALPHA*r.mean(axis=1)
    return err,obs

def summary(err,obs):
    for i,name in enumerate('ABCD'):
        e=err[i]; o=obs[i]; post=e[:,SHIFT:]; first=post[:,:10].mean(axis=1)
        sustained=np.lib.stride_tricks.sliding_window_view(post,5,axis=1).max(axis=-1)<.2
        reached=sustained.any(axis=1); times=np.where(reached,sustained.argmax(axis=1),np.nan)
        print(name,'pre error',round(e[:,:SHIFT].mean(),4),'pre obs',round(o[:,:SHIFT].mean(),4),'10-step',round(first.mean(),4),'post MAE',round(post.mean(),4),'obs10',round(o[:,SHIFT:SHIFT+10].mean(),4),'end',round(e[:,-1].mean(),4),'reach',round(reached.mean(),4),'median time',np.nanmedian(times) if reached.any() else None)
    dif=(err[1,:,SHIFT:]-err[3,:,SHIFT:]).mean(axis=1)
    rng=np.random.default_rng(45)
    boot=dif[rng.integers(0,N,(3000,N))].mean(axis=1)
    print('B-D paired post MAE difference',dif.mean(), '95% bootstrap CI',np.quantile(boot,[.025,.975]))

if __name__=='__main__':
    e,o=run(); summary(e,o)
    print('checkpoints (post-shift steps):')
    for t in [0,1,5,10,20,30,40,50,59]:
        print(t, np.round(e[:,:,SHIFT+t].mean(axis=1),4),np.round(o[:,:,SHIFT+t].mean(axis=1),4))
    print('restore at t=70:')
    r,s=run(restore=True)
    print('before and last',r[:,:,70].mean(axis=1),r[:,:,-1].mean(axis=1))
    print('robustness grid: mean post-shift absolute errors')
    for delta in [.5,1.,2.,4.]:
        for f in [.125,.25,.5,.75]:
            e,o=run(delta=delta,fraction=f)
            print(delta,f,np.round(e[:,:,SHIFT:].mean(axis=(1,2)),4))
    print('no shift:')
    e,o=run(delta=0.);summary(e,o)
