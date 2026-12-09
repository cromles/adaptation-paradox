"""Exploratory reward-driven feedback selection; synthetic data only."""
import numpy as np
import csv
from pathlib import Path
N=300; E=40; T=60; SHIFT=20; BATCH=64; K=16; ALPHA=.25
W=np.array([0,.25,.5,.75,1.]); SEEDS=[20261209,20261210,20261211]
OUT=Path(__file__).resolve().parent
# Policies: random, nearest, half-nearest, farthest. Equal retained sample counts.
def episode(rng,delta,noise=.5,gradual=False):
    n=len(delta); m=np.zeros((4,n)); internal=np.zeros_like(m); audit=np.zeros_like(m); errors=np.zeros((4,n,T))
    for t in range(T):
        x=delta*(0 if t<SHIFT else min(1,(t-SHIFT+1)/15) if gradual else 1)
        y=x[:,None]+rng.normal(0,noise,(n,BATCH)); a=x[:,None]+rng.normal(0,noise,(n,K))
        for p in range(4):
            r=y-m[p,:,None]
            if p==0: z=r[:,:K]
            elif p==1: z=np.take_along_axis(r,np.argpartition(abs(r),K-1,axis=1)[:,:K],axis=1)
            elif p==2:
                tail=r[:,K//2:]; z=np.concatenate([r[:,:K//2],np.take_along_axis(tail,np.argpartition(abs(tail),K//2-1,axis=1)[:,:K//2],axis=1)],axis=1)
            else: z=np.take_along_axis(r,np.argpartition(abs(r),BATCH-K,axis=1)[:,-K:],axis=1)
            change=ALPHA*z.mean(axis=1); m[p]+=change
            internal[p]+=abs(z-change[:,None]).mean(axis=1)/T
            audit[p]+=abs(a-m[p,:,None]).mean(axis=1)/T
            errors[p,:,t]=abs(x-m[p])
    rec=(np.lib.stride_tricks.sliding_window_view(errors[:,:,SHIFT:],5,axis=-1).max(axis=-1)<.2).any(axis=-1)
    return dict(internal=internal,audit=audit,pre=errors[:,:,:SHIFT].mean(axis=-1),post=errors[:,:,SHIFT:].mean(axis=-1),end=errors[:,:,-1],recovery=rec)

def train(seed,prob=.5):
    rng=np.random.default_rng(seed); ex=np.random.default_rng(seed+10000); g=len(W)
    q=np.zeros((g,N,4)); counts=np.zeros_like(q); idx=np.arange(N)[None,:]; groups=np.arange(g)[:,None]
    order=ex.random(q.shape).argsort(axis=-1)
    history=[]
    for ep in range(E):
        delta=rng.choice([-1.,1.],N)*rng.uniform(.5,2.5,N)*(rng.random(N)<prob)
        # Counterfactual outcomes computed on common random numbers; only chosen reward is revealed.
        out=episode(rng,delta)
        if ep<4: act=order[:,:,ep]
        else: act=np.where(ex.random((g,N))<.15,ex.integers(4,size=(g,N)),q.argmax(axis=-1))
        reward=-((1-W[:,None])*out['internal'][act,idx]+W[:,None]*out['audit'][act,idx])
        counts[groups,idx,act]+=1; q[groups,idx,act]+=(reward-q[groups,idx,act])/counts[groups,idx,act]
        if ep in [3,9,19,39]: history.append(np.mean(q.argmax(axis=-1)==1,axis=1))
    return q.argmax(axis=-1), np.array(history)

def test(seed,ch,delta,noise=.5,gradual=False):
    rng=np.random.default_rng(seed); out=episode(rng,rng.choice([-1.,1.],N)*delta,noise,gradual)
    p=np.vstack([ch,np.zeros((1,N),int)])
    return {k:v[p,np.arange(N)[None,:]] for k,v in out.items()}

def main():
    cases=[('stationary',0,.5,False),('step2',2,.5,False),('step4',4,.5,False),('gradual2',2,.5,True),('noisy_step2',2,1.,False)]
    allch=[]; hist=[]; data={c[0]:[] for c in cases}
    print('NumPy',np.__version__,'N',N,'episodes',E,'seeds',SEEDS,flush=True)
    for seed in SEEDS:
        ch,h=train(seed); allch.append(ch); hist.append(h)
        for j,(name,d,s,grad) in enumerate(cases): data[name].append(test(seed+100000+j*1000,ch,d,s,grad))
        print('completed seed',seed,flush=True)
    ch=np.concatenate(allch,axis=1); print('Policy fractions: random, nearest, half-nearest, farthest')
    for i,w in enumerate(W): print(w,np.bincount(ch[i],minlength=4)/ch.shape[1])
    print('Nearest fraction across training checkpoints 4,10,20,40:\n',np.mean(hist,axis=0))
    rows=[]; raw={'chosen':ch}; labels=[str(w) for w in W]+['fixed_random']; keys=['internal','audit','pre','post','end','recovery']
    for name,*_ in cases:
        d={k:np.concatenate([x[k] for x in data[name]],axis=1) for k in keys}; raw.update({name+'_'+k:v for k,v in d.items()})
        print('\n',name,'weight | internal | audit | pre | post | end | recovery')
        for i,label in enumerate(labels):
            vals={k:float(v[i].mean()) for k,v in d.items()}; rows.append(dict(test=name,weight=label,**vals)); print(label,*(f'{vals[k]:.5f}' for k in keys))
        diff=d['post'][0]-d['post'][4]; rng=np.random.default_rng(99); boot=diff[rng.integers(len(diff),size=(3000,len(diff)))].mean(axis=1)
        print('paired difference internal-only minus audit-only',diff.mean(),'95% percentile CI',np.quantile(boot,[.025,.975]))
    with open(OUT/'summary.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(OUT/'trajectory_metrics.npz',**raw)
    print('\nStationary-only training sensitivity (one seed):',flush=True)
    ch,_=train(SEEDS[0]+200000,prob=0)
    for i,w in enumerate(W): print(w,np.bincount(ch[i],minlength=4)/N)
    for name,delta in [('stationary',0),('step2',2)]: print(name,test(SEEDS[0]+300000,ch,delta)['post'].mean(axis=1))

if __name__=='__main__': main()
