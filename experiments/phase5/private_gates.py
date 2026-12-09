"""Phase 5: private feedback gates, heterogeneous audits and parameter sharing."""
import itertools
import numpy as np

R,A,T,B,K,STEPS=16,6,30,16,4,60
SHIFT=10
SEEDS=[51001,51002,51003]
REGIMES=['internal','private_half','private_all','peer_selected_all','private_peer_half']
CONDS=list(itertools.product(REGIMES,[0.,.3]))
C=len(CONDS)
PEER=np.array([p for _,p in CONDS])[:,None,None]
# Each network has private gates. Half regimes assign alternating roles.
role=np.zeros((C,A),int)  # 0 internal, 1 independent, 2 peer-selected
for i,(r,p) in enumerate(CONDS):
    if r=='private_half': role[i,::2]=1
    if r=='private_all': role[i,:]=1
    if r=='peer_selected_all': role[i,:]=2
    if r=='private_peer_half': role[i,::2]=1; role[i,1::2]=2
ROLE=role[:,None,:]

def environment(rng,kind):
    sign=rng.choice([-1.,1.],(R,1)); size=rng.uniform(.6,2.4,(R,1))
    if kind=='train': d=sign*size*(rng.random((R,1))<.7)
    elif kind=='stationary': d=sign*0.
    else: d=sign*2.
    d=np.broadcast_to(d,(R,A)).copy()
    if kind=='local': d[:,1::2]*=-1
    ramp=(np.arange(T)>=SHIFT).astype(float)
    if kind=='reverse': ramp[np.arange(T)>=22]=-1
    x=d[...,None]*ramp
    noise=1. if kind=='noisy' else .5
    y=x[...,None]+rng.normal(0,noise,(R,A,T,B))
    audit=x[...,None]+rng.normal(0,noise,(R,A,T,K))
    jitter=rng.gumbel(size=y.shape)
    return x,y,audit,jitter

def evaluate(g,env):
    x,y,audit,jitter=env
    m=np.zeros((C,R,A)); selected=np.zeros_like(m); external=np.zeros_like(m); cross=np.zeros_like(m); post=np.zeros_like(m); gap=np.zeros_like(m)
    for t in range(T):
        r=y[None,:,:,t,:]-m[...,None]
        score=g[...,None]*np.minimum(abs(r)/.5,10)+jitter[None,:,:,t,:]
        idx=np.argpartition(score,B-K,axis=-1)[...,-K:]
        obs=np.take_along_axis(np.broadcast_to(y[None,:,:,t,:],r.shape),idx,axis=-1)
        gap+=(abs(obs-m[...,None]).mean(-1)-abs(r).mean(-1))/T
        m+=.25*(obs.mean(-1)-m)
        m=(1-PEER)*m+PEER*(np.roll(m,1,axis=2)+np.roll(m,-1,axis=2))/2
        selected+=abs(obs-m[...,None]).mean(-1)/T
        external+=abs(audit[None,:,:,t,:]-m[...,None]).mean(-1)/T
        cross+=abs(np.roll(obs,1,axis=2)-m[...,None]).mean(-1)/T
        if t>=SHIFT: post+=abs(x[None,:,:,t]-m)/(T-SHIFT)
    return np.stack([selected,external,cross,post,gap],axis=-1)

def train(seed):
    rng=np.random.default_rng(seed); g=np.zeros((C,R,A))
    for _ in range(STEPS):
        env=environment(rng,'train'); u=rng.choice([-1.,1.],g.shape); s=.25
        a=evaluate(g+s*u,env); b=evaluate(g-s*u,env)
        diff=np.take_along_axis(a-b,np.broadcast_to(ROLE,g.shape)[...,None],axis=-1)[...,0]
        # Private simultaneous perturbation: each agent updates from its own loss.
        g=np.clip(g-.5*diff*u/(2*s),-5,5)
    return g

def main():
    cases=['stationary','step','reverse','noisy','local']; allg=[]; results={k:[] for k in cases}; bases={k:[] for k in cases}
    for seed in SEEDS:
        g=train(seed); allg.append(g)
        for j,k in enumerate(cases):
            env=environment(np.random.default_rng(seed+1000+j),'test' if k=='step' else k)
            results[k].append(evaluate(g,env)); bases[k].append(evaluate(np.zeros_like(g),env))
    g=np.concatenate(allg,axis=1)
    print('numpy',np.__version__,'seeds',SEEDS,'groups per condition',g.shape[1],'agents per group',A,'iterations',STEPS)
    print('regime,mixing,gate_mean,negative_fraction,internal_role_gate,independent_role_gate,peer_role_gate')
    for i,(r,p) in enumerate(CONDS):
        means=[g[i,:,role[i]==j].mean() if (role[i]==j).any() else float('nan') for j in range(3)]
        print(f'{r},{p},{g[i].mean():.6f},{(g[i]<0).mean():.6f},'+','.join(f'{v:.6f}' for v in means))
    print('test,regime,mixing,selected_loss,independent_loss,peer_loss,post_MAE,selection_gap,random_MAE')
    for k in cases:
        data=np.concatenate(results[k],axis=1); base=np.concatenate(bases[k],axis=1)
        for i,(r,p) in enumerate(CONDS):
            v=data[i].mean((0,1)); print(f'{k},{r},{p},'+','.join(f'{x:.6f}' for x in [*v,base[i,:,:,3].mean()]))
        if k=='step':
            print('paired network-level contrasts (internal minus comparator):')
            rng=np.random.default_rng(52)
            for p in [0.,.3]:
                i=CONDS.index(('internal',p))
                for r in REGIMES[1:]:
                    j=CONDS.index((r,p)); diff=(data[i,:,:,3]-data[j,:,:,3]).mean(1)
                    boot=diff[rng.integers(len(diff),size=(4000,len(diff)))].mean(1)
                    print(f'{p},{r},{diff.mean():.6f},'+','.join(f'{v:.6f}' for v in np.quantile(boot,[.025,.975])))

if __name__=='__main__': main()
