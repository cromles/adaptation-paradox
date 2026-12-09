"""Phase 6: online coordination with local validation, exploratory synthetic test."""
import numpy as np
import csv
from pathlib import Path

SEEDS=[61001,61002,61003,61004,61005]
R,A,T,B,K=128,8,160,4,2
ETA=1.5
DECAY=.90
ALPHA=.25
CASES=['common','local','switching','noisy_local','biased_audit']
POLICIES=['local','ring_half','global','adaptive_audit','adaptive_train','adaptive_peer_audit','oracle_fixed']


def run(seed,case,eta=ETA,decay=DECAY,audit_updates=True):
    rng=np.random.default_rng(seed)
    # Balanced opposing local targets; shared state varies over time.
    signs=np.tile([1.,-1.],A//2)[None,:,None]
    shared=np.repeat(rng.normal(0,1.4,(R,1,T//20)),20,axis=2)
    offsets=np.zeros((1,1,T))
    if case in ('local','noisy_local','biased_audit'): offsets[:]=1.5
    if case=='switching':
        offsets[:,:,40:80]=1.5; offsets[:,:,120:]=1.5
    x=np.broadcast_to(shared+signs*offsets,(R,A,T)).copy()
    sd=np.ones((1,A,1,1))*.8
    if case=='noisy_local': sd[:,::2]=2.0
    train=x[...,None]+rng.normal(size=(R,A,T,B))*sd
    audit=x[...,None]+rng.normal(size=(R,A,T,K))*sd
    if case=='biased_audit': audit-=signs[...,None]*offsets[...,None]
    # All methods have identical local estimator states. The validation samples
    # also update those states AFTER scoring, giving every method the same budget.
    m=np.zeros((R,A)); logits=np.zeros((3,R,A,3)); errors=[]; weights=[]
    for t in range(T):
        y=train[:,:,t]; a=audit[:,:,t]
        m+=ALPHA*(y.mean(-1)-m)
        ring=(np.roll(m,1,axis=1)+np.roll(m,-1,axis=1))/2
        candidates=np.stack([m,.5*(m+ring),np.broadcast_to(m.mean(1,keepdims=True),m.shape)],axis=-1)
        w=np.exp(logits-logits.max(-1,keepdims=True)); w/=w.sum(-1,keepdims=True)
        pred=np.concatenate([candidates.transpose(2,0,1),(w*candidates).sum(-1)],axis=0)
        errors.append((pred-x[:,:,t])**2); weights.append(w)
        for j,validation in enumerate([a,y,np.roll(a,1,axis=1)]):
            loss=((candidates[...,None]-validation[:,:,None,:])**2).mean(-1)
            # Only past validation scores determine weights at each prediction.
            logits[j]=decay*logits[j]-eta*loss
        # Same audit observations enter every policy's local state at next step.
        # A biased audit contaminates every policy equally here.
        if audit_updates:
            m+=ALPHA*(K/(B+K))*(a.mean(-1)-m)
    e=np.stack(errors,axis=-1); w=np.stack(weights,axis=-2)
    # Hindsight best of three fixed policies per network, not a deployable baseline.
    avg=e[:3,:,:,20:].mean((2,3)); oracle=avg.min(0)
    mse=e[:,:,:,20:].mean((2,3)); mse=np.concatenate([mse,oracle[None]],axis=0)
    return mse,w[:,:,:,20:,:].mean((1,2,3)), e


def main():
    print('NumPy',np.__version__,'seeds',SEEDS,'networks per seed',R,'agents',A,'steps',T,'train/audit',B,K,'eta',ETA,'decay',DECAY)
    print('case,policy,mean_MSE,mean_network_RMSE')
    rows=[]
    for case in CASES:
        runs=[run(s,case) for s in SEEDS]
        mse=np.concatenate([r[0] for r in runs],axis=1)
        for j,p in enumerate(POLICIES):
            vals=(mse[j].mean(),np.sqrt(mse[j]).mean())
            print(f'{case},{p},{vals[0]:.6f},{vals[1]:.6f}')
            rows.append([case,p,*vals])
        # Primary comparison: paired adaptive minus best deployable fixed policy
        # in this scenario, with independent seed-block summaries also reported.
        best=int(mse[:3].mean(1).argmin()); diff=mse[3]-mse[best]
        rng=np.random.default_rng(61); boot=diff[rng.integers(len(diff),size=(4000,len(diff)))].mean(1)
        print('contrast',POLICIES[best],f'{diff.mean():.6f}',np.round(np.quantile(boot,[.025,.975]),6),'seed means',np.round(diff.reshape(len(SEEDS),R).mean(1),6))
        print('mean candidate weights (local, ring-half, global)',np.round(np.mean([r[1] for r in runs],axis=0),4))
        if case=='switching':
            e=np.concatenate([r[2] for r in runs],axis=1)
            for start,end in [(20,40),(40,80),(80,120),(120,160)]:
                print('switch segment',start,end,np.round(e[:,:,:,start:end].mean((1,2,3)),6))
    with open(Path(__file__).with_name('summary.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(['case','policy','mean_MSE','mean_network_RMSE']);w.writerows(rows)
if __name__=='__main__': main()
