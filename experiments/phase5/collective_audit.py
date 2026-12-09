"""Phase 5b: coordinated group optimization of peer versus independent audit."""
import numpy as np
import private_gates as p

def main():
    # Same environments, budget and group size as phase 5a. Compare coordinated
    # equal-direction updates, not individual credit assignment.
    regimes=['internal','private_all','peer_selected_all']
    indexes=[p.CONDS.index((r,m)) for r in regimes for m in [0.,.3]]
    gates=[]; scores=[]
    for seed in p.SEEDS:
        rng=np.random.default_rng(seed); g=np.zeros((p.C,p.R,p.A))
        for _ in range(p.STEPS):
            env=p.environment(rng,'train'); s=.25
            a=p.evaluate(g+s,env); b=p.evaluate(g-s,env)
            diff=np.take_along_axis(a-b,np.broadcast_to(p.ROLE,g.shape)[...,None],axis=-1)[...,0].mean(-1,keepdims=True)
            g=np.clip(g-.5*diff/(2*s),-5,5)
        gates.append(g[indexes]); scores.append(p.evaluate(g,p.environment(np.random.default_rng(seed+1001),'test'))[indexes])
    g=np.concatenate(gates,axis=1); v=np.concatenate(scores,axis=1)
    print('regime,mixing,gate_mean,negative_fraction,selected_loss,independent_loss,peer_loss,post_MAE,selection_gap')
    for j,i in enumerate(indexes):
        r,m=p.CONDS[i]
        print(f'{r},{m},'+','.join(f'{x:.6f}' for x in [g[j].mean(),(g[j]<0).mean(),*v[j].mean((0,1))]))

if __name__=='__main__': main()
