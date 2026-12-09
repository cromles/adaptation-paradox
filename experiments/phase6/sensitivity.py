"""Follow-up sensitivity after initial Phase 6 results; not preregistered."""
import itertools
import numpy as np
import adaptive_coordination as p


def main():
    print('Follow-up sensitivity: five shared seed blocks; no tuning on held-out test.')
    print('case,eta,decay,audit_updates,best_fixed,adaptive_audit,adaptive_train,adaptive_peer_audit')
    # Full declared grid; include all outcomes, not just the best configuration.
    for case in ['common','local','switching','biased_audit']:
        for eta,decay in itertools.product([.3,1.5,5.],[.5,.9,.98]):
            m=np.concatenate([p.run(s,case,eta,decay)[0] for s in p.SEEDS],axis=1).mean(1)
            print(f'{case},{eta},{decay},True,'+','.join(f'{v:.6f}' for v in [min(m[:3]),*m[3:6]]))
    # Isolate scoring-path bias from shared base-state contamination.
    for case in ['local','biased_audit']:
        m=np.concatenate([p.run(s,case,audit_updates=False)[0] for s in p.SEEDS],axis=1).mean(1)
        print(f'{case},{p.ETA},{p.DECAY},False,'+','.join(f'{v:.6f}' for v in [min(m[:3]),*m[3:6]]))

if __name__=='__main__': main()
