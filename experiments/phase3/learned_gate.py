"""Exploratory continuous learned ranking, with a fixed observation budget."""
import numpy as np

N, T, SHIFT, B, K, ITERS = 48, 40, 15, 32, 8, 100
SEEDS = [32101, 32102, 32103]
WEIGHTS = np.array([0., .5, 1., 1.])

def environment(rng, n, prob, size=None, noise=.5, gradual=False):
    d = rng.choice([-1., 1.], n) * (rng.uniform(.5, 2.5, n) if size is None else size)
    d *= rng.random(n) < prob
    ramp = np.clip((np.arange(T)-SHIFT+1)/(12 if gradual else 1), 0, 1)
    x = d[:, None] * ramp
    y = x[:, :, None] + rng.normal(0, noise, (n, T, B))
    audit = x[:, :, None] + rng.normal(0, noise, (n, T, K))
    jitter = rng.gumbel(size=(n, T, B))
    return x, y, audit, jitter

def evaluate(theta, env):
    x, y, audit, jitter = env
    n = len(x); m = np.zeros(n); internal = np.zeros(n); external = np.zeros(n)
    err = np.empty((n, T)); gap = np.zeros(n)
    for t in range(T):
        r = y[:, t] - m[:, None]
        # Generic signed and magnitude features; coefficients learned from zero.
        z = np.clip(r/.5, -10, 10)
        score = theta[:, 0, None]*z + theta[:, 1, None]*abs(z) + jitter[:, t]
        idx = np.argpartition(score, B-K, axis=1)[:, -K:]
        chosen = np.take_along_axis(r, idx, axis=1)
        gap += (abs(chosen).mean(1)-abs(r).mean(1))/T
        update = .25*chosen.mean(1); m += update
        internal += abs(chosen-update[:, None]).mean(1)/T
        external += abs(audit[:, t]-m[:, None]).mean(1)/T
        err[:, t] = abs(x[:, t]-m)
    return np.column_stack([internal, external, err[:, SHIFT:].mean(1), gap])

def train(seed):
    rng = np.random.default_rng(seed)
    n = N*len(WEIGHTS); theta = np.zeros((n, 2)); w = np.repeat(WEIGHTS, N)
    prob = np.repeat([.5, .5, .5, 0.], N)
    for i in range(ITERS):
        env = environment(rng, n, prob)
        u = rng.choice([-1., 1.], (n, 2)); sigma = .2
        plus = evaluate(theta+sigma*u, env); minus = evaluate(theta-sigma*u, env)
        lossdiff = (1-w)*(plus[:, 0]-minus[:, 0]) + w*(plus[:, 1]-minus[:, 1])
        # Simultaneous perturbation stochastic approximation, projected SGD.
        theta = np.clip(theta-.35*lossdiff[:, None]*u/(2*sigma), -5, 5)
    return theta.reshape(len(WEIGHTS), N, 2)

def main():
    cases = [('stationary',0.,.5,False),('step2',2.,.5,False),('step4',4.,.5,False),('gradual2',2.,.5,True),('noisy2',2.,1.,False)]
    labels = ['internal','mixed','audit','audit_stationary_train','random']
    th = []; records = {c[0]:[] for c in cases}
    for seed in SEEDS:
        theta = train(seed); th.append(theta)
        for j,(name,size,noise,gradual) in enumerate(cases):
            env = environment(np.random.default_rng(seed+100000+j*100), N, 1., size, noise, gradual)
            records[name].append(np.stack([evaluate(t,env) for t in list(theta)+[np.zeros((N,2))]]))
    theta = np.concatenate(th,axis=1)
    print('numpy',np.__version__,'seeds',SEEDS,'learners per condition',theta.shape[1],'iterations',ITERS)
    for i,label in enumerate(labels[:-1]):
        print(label,'mean coefficients',np.round(theta[i].mean(0),4),'negative magnitude coefficient',round((theta[i,:,1]<0).mean(),4))
    print('case,policy,selected_loss,audit_loss,post_MAE,selection_gap')
    for name,*_ in cases:
        data=np.concatenate(records[name],axis=1)
        for label,row in zip(labels,data.mean(1)):
            print(name+','+label+','+','.join(f'{v:.6f}' for v in row))
        if name=='step2':
            diff=data[0,:,2]-data[2,:,2]; rng=np.random.default_rng(42)
            boot=diff[rng.integers(len(diff),size=(3000,len(diff)))].mean(1)
            print('paired internal-audit difference',round(diff.mean(),6),'conditional 95% CI',np.round(np.quantile(boot,[.025,.975]),6))

if __name__ == '__main__': main()
