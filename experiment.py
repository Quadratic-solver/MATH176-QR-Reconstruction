"""Run from the project directory with python experiment.py."""
from generate import *
from scipy.fft import rfft2,irfft2
from time import perf_counter
from multiprocessing import Pool
from functools import lru_cache
K=[0,1,5,10,20,50,100,200]

@lru_cache(None)
def kernel(j):
    d=np.zeros((174,174)); d[0,0]=1
    return rfft2(gaussian_filter(d,SIGMA[j],mode='wrap')).real

def path(b,h,checks):
    # Exact Landweber recurrence in Fourier coordinates, inverse only when needed.
    if 0 in checks:
        yield 0,b
    B=rfft2(b)
    u=B.copy()
    for k in range(1,201):
        u+=h*(B-h*u)
        if k in checks:
            yield k,irfft2(u)

def timed(b,h,checks):
    start=perf_counter()
    for k,y in path(b,h,checks):
        msg=decode(y)
        if msg: break
    return k,msg,perf_counter()-start

def worker(i):
    x=clean(messages()[i])
    ref=messages()[i]
    rows=[]
    for j,l,b in cases(i,x):
        h=kernel(j)
        # Alternate order to balance warm-cache effects.
        if (i+j+l)%2:
            early=timed(b,h,K); fixed=timed(b,h,[200])
        else:
            fixed=timed(b,h,[200]); early=timed(b,h,K)
        row=[i,SIGMA[j],ETA[l],hashlib.sha256(b.astype('<f8').tobytes()).hexdigest()]
        sharp=b+(b-gaussian_filter(b,SIGMA[j],mode='wrap'))
        def score(y):
            msg=decode(y)
            return (int(msg==ref) if msg else -1,float(np.mean((np.clip(y,0,1)-x)**2)))
        row.extend(score(sharp))
        for k,y in path(b,h,K):
            result=score(y)
            row.extend(result)
            if k==early[0]: assert result[0]==(int(early[1]==ref) if early[1] else -1)
        assert row[-2]==(int(fixed[1]==ref) if fixed[1] else -1)
        rows.append(row+[early[0],early[2],fixed[2]])
    return rows

def verify():
    x=clean(messages()[0])
    for j,l,b in cases(0,x):
        if l!=2: continue
        def A(y):return gaussian_filter(y,SIGMA[j],mode='wrap')
        u=b.copy()
        k0=0
        for k,y in path(b,kernel(j),K):
            for _ in range(k-k0): u+=A(b-A(u))
            np.testing.assert_allclose(y,u,rtol=0,atol=1e-10)
            k0=k

if __name__=='__main__':
    verify()
    with open('cases.csv') as f: base=list(csv.DictReader(f))
    with open('results.csv','w',newline='') as f,Pool(4) as pool:
        w=csv.writer(f)
        w.writerow(['i','sigma','eta','hash','sharp','sharp_mse']+[p+str(k) for k in K for p in ('read','mse')]+['stop','early_s','fixed_s'])
        for i,batch in enumerate(pool.imap(worker,range(100))):
            for n,row in enumerate(batch):
                old=base[20*i+n]
                assert old['sha256_float64_le']==row[3] and int(old['correct'])==(row[6]==1)
                w.writerow(row)
            f.flush()
