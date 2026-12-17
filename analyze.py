from experiment import K
import numpy as np
import csv
with open('results.csv') as f: rows=list(csv.DictReader(f))
assert len(rows)==2000 and len({r['hash'] for r in rows})==2000
def col(key): return np.array([float(r[key]) for r in rows])
reads=np.column_stack([col('read'+str(k)) for k in K])
mse=np.column_stack([col('mse'+str(k)) for k in K])
stop=col('stop')
first=np.array([K.index(k) for k in stop])
early=reads[np.arange(len(rows)),first]
assert np.all(first==np.where((reads!=-1).any(1),(reads!=-1).argmax(1),7))
recovered=(reads[:,0]!=1)&(early==1)
gap=(np.array(K)[mse.argmin(1)]-stop)[recovered]
print('Recovered, earlier, tied, later, median gap:',len(gap),sum(gap>0),sum(gap==0),sum(gap<0),np.median(gap))
print('Mean iterations',stop.mean(),'mean ms early, fixed',col('early_s').mean()*1000,col('fixed_s').mean()*1000)
with open('summary.csv','w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['method','correct','wrong_payload','unreadable','mean_MSE'])
 for name,r,m in [('sharpen',col('sharp'),col('sharp_mse'))]+[(str(k),reads[:,j],mse[:,j]) for j,k in enumerate(K)]+[('early',early,mse[np.arange(len(rows)),first])]:
    line=[name,int(sum(r==1)),int(sum(r==0)),int(sum(r==-1)),float(m.mean())]
    w.writerow(line); print(*line)
for v in [reads[:,0],early,reads[:,-1]]:
 print((v==1).reshape(100,5,4).sum(0))

from report_checks import report
report()
