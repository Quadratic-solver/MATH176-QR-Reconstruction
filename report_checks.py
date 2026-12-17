"""Generate Table II and paired comparisons directly from results.csv."""
import csv
from collections import Counter

def report():
    with open('results.csv',newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==2000
    times=(0,1,5,10,20,50,100,200)
    counts=Counter()
    for r in rows:
        k=int(r['stop'])
        if r['read'+str(k)]=='1':
            counts[k]+=1
    total=0
    with open('table_II.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['updates','new_correct','cumulative_percent'])
        for k in times:
            total+=counts[k]
            w.writerow([k,counts[k],f'{100*total/len(rows):.2f}'])
    loss=[r for r in rows if r['read100']=='1' and r['read200']!='1']
    gain=sum(r['read100']!='1' and r['read200']=='1' for r in rows)
    early=sum(float(r['early_s']) for r in rows)
    fixed=sum(float(r['fixed_s']) for r in rows)
    with open('paired_checks.txt','w') as f:
        print('100 to 200: losses, gains, losses with lower MSE:',len(loss),gain,
              sum(float(r['mse200'])<float(r['mse100']) for r in loss),file=f)
        print('First-read successes through 100:', total-counts[200],file=f)
        print('First-read successes missed at 200:',sum(r['read'+r['stop']]=='1' and r['read200']!='1' for r in rows),file=f)
        print('Timing reduction (%):',round(100*(1-early/fixed),1),file=f)

if __name__=='__main__':
    report()
