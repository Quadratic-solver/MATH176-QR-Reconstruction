"""Rebuild the figure from the full results."""
from analyze import *
from experiment import cases, clean, messages, kernel, path, decode
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.size':11,'text.color':'#16344a','axes.labelcolor':'#16344a','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#345064','ytick.color':'#345064'})
fig=plt.figure(figsize=(12,7.6))
fig.subplots_adjust(left=.065,right=.965,bottom=.105,top=.83)
grid=fig.add_gridspec(2,1,height_ratios=[1,1.6],hspace=.59)
fig.text(.055,.938,'When does the QR code become readable?',size=22,weight='bold')
fig.text(.055,.886,'First test message   /   Gaussian blur of 4 pixels   /   Noise standard deviation of 0.04',size=12)
top=grid[0].subgridspec(1,6,wspace=.18)
msg=messages()[0]
x=clean(msg)
b=next(b for j,l,b in cases(0,x) if j==4 and l==2)
for n,(k,y) in enumerate(path(b,kernel(4),[0,10,20,50,100,200])):
 ax=fig.add_subplot(top[n])
 ax.imshow(y,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
 ax.set_title('Raw input' if not k else f'{k} iterations',size=11)
 ax.axis('off')
 ok=decode(y)==msg
 ax.text(.5,-.09,'Correct' if ok else 'No match',ha='center',transform=ax.transAxes,color='#007962' if ok else '#a23f1f',weight='bold')
lower=grid[1].subgridspec(1,3,wspace=.38)
cmap=LinearSegmentedColormap.from_list('rate',['#eff4f7','#67c0ba','#005652'])
for n,(v,title) in enumerate(zip([reads[:,0],early,reads[:,-1]],['Raw input','Stop at first read','Fixed 200 iterations'])):
 ax=fig.add_subplot(lower[n])
 a=(v==1).reshape(100,5,4).sum(0)
 ax.imshow(a,vmin=0,vmax=100,cmap=cmap,aspect='auto')
 ax.set_title(title,weight='bold',pad=10)
 for j,l in np.ndindex(a.shape):
    ax.text(l,j,f'{a[j,l]}%',ha='center',va='center',color='white' if a[j,l]>68 else '#16344a',weight='bold')
 ax.set_xticks(range(4),['0','0.02','0.04','0.06'])
 ax.set_yticks(range(5),['2','2.5','3','3.5','4'])
 ax.set_xlabel('Noise standard deviation')
 if not n: ax.set_ylabel('Blur width (pixels)')
 ax.tick_params(length=0)
fig.text(.055,.015,'Each cell shows the percentage of 100 messages decoded correctly by ZXing-C++. The same messages were used in every condition.',size=10)
fig.savefig('comparison.png',dpi=180)
