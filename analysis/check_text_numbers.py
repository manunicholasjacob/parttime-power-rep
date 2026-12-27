"""Third route to the numbers quoted in the abstract, discussion and conclusion: cumulative-sum step-hold integration of the raw traces.

python check_text_numbers.py sq | dec L|T q15|q3 | G L|T
"""
import numpy as np, json, sys
R=__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','')
L=R+'laptop'; T=R+'kaggle_parttime-power-t4-s2/out'; A=R+'laptop_a4'
class Tr:
    def __init__(s,p,c='in_mw'):
        z=np.load(p); t=z['t_ns']; v=z[c]; ok=v>=0; t=t[ok].astype(float); v=v[ok]
        i=np.flatnonzero(v[1:]!=v[:-1])+1
        s.u=np.r_[t[0],(t[i-1]+t[i])/2]; s.v=np.r_[v[0],v[i]].astype(float)
        s.cum=np.r_[0,np.cumsum(np.diff(s.u)*s.v[:-1])]
    def F(s,x):
        j=np.clip(np.searchsorted(s.u,x,side='right')-1,0,None); return s.cum[j]+(x-s.u[j])*s.v[j]
    def E(s,a,b,sh=0): return (s.F(np.asarray(b)+sh)-s.F(np.asarray(a)+sh))*1e-9
m=sys.argv[1]
if m=='sq':
    for n,d in (('laptop',L),('T4',T)):
        for c in ('in_mw','pd_mw'):
            for f in ('A1',):
                x=Tr(f'{d}/square/{f}.npz',c); dd=np.diff(x.u[1:])/1e6; print(n,c,'Tu median',np.median(dd))
        c=np.load(d+'/square/C_iv.npz')['steps']
        for col in ('in_mw','pd_mw'):
            x=Tr(d+'/square/C.npz',col); rows=[]
            for a,b in c:
                k=(x.u>a)&(x.u<b); rows.append([(round((u-a)/1e6),round(v/1e3,1)) for u,v in zip(x.u[k],x.v[k])][:4])
            print(n,col,'step readings (ms after start, W)'); [print('   ',r) for r in rows]
        sh=json.load(open(d+'/results.json'))
        for D in ('25','100'):
            x=Tr(f'{d}/square/D{D}.npz'); iv=np.load(f'{d}/square/D{D}_iv.npz'); r=iv['ref']; (t1,e1),(t2,e2)=iv['ctr']
            ref=(e2-e1)/len(r); skip=sh['skip_ms']*1e6; S=sh['shift_ms']*1e6
            tr=[]
            for k in range(4):
                q=iv[f'trial{k}']; q=q[q[:,0]>=q[0,0]+skip]; tr.append(x.E(q[:,0],q[:,1],S).mean())
            tr=np.array(tr); print(n,D,'ctrW %.2f instW %.2f ratio %.3f'%((e2-e1)/((t2-t1)/1e9)/1e3,x.E(r[0,0],r[-1,1])/((r[-1,1]-r[0,0])/1e9)/1e3,((e2-e1)/(t2-t1))/(x.E(r[0,0],r[-1,1])/(r[-1,1]-r[0,0]))),'trials %',np.round(100*(tr/ref-1),2),'mean %.2f cv %.2f'%(100*(tr.mean()/ref-1),100*tr.std(ddof=1)/tr.mean()))
if m=='dec':
    d=L if sys.argv[2]=='L' else T; lab=sys.argv[3]
    J=json.load(open(d+'/decode/decode.json'))['models'][lab]; x=Tr(f'{d}/decode/E_{lab}.npz')
    by={}
    for r in J['reqs']:
        tt=r['tok_t']; n=r['n_req']; a,b=tt[0],tt[-1]; (ta,ea),(tb,eb)=r['ctr_first'],r['ctr_last']
        by.setdefault((n,r.get('kind','')),[]).append(((b-a)/1e9,x.E(a,b)/(eb-ea)-1,(eb-ea)/(len(tt)-1)))
    long=[]
    for k,v in sorted(by.items()):
        v=np.array(v); print(sys.argv[2],lab,k,'n',len(v),'dur %.2f'%np.median(v[:,0]),'med|err| %.2f'%(100*np.median(abs(v[:,1]))),'range %.1f %.1f'%(100*v[:,1].min(),100*v[:,1].max()),'neg',int((v[:,1]<0).sum()),'ctr mJ/tok %.1f'%np.median(v[:,2])); long+=[abs(q[1]) for q in v if q[0]>=5]
    print('   >=5 s: n',len(long),'median %.2f max %.2f'%(100*np.median(long),100*max(long)))
if m=='G':
    d=A if sys.argv[2]=='L' else T; sh=(json.load(open(A+'/rerun_results.json')) if sys.argv[2]=='L' else json.load(open(T+'/results.json')))['shift_ms']*1e6
    S=json.load(open(d+'/short/short.json'))['models']
    for lab in S:
        x=Tr(f'{d}/short/G_{lab}.npz')
        for n in S[lab]:
            print(sys.argv[2],lab,n,[round(100*(x.E(t['ctr_start'][0],t['ctr_end'][0],sh)/(t['ctr_end'][1]-t['ctr_start'][1])-1),2) for t in S[lab][n]])
