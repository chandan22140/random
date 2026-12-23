"""Clock-based, long-only portfolio fills. Flat bars can mark but cannot fill."""
import numpy as np
from numba import njit
from indian_joint_engine import calc_exec_fee

@njit(cache=True,nogil=True)
def replay(o,h,l,c,v,va,atr,ratio,dates,minutes,sectors,ptr,info,
           slots,max_new,weight,risk,capacity,expiry,timeout,bps,policy,fill,sector_limit,
           partial,trail,be,bevol,room,ratio_exit):
    T,M=c.shape
    slip=bps/10000.
    pos=np.zeros((slots,12))
    pending=np.zeros((M,8))
    owned=np.zeros(M,np.bool_)
    counts=np.zeros(M+1,np.int64)
    pnl=np.zeros(M)
    cash=1e6
    equity=cash
    curve=np.empty(T)
    active=np.empty(M,np.int64)
    size=0
    trades=blocked=flat=0
    gap_pnl=0.
    for t in range(T):
        date=dates[t]
        if t==0 or dates[t-1]!=date: today=0
        free=cash
        budget=equity
        remaining=0
        for k in range(size):
            j=active[k]
            a=pending[j]
            limit,stop,target,scale,edge,expiry_bar,ready,ref=a
            if t>expiry_bar: continue
            valid=v[t,j]>0 and np.isfinite(c[t,j])
            tradable=valid and h[t,j]>l[t,j]
            price=0.
            if valid and policy==2 and ready==0:
                if l[t,j]<=stop: continue
                if l[t,j]<=limit and c[t,j]>=limit and tradable:
                    a[6]=1
            elif tradable:
                if policy!=0:
                    price=o[t,j]
                else:
                    test=limit-(.10*(limit-stop) if fill==2 else 0.)
                    if l[t,j]<test or (fill==1 and l[t,j]==test): price=min(limit,o[t,j])
            elif valid: flat+=1
            if price==0:
                if t>=expiry_bar: continue
                if valid and edge>0 and c[t,j]<edge: continue
                if policy==1 or (policy==2 and ready>0): continue
                active[remaining]=j
                remaining+=1
                continue
            if today>=max_new or (sector_limit and counts[sectors[j]]>=sector_limit): continue
            if policy!=0 and (price>=target or price<=stop or target-price-slip*(target+price)<room*(price-stop)): continue
            slot=-1
            for s in range(slots):
                if pos[s,1]==0:
                    slot=s
                    break
            if slot<0 or not np.isfinite(va[t,j]): continue
            unit=max(limit-stop,price-stop)
            # Use planned notional for a resting limit. Gap improvement cannot increase quantity.
            refprice=max(price,limit)
            q=int(min(budget*risk*scale/unit,weight*budget/refprice,capacity*min(v[t,j],va[t,j]),
                      (free-30)/(refprice*(1.003+slip))))
            if q<=0: continue
            value=q*price
            cost=value*(1+slip)+calc_exec_fee(value,True,False,date,False)
            free-=cost
            cash-=cost
            pos[slot]=(float(j),float(q),price,stop,target,unit,float(t),price,0.,0.,0.,0.)
            pnl[j]-=cost
            owned[j]=True
            counts[sectors[j]]+=1
            trades+=1
            today+=1
        size=remaining
        mark=0.
        for s in range(slots):
            if pos[s,1]<=0: continue
            stock,q,entry,stop,target,unit,opened,last,locked,taken,exitnext,armed=pos[s]
            j=int(stock)
            valid=v[t,j]>0 and np.isfinite(c[t,j])
            if valid and t>opened and dates[t-1]!=date and np.isfinite(o[t,j]):
                gap_pnl+=q*(o[t,j]-last)
            if valid:
                last=c[t,j]
                pos[s,7]=last
            stopped=valid and l[t,j]<=stop
            timed=t-opened>=timeout
            if not valid or h[t,j]<=l[t,j]:
                if stopped: pos[s,8]=1.
                if stopped or timed or locked or exitnext or (valid and h[t,j]>=target): blocked+=1
                mark+=q*last
                continue
            sale=0.
            qty=q
            if locked or exitnext or timed: sale=o[t,j]
            elif stopped: sale=min(stop,o[t,j])
            elif t>opened and h[t,j]>target: sale=target
            elif partial>0 and not taken and t>opened and h[t,j]>entry+unit and entry+unit<target and q*partial>=1:
                qty=float(int(q*partial))
                sale=entry+unit
                pos[s,9]=1.
            if sale>0:
                gross=sale*qty
                proceeds=gross*(1-slip)-calc_exec_fee(gross,False,False,date,True)
                cash+=proceeds
                pnl[j]+=proceeds
                q-=qty
                pos[s,1]=q
                if q==0:
                    counts[sectors[j]]-=1
                    owned[j]=False
                    continue
            if be and last>=entry+be*unit and (bevol==0 or v[t,j]>=bevol*va[t,j]):
                pos[s,3]=max(pos[s,3],entry)
            if trail>0 and atr[t,j]>0: pos[s,3]=max(pos[s,3],last-trail*atr[t,j])
            if ratio_exit and ratio[t,j]<0: pos[s,10]=1.
            mark+=q*last
        equity=cash+mark
        curve[t]=equity
        if t==T-1: break
        for k in range(ptr[t],ptr[t+1]):
            col,limit,stop,target,scale,edge=info[k]
            j=int(col)
            if owned[j] or pending[j,5]>t or scale<=0: continue
            until=t+(1 if policy==1 else expiry)
            pending[j]=(limit,stop,target,scale,edge,float(until),0.,0.)
            active[size]=j
            size+=1
    held=0
    for s in range(slots):
        j=int(pos[s,0])
        if pos[s,1]>0:
            pnl[j]+=pos[s,1]*pos[s,7]
            held+=1
    return curve,pnl,trades,held,blocked,flat,gap_pnl


def evaluate(m,p,prepared):
    ptr,info,policy,atr=prepared
    start=m.start
    dates=m.d[start:]
    oscillator=m.ratio-m.calc('ratio',p['ratio_exit']) if p.get('ratio_exit') else m.c
    period=35 if m.slug=='nwog_continue' and m.tf=='1h' else 1
    eq,pnl,n,held,blocked,flat,gap_pnl=replay(*(a[start:] for a in (m.o,m.h,m.l,m.c,m.v,m.vavg,atr,oscillator)),
        dates,m.m[start:],m.sectors,ptr,info,p['slots'],p['new_day'],p['weight'],p['risk'],p['participation'],
        p['expiry'],p['timeout']*period,p['cost'],['limit','open','reclaim'].index(policy),
        ['through','touch','depth10'].index(p['fill']),p['sector_slots'],p['partial'],p['trail'],
        p['breakeven'],p['be_volume'],p['min_room'],bool(p.get('ratio_exit')))
    if not np.isfinite(eq).all() or abs(pnl.sum()+1e6-eq[-1])>.01: raise ArithmeticError('Portfolio reconciliation failed')
    end=np.r_[dates[:-1]!=dates[1:],True]
    curve=np.r_[1e6,eq[end]]
    r=np.diff(curve)/curve[:-1]
    ann=52 if m.tf=='1w' else 252
    bench=m.b[start:,0][end].astype(float)
    prior=m.b[start-1,0]
    br=bench/np.r_[prior,bench[:-1]]-1
    return dict(net=(eq[-1]/1e6-1)*100,dd=100*(1-(curve/np.maximum.accumulate(curve)).min()),
        sharpe=float(r.mean()/r.std(ddof=1)*np.sqrt(ann)) if len(r)>1 and r.std()>0 else None,
        trades=n,open_positions=held,blocked_bars=blocked,flat_pending=flat,signals=len(info),
        opening_gap_pct=gap_pnl/10000,residual_pct=(pnl.sum()-gap_pnl)/10000,
        ex3=(pnl.sum()-np.sort(pnl)[-3:].sum())/10000,tail=float(np.sort(r)[:max(1,int(np.ceil(.05*len(r))))].mean()*100),
        bench=float((bench[-1]/prior-1)*100) if prior>0 else None),dates[end],r,br
