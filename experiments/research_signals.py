"""Long cash research variants. A signal uses a completed bar, fills start at t+1."""
from functools import lru_cache
import numpy as np
import pandas as pd
from numba import njit
from indian_ict_wide_signals import _compute_atr14_2d
from experiments.nse_paper_checks import ROOT,STUDY,data,w,signals
from experiments.vacuum_partial import restore


def lag(x,n=1):
    if not n: return x
    y=np.empty_like(x)
    y[:n]=False if x.dtype==bool else np.nan
    y[n:]=x[:-n]
    return y


def roll(x,n,op='mean',minp=None):
    return getattr(pd.DataFrame(x).rolling(n,min_periods=minp or n),op)().to_numpy(dtype=np.float32)


@njit(cache=True,nogil=True)
def pivots(h,l,k):
    out=np.full((4,*h.shape),np.nan,np.float32)
    for j in range(h.shape[1]):
        a=b=d=stamp=np.nan
        for t in range(2*k,len(h)):
            x=t-k
            if h[x,j]==np.max(h[t-2*k:t+1,j]) and h[x,j]>np.max(h[x+1:t+1,j]):
                b,a,stamp=a,h[x,j],x
            if l[x,j]==np.min(l[t-2*k:t+1,j]) and l[x,j]<np.min(l[x+1:t+1,j]):
                d=l[x,j]
            out[0,t,j]=a
            out[1,t,j]=b
            out[2,t,j]=d
            out[3,t,j]=t-stamp
    return out


@njit(cache=True,nogil=True)
def mmxm(h,l,c,o,atr,ph,n,width,expansion,reversal,body,expiry,gate):
    # Track each latched box independently. The newest complete setup wins a collision.
    out=np.full((4,*c.shape),np.nan,np.float32)
    for j in range(c.shape[1]):
        for start in range(n,len(c)-1):
            top=np.max(h[start-n:start,j])
            base=np.min(l[start-n:start,j])
            unit=atr[start-1,j]
            if not np.isfinite(top+base+unit) or (gate!=1 and top-base>width*unit): continue
            if not (l[start,j]<base and c[start,j]<base): continue
            floor=l[start,j]
            for t in range(start+1,min(len(c),start+1+reversal)):
                if not np.isfinite(c[t,j]) or h[t,j]>=top: break
                floor=min(floor,l[t,j])
                if gate!=2 and base-floor<expansion*unit: continue
                if c[t,j]-o[t,j]<body*atr[t,j]: continue
                if gate!=3 and not (c[t-1,j]<=ph[t,j]<c[t,j]): continue
                for u in range(t,min(len(c),t+expiry+1)):
                    if not np.isfinite(c[u,j]) or h[u,j]>=top or l[u,j]<floor: break
                    if gate==4 or l[u,j]>h[u-2,j]:
                        out[0,u,j]=top
                        out[1,u,j]=base
                        out[2,u,j]=floor
                        out[3,u,j]=1
                        break
                break
    return out


def load(row,year,clock='week'):
    tf=row.tf if clock=='week' else '1h'
    p=data.load_panel(ROOT/'indian_data',STUDY/'cache',year,tf,cohort='all',min_etf_sessions=0)
    if tf=='1h': restore(p)
    caps,available,_=w._load_cap_csv(STUDY/'metadata/cap.csv')
    from experiments.vacuum_hourly import GapFeatures
    class Features:
        @staticmethod
        def build_features(panel,tf):
            return GapFeatures.build_features(panel,'1h')
    ctx=w.PanelContext(year,tf,p,signals if tf=='1w' else Features,caps,available,{},False,max_cache_bytes=0)
    ix=ctx.cohorts[row.category].indices
    m=Market(p,ix,tf,row.strategy)
    if clock=='week':
        sig=ctx.build_signal(signals,row.strategy,0)
        i,j=np.nonzero(sig.ob[:,ix]==1)
        k=ix[j]
        e,sl=sig.ob_high[i,k],sig.ob_low[i,k]
        target=sig.target[i,k] if sig.target is not None else e+2*(e-sl)
        m.anchor=(i,j,e,sl,target,sig.entry_policy)
    return m


class Market:
    def __init__(self,p,ix,tf,slug):
        self.slug=slug
        self.tf=tf
        self.start=int(p['trade_start'])
        self.o,self.h,self.l,self.c,self.v,self.age=[np.ascontiguousarray(p[k][:,ix],dtype=np.float32) for k in ('o','h','l','c','v','age')]
        self.good=(self.v>0)&(self.l>0)&(self.h>=self.l)&np.isfinite(self.c)
        self.b=p['bench_c'].astype(np.float32)[:,None]
        self.d=p['dates'].astype(np.int64)
        self.m=p['minutes']
        self.tv=p['prior_turnover'][ix]/1e7
        self.symbols=np.asarray(p['symbols'])[ix]
        ind=pd.read_csv(STUDY/'metadata/industry.csv').drop_duplicates('isin').set_index('isin').industry
        self.sectors=pd.factorize(ind.reindex(np.asarray(p['isin'])[ix]).fillna('unknown'))[0]
        self.calc=lru_cache(maxsize=16)(self._calc)
        self.ends=np.r_[np.flatnonzero(np.diff(self.d)),len(self.d)-1]
        self.session=np.searchsorted(self.ends,np.arange(len(self.d)))
        dates=pd.to_datetime(self.d.astype(str))
        self.week=(dates-pd.to_timedelta(dates.weekday,unit='D')).values
        self.factor={'1w':1,'1h':7,'2h':4}[tf]
        self.vavg=lag(roll(self.v,20,minp=10))
        self.ratio=self.c/self.b
        self.ratio_ma={}

    def _calc(self,name,n):
        if name=='atr': return _compute_atr14_2d(self.h,self.l,self.c,self.good,period=n)
        if name=='pivot': return pivots(self.h,self.l,n)
        if name=='vol': return lag(roll(self.v,n,minp=max(5,n//2)))
        if name=='ratio': return roll(self.ratio,n)
        if name=='high': return lag(roll(self.h,n,'max'))
        if name=='low': return lag(roll(self.l,n,'min'))
        if name=='near':
            highs=np.maximum.reduceat(np.where(self.good,self.h,-np.inf),np.r_[0,self.ends[:-1]+1],axis=0)
            highs[~np.isfinite(highs)]=np.nan
            return lag(roll(highs,n,'max'))[self.session]
        if name=='trend':
            b=self.b[self.ends]
            return lag(b>roll(b,n))[self.session]
        if name=='breadth':
            c=self.c[self.ends]
            ma=roll(c,n)
            return lag(((c>ma).sum(axis=1)/np.maximum(1,np.isfinite(ma).sum(axis=1)))[:,None])[self.session]
        if name=='risk':
            b=self.b[self.ends]
            return lag(roll(b/lag(b)-1,n,'std'))[self.session]*np.sqrt(52 if self.tf=='1w' else 252)
        raise ValueError(name)

    def original(self,p):
        i,j,e,sl,tp,policy=self.anchor
        t=i+self.start
        gate=(self.h[t,j]>self.l[t,j])&(self.h[t-1,j]>self.l[t-1,j])
        if self.slug=='fvg_retest': gate &= self.h[t-2,j]>self.l[t-2,j]
        gate &= (e-sl>=p['min_stop']*e)&(e-sl<=p['max_stop']*e)&(tp>e)
        ptr=np.r_[0,np.cumsum(np.bincount(i[gate],minlength=len(self.c)-self.start))]
        info=np.column_stack((j,e,sl,tp,np.ones(len(i)),np.zeros(len(i))))[gate]
        return ptr,info,'open' if policy==3 else 'limit',self.calc('atr',14)

    def build(self,p):
        o,h,l,c,v=self.o,self.h,self.l,self.c,self.v
        s=self.slug
        A=self.calc('atr',p['atr'])
        prev=lag(c)
        N=len(c)
        t=np.arange(N)[:,None]
        body=c-o
        depth=p.get('depth',0)
        stop=p.get('stop')
        target=p['target']
        entry=p['entry']
        cancel=None
        tp=None
        ok=self.good&(self.age>=p['history'])&(t>=self.start)&(A>0)&(h>l)
        if p['flat']=='both': ok &= lag(h>l)
        if p['volume']:
            normal=self.calc('vol',p['volume_window'])
            if self.tf!='1w':
                # Compare the same intraday slot on earlier sessions.
                normal=np.full_like(v,np.nan)
                for minute in np.unique(self.m):
                    ids=self.m==minute
                    normal[ids]=lag(roll(v[ids],p['volume_window'],minp=5))
            ok &= v>=normal*p['volume']
        if p['trend']: ok &= self.calc('trend',p['trend'])
        if p['breadth']: ok &= self.calc('breadth',20)>=p['breadth']
        if p['turnover']:
            tv=p['turnover']
            if isinstance(tv,str):
                a,b=np.nanquantile(self.tv[self.tv>0],[1/3,2/3])
                ok &= (self.tv>0)&dict(bottom=self.tv<=a,middle=(self.tv>a)&(self.tv<=b),top=self.tv>b)[tv]
            else: ok &= self.tv>=tv if tv>0 else (self.tv>0)&(self.tv<5)
        if p['near_high']: ok &= c>=p['near_high']*self.calc('near',52 if self.tf=='1w' else 252)
        if p['shock']: ok &= abs(c-prev)>=A*p['shock']
        risk=self.calc('risk',12 if self.tf=='1w' else 20)
        if p['volatility']=='low': ok &= risk<=.20
        if p['volatility']=='high': ok &= risk>.20
        if s in ('irl_to_erl','erl_to_irl','mmxm','mss') or target in ('swing','pool','second'):
            ph,ph2,pl,age=self.calc('pivot',p['swing'])
        if s=='vacuum_block':
            edge=lag(h)
            opening=(self.m==555)[:,None]
            if p['session']=='prior_day':
                daily=np.maximum.reduceat(np.where(self.good,h,-np.inf),np.r_[0,self.ends[:-1]+1],axis=0)
                edge=lag(daily)[self.session]
                ok &= opening&np.isfinite(edge)
            elif p['session']=='opening': ok &= opening
            elif p['session']=='later': ok &= ~opening
            elif p['session']=='stub': ok &= (self.m==915)[:,None]
            elif p['session']=='exclude_stub': ok &= (self.m!=915)[:,None]
            gap=l-edge
            ok &= (gap>=p['gap']*A)&(c>=l+p['strength']*(h-l))
            if p['max_gap']: ok &= gap<=l*p['max_gap']
            e=l-depth*gap
            sl=edge if stop=='edge' else e-A
            if target=='projection': tp=h+gap
        elif s=='ctrl_range_breakout_pullback':
            top=self.calc('high',p['range_n'])
            bot=self.calc('low',p['range_n'])
            ok &= (c>top+A*p['clearance'])&(prev<=lag(top))&(abs(body)>=p['body']*A)
            e=top-depth*(c-top)
            sl=roll(l,3,'min') if stop=='leg' else top-.5*A
            if target=='range': tp=top+top-bot
        elif s=='ctrl_raw_ob':
            low=high=anchor=np.full_like(c,np.nan)
            for k in range(p['age'],0,-1):
                down=lag(c,k)<lag(o,k)
                if p['anchor']=='generic': down=np.isfinite(lag(c,k))
                low=np.where(down,lag(l,k),low)
                high=np.where(down,lag(h,k),high)
                anchor=np.where(down,lag(o,k),anchor)
            ok &= (body>=A*p['body'])&(c>high)
            e=anchor if p['anchor']=='open' else (high+low)/2 if p['anchor']=='mid' else (o+c)/2
            sl=low if stop=='wick' else l
        elif s in ('rs_nifty_proxy','fvg_retest'):
            edge=lag(h,2)
            gap=l-edge
            if p.get('control')!='leader':
                ok &= lag(body)>=p['body']*lag(A)
                if p.get('shape')=='impulse':
                    ok &= gap<=0
                    e=lag(o)+lag(body)*(1-depth)
                else:
                    ok &= gap>=p['width']*A
                    e=l-depth*gap
                    if p['cancel_far']: cancel=edge
                if p['flat']=='both': ok &= lag(h>l,2)
                sl=edge if stop=='edge' else lag(l,2)
                if p['discount']: ok &= e<=(self.calc('high',20)+self.calc('low',20))/2
            else:
                e=c
                sl=c-A
                entry='open'
            if s=='rs_nifty_proxy':
                n=p['look']
                skip=p['skip']
                rs=lag(np.log(self.ratio/lag(self.ratio,n)),skip)
                if p['slope']: ok &= lag(self.ratio,skip)>lag(self.ratio,p['slope']+skip)
                if p['rank']=='residual':
                    x=self.b/lag(self.b)-1
                    y=c/prev-1
                    beta=(roll(x*y,n)-roll(x,n)*roll(y,n))/np.maximum(roll(x,n,'std')**2,1e-8)
                    rs=lag(np.log(c/lag(c,n))-beta*np.log(self.b/lag(self.b,n)),skip)
                if p['rank']=='sector':
                    for sector in np.unique(self.sectors):
                        j=self.sectors==sector
                        rs[:,j]-=pd.DataFrame(rs[:,j]).median(axis=1).to_numpy()[:,None]
                if p['rank']=='percentile': ok &= pd.DataFrame(rs).rank(axis=1,pct=True).to_numpy()>=.8
                ok &= rs>=p['lead']
        elif s=='liquidity_void':
            n=p['run']
            origin=lag(l,n-1)
            if p['shape']=='run':
                ok &= roll((body>=p['body']*A).astype(float),n,'min')==1
                overlap=np.maximum(0,np.minimum(c,prev)-np.maximum(o,lag(o)))/np.maximum(body,1e-6)
                ok &= roll(overlap,n-1,'max')<=p['overlap']
            else: origin=l
            ok &= c-origin>=p['move']*A
            e=c-depth*(c-origin)
            sl=origin if stop=='origin' else e-.5*A
        elif s=='nwog_continue':
            if self.tf=='1w':
                if p['calendar']=='weekday': raise ValueError('weekday needs intraday panel')
                opening=o
                ref=prev
                first=l
                # Weekly date is the first observed session, even on holiday weeks.
                holidays=(pd.to_datetime(self.d.astype(str)).weekday!=0)[:,None]
            else:
                starts=np.r_[0,self.ends[:-1]+1]
                opening=o[starts][self.session]
                ref=lag(c[self.ends])[self.session]
                first=l
                if p['clock']=='first_day':
                    first=np.minimum.reduceat(l,starts,axis=0)[self.session]
                    ok &= np.isin(t,self.ends)
                else: ok &= (self.m==555)[:,None]
                weekly=np.r_[False,self.week[starts[1:]]!=self.week[starts[:-1]]][self.session,None]
                ok &= ~weekly if p['calendar']=='weekday' else weekly
                dates=pd.to_datetime(self.d[starts].astype(str))
                holidays=np.r_[False,np.diff(dates.values)/np.timedelta64(1,'D')>3][self.session,None]
            if p['calendar']=='holiday': ok &= holidays
            if p['calendar']=='weekend': ok &= ~holidays
            gap=opening-ref
            ok &= (gap>=p['gap']*lag(A))&(first>=ref+p['hold']*gap)
            e=c if entry=='open' else opening
            sl=first if stop=='first' else ref+.5*gap
            if target=='projection': tp=opening+gap
        elif s=='mss':
            crossing=(h if p['confirm']=='wick' else c)>ph
            ok &= crossing&(prev<=ph)&(body>=p['body']*A)
            edge=lag(h,2)
            if p['imbalance']: ok &= l>edge
            swept=(l<lag(pl))&(c>=lag(pl))
            level=l<=lag(pl)+.25*A
            engaged={'sweep':swept,'level':level,'any':level|(l<=lag(l)),'none':self.good}[p['gate']]
            ok &= lag(roll(engaged.astype(float),p['engage'],'max'))>0
            e=np.where(l>edge,l-depth*(l-edge),ph)
            sl=roll(l,5,'min')
            # A broken swing is already behind price. Use confirmed overhead levels.
            if target in ('pool','second'):
                candidates=np.stack([ph2,self.calc('high',20),self.calc('high',52)])
                first=np.min(np.where(candidates>c,candidates,np.inf),axis=0)
                tp=first if target=='pool' else np.min(np.where(candidates>first,candidates,np.inf),axis=0)
        elif s=='mmxm':
            level=ph if p['shift']=='pivot' else self.calc('high',1 if p['shift']=='prior_high' else 2)
            top,bot,floor,fire=mmxm(h,l,c,o,A,level,p['box'],p['box_width'],p['expansion'],p['reversal'],
                                    p['body'],p['gap_age'],['all','no_box','no_expansion','no_shift','no_gap'].index(p['gate']))
            ok &= fire==1
            e=(o+c)/2 if p['gate']=='no_gap' else l-depth*(l-lag(h,2))
            sl=floor if stop=='extreme' else bot
            tp={'box_far':top,'box_near':bot,'box_mid':(top+bot)/2}.get(target)
        elif s=='amd_swing':
            delay=p['manip']
            back=0
            top=lag(self.calc('high',p['box']),delay+back-1)
            bot=lag(self.calc('low',p['box']),delay+back-1)
            floor=lag(roll(l,delay,'min'),back)
            gate=p['gate']
            if gate!='no_box': ok &= (top-bot)<=p['box_width']*lag(A,delay+back)
            if gate not in ('no_expansion','no_sweep'):
                ok &= (bot-floor>=p.get('expansion',p.get('sweep'))*lag(A,back))&(floor<bot)
            if gate!='no_displacement': ok &= lag(body,back)>=lag(A,back)*p['body']
            if gate!='no_sweep':
                ok &= (roll(l,p['delay']+1,'min')<bot)&(lag(roll(h,delay-1,'max'))<=top)
            if gate!='no_shift': ok &= c>lag(o)
            ok &= c>bot
            e=c if entry=='open' else bot
            sl=floor if stop=='extreme' else bot
            tp={'box_far':top,'box_near':bot,'box_mid':(top+bot)/2,'projection':floor+2*(top-floor)}.get(target)
        elif s=='irl_to_erl':
            e=c if entry=='open' else (o+c)/2
            sl=np.full_like(c,np.nan)
            for k in range(p['gap_age'],0,-1):
                lower=lag(h,k+2)
                upper=lag(l,k)
                tag=roll(l,k,'min')
                good=(upper>lower)&(tag<=upper)&(roll(c,k,'min')>=lower)&(c>upper)
                if p['discount']: good &= upper+lower<=ph+pl
                sl=np.where(good,np.minimum(lower,tag) if stop=='tag' else lower,sl)
            ok &= (body>=p['body']*A)&(age<=p['age'])
            if target in ('pool','second'): tp=ph if target=='pool' else ph2
        elif s=='erl_to_irl':
            floor=roll(l,p['delay']+1,'min')
            ref=lag(pl,p['delay']+1)
            ok &= (floor<ref)&(ref-floor>=p['sweep']*A)&(c>ref)&(l>lag(h,2))
            ok &= ref>=lag(roll(l,p['age'],'min'),p['delay']+1)
            if p['fresh']: ok &= lag(roll(l,p['age'],'min'),p['delay']+1)>=ref
            e=l-depth*(l-lag(h,2))
            sl=np.minimum(floor,lag(l,2)) if stop=='extreme' else lag(l,2)
            pool=np.full_like(c,np.nan)
            for k in range(p['target_age'],0,-1):
                near=lag(h,k)
                far=lag(l,k+2)
                good=(near<far)&(roll(h,k,'max')<near)&(near>e)
                pool=np.where(good,(near+far)/2 if target=='mid' else near,pool)
            if p['gate']=='all':
                ok &= np.isfinite(pool)
                if target in ('near','mid'): tp=pool
            else: ok &= ~np.isfinite(pool)
        else: raise ValueError(s)
        if entry=='open': e=c
        sl=sl-p['stop_pad']*A
        if target=='impulse': tp=h
        if target=='high20': tp=self.calc('high',20)
        if target=='swing': tp=ph
        if p['tick']:
            tick=p['tick']
            e=np.floor(e/tick)*tick
            sl=np.floor(sl/tick)*tick
            if tp is not None: tp=np.ceil(tp/tick)*tick
        distance=e-sl
        if tp is None: tp=e+distance*(float(target[:-1]) if target.endswith('R') else 2.)
        if target=='time': tp=np.full_like(e,1e30)
        if p['tick']: tp=np.ceil(tp/p['tick'])*p['tick']
        ok &= (distance>=p['min_stop']*e)&(distance<=p['max_stop']*e)&(sl>0)&np.isfinite(tp)&(tp>e)
        if p['min_room']:
            ok &= tp-e-(tp+e)*p['cost']/10000>=distance*p['min_room']
        i,j=np.nonzero(ok)
        ptr=np.r_[0,np.cumsum(np.bincount(i-self.start,minlength=N-self.start))]
        scale=np.clip(.15/np.maximum(.01,risk[i,0]),.25,1) if p['volatility']=='scale' else np.ones(len(i))
        scale=np.nan_to_num(scale,nan=0.)
        info=np.column_stack([j,e[i,j],sl[i,j],tp[i,j],scale,np.zeros(len(i)) if cancel is None else cancel[i,j]])
        return ptr,info,entry,A
