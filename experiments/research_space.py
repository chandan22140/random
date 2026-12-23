"""Finite, independently addressable axes. First value is the research reference."""
import itertools
from math import prod

COMMON = dict(atr=[14,7,21], risk=[.005,.0025,.0075,.01], weight=[.15,.075,.10,.2],
 slots=[10,5,15], new_day=[5,2,8], participation=[.01,.0025,.005],
 expiry=[2,1,3,5], timeout=[12,4,6,8,10,16], min_stop=[.01,.005,.02],
 max_stop=[.30,.10,.20], stop_pad=[0,.1,.25,.5], min_room=[0,.75,1,1.25,1.5],
 target=['native','1R','1.5R','2R','3R','time','high20','swing'],
 entry=['limit','open','reclaim'], partial=[0,.25,.5], trail=[0,1.5,2.5,3],
 breakeven=[0,1,1.5], be_volume=[0,1,1.5], volume=[0,1,1.25,1.5,1.75],
 volume_window=[20,10,40], trend=[0,10,20,50], breadth=[0,.4,.5,.6],
 turnover=[0,5,50,-1], volatility=['off','low','high','scale'],
 near_high=[0,.85,.95], sector_slots=[0,1,2], tick=[0,.01,.05],
 fill=['through','touch','depth10'], flat=['both','signal'], swing=[3,2,5],
 shock=[0,1,2], skip=[0,1], history=[60,120,200], cost=[20,10,15,30])

FVG=dict(width=[.2,.1,.25,.35],body=[.8,.5,1.1],depth=[.5,0,.25,.75],
         discount=[False,True],cancel_far=[True,False])
BOX=dict(box=[10,7,15],box_width=[3,2.3,3.8],sweep=[.1,0,.25,.5],
         delay=[2,0,1],body=[.6,.4,.9],stop=['extreme','box'],target=['projection','box_mid','box_far'])
SW=dict(age=[8,4,12],sweep=[.1,0,.25,.5],delay=[1,0,2],fresh=[False,True])
EXTRA={
'vacuum_block':dict(gap=[.4,.25,.7,1],depth=[0,.25,.5,.75],strength=[.5,.75,.9],
 session=['any','opening','later','prior_day','exclude_stub','stub'],stop=['edge','atr'],
 target=['projection'],expiry=[5,1,2,3],timeout=[35,14,20,70],min_stop=[.005,.01,.02],
 max_stop=[.2,.1,.3],max_gap=[0,.03,.05],flat=['both','signal'],entry=['limit','open','reclaim']),
'ctrl_range_breakout_pullback':dict(range_n=[20,12,30],clearance=[.2,.1,.4],body=[.6,.35,1],
 depth=[0,.25,.5],stop=['leg','level'],target=['range','impulse'],expiry=[2,1,3]),
'ctrl_raw_ob':dict(age=[3,1,2],body=[1,.7,1.25,1.5],anchor=['open','mid','generic'],
 stop=['wick','impulse'],target=['impulse']),
'fvg_retest':dict(**FVG,shape=['gap','impulse'],stop=['candle','edge']),
'rs_nifty_proxy':dict(**{**FVG,'width':[.15,.08,.25]},look=[20,13,26,52],lead=[.02,0,.01,.04],
 slope=[5,0,3,10],rank=['ratio','residual','sector','percentile'],control=['gap','leader'],
 ratio_exit=[0,10,20]),
'liquidity_void':dict(run=[3,2,4],move=[2.2,1.5,3.2],overlap=[.25,.1,.4],
 body=[.7,.5,.9],depth=[.5,.25,.75],shape=['run','shock'],stop=['origin','edge'],target=['impulse']),
'nwog_continue':dict(gap=[.25,.5,1],hold=[.5,.25,.75],calendar=['all','weekend','holiday','weekday'],
 clock=['week','first_hour','first_day'],stop=['first','mid'],target=['projection'],entry=['open','limit']),
'mss':dict(engage=[5,3,10],body=[.8,.5,1.1],confirm=['close','wick'],
 gate=['any','sweep','level','none'],imbalance=[True,False],depth=[.5,0,.25],target=['pool','second']),
'amd_swing':dict(**BOX,gate=['all','no_box','no_sweep','no_displacement','no_shift'],manip=[5,4,7],entry=['open','limit']),
'mmxm':dict(**{**BOX,'box':[8,6,12],'box_width':[2.6,2,3.4],'body':[.8,.5,1.15],'target':['box_far','box_mid','box_near']},
 expansion=[2,1,1.5,2.8],reversal=[12,3,5,8,18],gap_age=[3,1,2,8,12],depth=[.5,0,.25],
 shift=['pivot','prior_high','two_high'],
 gate=['all','no_box','no_expansion','no_shift','no_gap'],expiry=[2,1,3]),
'irl_to_erl':dict(age=[8,4,12],discount=[True,False],body=[.6,.4,.9],
 gap_age=[8,4,12],entry=['open','limit'],target=['pool','second'],stop=['tag','edge']),
'erl_to_irl':dict(**SW,target_age=[4,2,8],target=['near','mid'],depth=[.5,0,.25],
 gate=['all','no_gap_target'],stop=['extreme','candle'])}

PAIRS=[('risk','slots'),('risk','volatility'),('weight','slots'),('sector_slots','slots'),
 ('entry','expiry'),('entry','near_high'),('expiry','turnover'),('turnover','breadth'),
 ('turnover','timeout'),('volume','timeout'),('volume','volume_window'),('volume','confirm'),
 ('volume','body'),('volume','turnover'),('trend','breadth'),('volatility','timeout'),
 ('stop','target'),('stop_pad','target'),('depth','stop'),('depth','target'),('depth','fill'),
 ('breakeven','be_volume'),('partial','target'),('trail','timeout'),('cost','participation'),
 ('atr','body'),('swing','age'),('swing','target'),('age','min_room'),('range_n','clearance'),('age','body'),
 ('width','timeout'),('width','body'),('width','depth'),('shock','timeout'),('lead','look'),
 ('rank','look'),('rank','turnover'),('near_high','turnover'),('skip','look'),('look','ratio_exit'),
 ('run','move'),('run','overlap'),('gap','hold'),('calendar','clock'),('clock','hold'),
 ('gap','depth'),('strength','expiry'),('session','gap'),('session','turnover'),('session','volume'),
 ('sweep','delay'),('sweep','volatility'),('target_age','target'),('box','box_width'),
 ('box','expansion'),('reversal','gap_age'),('shift','expansion'),('shift','gap_age'),
 ('delay','gap_age'),('gate','body'),('engage','gate'),('manip','delay'),('calendar','hold')]


def space(slug):
    d={**COMMON,**EXTRA[slug]}
    if 'target' in EXTRA[slug]:
        d['target']=list(dict.fromkeys(EXTRA[slug]['target']+COMMON['target'][1:]))
    d['turnover']=COMMON['turnover']+['bottom','middle','top']
    if slug!='rs_nifty_proxy': d.pop('skip')
    if d['target'][0]=='native': d['target']=['2R']+[v for v in d['target'] if v not in ('native','2R')]
    if slug=='mmxm':
        d.pop('sweep')
        d.pop('delay')
    return d


# Exact higher-order products, each evaluated around the same reference.
FOCUS={
 'vacuum_block':'gap depth stop target expiry',
 'ctrl_range_breakout_pullback':'range_n clearance depth stop target',
 'ctrl_raw_ob':'age body anchor stop target',
 'fvg_retest':'width body depth stop target',
 'rs_nifty_proxy':'look skip rank lead ratio_exit',
 'liquidity_void':'run move overlap depth target',
 'nwog_continue':'clock calendar gap hold stop target',
 'mss':'engage gate confirm volume body',
 'amd_swing':'box box_width sweep delay target',
 'mmxm':'box expansion shift reversal gap_age',
 'irl_to_erl':'swing age discount gap_age target',
 'erl_to_irl':'sweep delay fresh target_age target',
}


def products(slug):
    return [spec.split() for spec in (
        FOCUS[slug], 'entry stop_pad target timeout', 'risk slots weight participation',
        'breakeven be_volume partial trail', 'volume volume_window turnover breadth',
        'fill cost participation expiry')]


def configs(slug,design='guided',axes=()):
    d=space(slug)
    base={k:v[0] for k,v in d.items()}
    if axes or design=='full':
        names=list(axes or d)
        if len(set(names))!=len(names) or not set(names)<=d.keys(): raise ValueError(names)
        for vals in itertools.product(*(d[k] for k in names)):
            yield dict(base,**dict(zip(names,vals)))
        return
    if design=='campaign':
        yield from configs(slug,'guided')
        yield from configs(slug,'pairs')
        for group in products(slug):
            yield from configs(slug,axes=group)
        return
    yield base
    if design=='base': return
    for k,values in d.items():
        for v in values[1:]:
            cfg=dict(base,**{k:v})
            if k=='be_volume': cfg['breakeven']=1
            if k=='volume_window': cfg['volume']=1.25
            if k=='calendar' and v=='weekday': cfg['clock']='first_day'
            yield cfg
    if design=='single': return
    pairs=itertools.combinations(d,2) if design=='pairs' else PAIRS
    seen=set()
    for a,b in pairs:
        if a not in d or b not in d or frozenset((a,b)) in seen: continue
        seen.add(frozenset((a,b)))
        for u,v in itertools.product(d[a][1:],d[b][1:]):
            if (a,b)==('breakeven','be_volume') and u==1: continue
            if (a,b)==('volume','volume_window') and u==1.25: continue
            if (a,b)==('calendar','clock') and u=='weekday' and v=='first_day': continue
            cfg=dict(base,**{a:u,b:v})
            if cfg['be_volume'] and not cfg['breakeven']: cfg['breakeven']=1
            if cfg['volume_window']!=20 and not cfg['volume']: cfg['volume']=1.25
            yield cfg


def size(slug,design,axes=()):
    d=space(slug)
    if axes or design=='full':
        return prod(len(d[k]) for k in axes or d)
    return sum(1 for _ in configs(slug,design))
