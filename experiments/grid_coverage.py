"""Export traceability from the stored reading notes to the executable grid."""
import json
import pandas as pd
from experiments.research_grid import SRC,DEST,CASES
from experiments.research_space import space,PAIRS,configs

LINKS = """turnover rank look|Turnover proxy for liquidity
look timeout skip|Weekly ranking horizons
volume body|No signed trades
session participation|No observed spread
tick fill|No historical tick schedule
session clock|No auction prints
session volume|Hourly bars only
calendar clock|Calendar proxy
trend range_n clearance|Benchmark bootstrap
anchor age depth|No queue data
fresh age min_room|Pivot and touch proxies
gate shape control|Component controls only
anchor body|Generic candle comparison
turnover timeout volume|Traded value and relative volume
near_high look|Prior high proximity
volatility timeout shock|Index volatility proxy
sweep delay stop_pad|No stop order feed
overlap move run|Candle void proxy
participation fill volume|No depth or imbalance
gap hold clock session|Long continuation and retracement
clock session|Opening gap attribution on held positions
cost fill|Persistence and transaction cost checks
cost|Family bootstrap within case and cost
volatility risk|Scaled exposure
volatility slots|Compare fixed exposure
volume volume_window timeout|Unsigned volume
shock skip timeout|Large move proxy""".splitlines()


def main():
    def read(key):
        return json.loads((SRC/(key+'.json')).read_text(encoding='utf8'))
    notes=read('strategy_notes')
    meta=read('metadata')
    sources=read('source_notes')
    assert len(sources)==len(meta)==len(LINKS)==27
    assert {x[0] for x in notes}==set(CASES.strategy)
    DEST.mkdir(exist_ok=True,parents=True)
    rows=[]
    for s in sources:
        i=s['id']
        axes,limit=LINKS[i-1].split('|')
        m=meta[i-1]
        applies={slug:[k for k in axes.split() if k in space(slug)] for slug,*_ in notes}
        assert all(any(k in a for a in applies.values()) for k in axes.split())
        rows.append(dict(id=i,title=m['title'],doi=m['doi'],note=s['note'],
            evidence='local PDF' if (SRC/'papers'/f'P{i:02}.pdf').exists() else 'source notes',
            scope=limit,axes=axes,available_by_strategy=json.dumps({k:v for k,v in applies.items() if v})))
    pd.DataFrame(rows).to_csv(DEST/'paper_coverage.csv',index=False,encoding='utf-8-sig')
    lines=(SRC.parent/'vacuum_research'/'PAPERS.md').read_text(encoding='utf8').splitlines()
    refs=[line.strip('|').split('|') for line in lines if line.startswith('| [')]
    controls=['flat fill entry','session expiry','participation cost turnover','turnover breadth expiry',
              'session','session','session','turnover timeout','gap depth','volatility risk','volatility risk']
    assert len(refs)==len(controls)
    pd.DataFrame([dict(reference=r[0],notes=' '.join(r[1:]),axes=a) for r,a in zip(refs,controls)]).to_csv(
        DEST/'vacuum_coverage.csv',index=False,encoding='utf-8-sig')
    rows=[]
    for slug,title,ids,rule,hyp,result,first,interaction,decision in notes:
        d=space(slug)
        singles=list(configs(slug,'single'))
        assert all(set(v)=={p[k] for p in singles} for k,v in d.items())
        rows.append(dict(strategy=slug,cases=' '.join(map(str,CASES.loc[CASES.strategy==slug,'case'])),
            sources=str(ids),original=rule,hypothesis=hyp,proposed=first,interaction_notes=interaction,
            decision_notes=decision,axes=json.dumps(d),guided_pairs=' '.join(a+'*'+b for a,b in PAIRS if a in d and b in d)))
    pd.DataFrame(rows).to_csv(DEST/'strategy_coverage.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__': main()
