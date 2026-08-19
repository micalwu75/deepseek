#!/usr/bin/env python3
import json, urllib.request, urllib.parse
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd

REPO='tomuopc/a-stock-data'; BRANCH='main'
TREE=f'https://api.github.com/repos/{REPO}/git/trees/{BRANCH}?recursive=1'
RAW=f'https://raw.githubusercontent.com/{REPO}/{BRANCH}/'
BASKET=[('603501','韦尔股份','芯片设计/算力'),('603986','兆易创新','芯片设计/算力'),('002049','紫光国微','芯片设计/算力'),('300782','卓胜微','芯片设计/算力'),('688008','澜起科技','芯片设计/算力'),('688041','海光信息','芯片设计/算力'),('688256','寒武纪-U','芯片设计/算力'),('688981','中芯国际','晶圆制造'),('688347','华虹公司','晶圆制造'),('688249','晶合集成','晶圆制造'),('002371','北方华创','半导体设备'),('688012','中微公司','半导体设备'),('688072','拓荆科技','半导体设备'),('688082','盛美上海','半导体设备'),('688126','沪硅产业','半导体材料'),('688019','安集科技','半导体材料'),('300124','汇川技术','智能制造/机器人'),('002747','埃斯顿','智能制造/机器人'),('688017','绿的谐波','智能制造/机器人'),('603728','鸣志电器','智能制造/机器人')]
H=(5,10,20,60); BUY=35.; SELL=-35.; ZERO=15.; COOL=10

def get(url):
    r=urllib.request.Request(url,headers={'User-Agent':'TECH20-v2.6-baseline/1.0'})
    with urllib.request.urlopen(r,timeout=90) as f:return f.read().decode('utf-8-sig')

def resolve():
    tree=json.loads(get(TREE)); paths=[x['path'] for x in tree.get('tree',[]) if x.get('type')=='blob' and x.get('path','').endswith('.csv')]
    out={}
    for code,_,_ in BASKET:
        m=[p for p in paths if Path(p).name.startswith(code)]
        if not m: raise RuntimeError(f'missing {code}')
        out[code]=sorted(m,key=lambda p:('stock/stock-data/' not in p,len(p),p))[0]
    return out

def load(code,path):
    from io import StringIO
    d=pd.read_csv(StringIO(get(RAW+urllib.parse.quote(path,safe='/')))); cm={c.lower():c for c in d.columns}
    x=pd.DataFrame({'date':pd.to_datetime(d[cm['date']],errors='coerce'),'open':pd.to_numeric(d[cm['open']],errors='coerce'),'high':pd.to_numeric(d[cm['high']],errors='coerce'),'low':pd.to_numeric(d[cm['low']],errors='coerce'),'close':pd.to_numeric(d[cm['close']],errors='coerce'),'volume':pd.to_numeric(d[cm['vol']],errors='coerce')}).dropna().sort_values('date').drop_duplicates('date')
    return x.reset_index(drop=True)

def enrich(x):
    p=x.close.shift(1); ret=x.close.pct_change(); m5=x.close.pct_change(5); vm=x.volume.rolling(20,min_periods=5).mean(); vs=x.volume.rolling(20,min_periods=5).std().replace(0,np.nan); vz=((x.volume-vm)/vs).clip(-3,3).fillna(0)
    tr=pd.concat([(x.high-x.low).abs(),(x.high-p).abs(),(x.low-p).abs()],axis=1).max(axis=1)
    e=np.tanh(ret.fillna(0)*18+m5.fillna(0)*6+vz*.25)*100; e=e.where(e.abs()>=ZERO,0)
    bad=(ret.abs()>.35)|((tr/p.replace(0,np.nan))>.45)|(x.close<=0); x['energy']=e.mask(bad,0).fillna(0)
    lo=x.close.rolling(60,min_periods=20).min(); hi=x.close.rolling(60,min_periods=20).max(); x['pos']=((x.close-lo)/(hi-lo).replace(0,np.nan)*100).clip(0,100)
    x['pch10']=x.close.pct_change(10)*100; x['ech10']=x.energy-x.energy.shift(10); pos=(x.energy>=BUY).rolling(7,min_periods=1).sum(); neg=(x.energy<=SELL).rolling(7,min_periods=1).sum()
    x['strong_buy']=x.energy>BUY; x['strong_sell']=x.energy<SELL; x['bottom_accum']=(x.pos<=35)&(pos>=4); x['high_distrib']=(x.pos>=65)&(neg>=4); x['down_e_up']=(x.pch10<=-3)&(x.ech10>=15); x['up_e_down']=(x.pch10>=3)&(x.ech10<=-15)
    for h in H:x[f'fwd_{h}']=x.close.shift(-h)/x.close-1
    highs=pd.concat([x.high.shift(-i) for i in range(1,21)],axis=1); lows=pd.concat([x.low.shift(-i) for i in range(1,21)],axis=1); x['mfe20']=highs.max(axis=1)/x.close-1; x['mae20']=lows.min(axis=1)/x.close-1
    return x

def cooldown(mask):
    out=[]; last=-99999
    for i,v in enumerate(mask.fillna(False).values):
        if v and i-last>COOL:out.append(i);last=i
    return out

def split(d,s,e):
    f=(d-s)/(e-s)
    return 'TRAIN' if f<.6 else ('VALID' if f<.8 else 'TEST')

def summary(ev,groups):
    rows=[]
    if ev.empty:return pd.DataFrame()
    for keys,g in ev.groupby(groups,dropna=False):
        if not isinstance(keys,tuple):keys=(keys,)
        r={groups[i]:keys[i] for i in range(len(groups))}; r['samples']=len(g); dr=g.direction.iloc[0]
        for h in H:
            v=pd.to_numeric(g[f'fwd_{h}'],errors='coerce').dropna(); r[f'avg_ret_{h}']=v.mean() if len(v) else np.nan; r[f'hit_{h}']=((v>0).mean() if dr=='BUY' else (v<0).mean()) if len(v) else np.nan
        r['avg_mfe20']=g.mfe20.mean();r['avg_mae20']=g.mae20.mean();rows.append(r)
    return pd.DataFrame(rows)

def bucket(e):
    if 20<=e<40:return '+20~+40'
    if 40<=e<60:return '+40~+60'
    if 60<=e<80:return '+60~+80'
    if 80<=e<=100:return '+80~+100'
    if -40<e<=-20:return '-20~-40'
    if -60<e<=-40:return '-40~-60'
    if -80<e<=-60:return '-60~-80'
    if -100<=e<=-80:return '-80~-100'

def pct(v):return '—' if pd.isna(v) else f'{v*100:.2f}%'

def main():
    out=Path('benchmark/output');out.mkdir(parents=True,exist_ok=True);paths=resolve();meta={c:(n,k) for c,n,k in BASKET};allx={};cov=[]
    for c,n,k in BASKET:
        x=enrich(load(c,paths[c]));allx[c]=x;cov.append({'code':c,'name':n,'category':k,'first_date':x.date.min().date(),'last_date':x.date.max().date(),'rows':len(x)});print(c,n,len(x),x.date.min().date(),x.date.max().date())
    end=min(x.date.max() for x in allx.values());start=end-pd.DateOffset(years=5);events=[];bres=[]
    specs=[('强正量能','BUY','strong_buy'),('底部连续吸筹','BUY','bottom_accum'),('价跌量能升','BUY','down_e_up'),('强负量能','SELL','strong_sell'),('高位连续派发','SELL','high_distrib'),('价涨量能跌','SELL','up_e_down')]
    for c,x0 in allx.items():
        n,k=meta[c];x=x0[(x0.date>=start)&(x0.date<=end)].reset_index(drop=True)
        for sn,dr,col in specs:
            for i in cooldown(x[col]):
                r=x.iloc[i];z={'code':c,'name':n,'category':k,'date':r.date,'signal':sn,'direction':dr,'energy':r.energy,'price_pos':r.pos,'mfe20':r.mfe20,'mae20':r.mae20};z.update({f'fwd_{h}':r[f'fwd_{h}'] for h in H});events.append(z)
        for _,r in x.iterrows():
            b=bucket(r.energy)
            if b:
                z={'code':c,'name':n,'category':k,'date':r.date,'bucket':b,'direction':'BUY' if r.energy>0 else 'SELL','mfe20':r.mfe20,'mae20':r.mae20};z.update({f'fwd_{h}':r[f'fwd_{h}'] for h in H});bres.append(z)
    ev=pd.DataFrame(events);be=pd.DataFrame(bres);cov=pd.DataFrame(cov);cov['effective_start']=cov.first_date.map(pd.Timestamp).map(lambda d:max(d,start).date());cov['effective_end']=cov.last_date.map(pd.Timestamp).map(lambda d:min(d,end).date());cov['short_history']=cov.first_date.map(pd.Timestamp)>start
    ev['split']=[split(d,start,end) for d in ev.date];ea=pd.concat([ev,ev.assign(split='ALL')],ignore_index=True);ss=summary(ea,['split','signal','direction']);bs=summary(be,['bucket','direction']);ps=summary(ev,['code','name','category','signal','direction']);cs=summary(ev,['category','signal','direction'])
    cov.to_csv(out/'coverage.csv',index=False);ev.to_csv(out/'signal_events.csv',index=False);ss.to_csv(out/'signal_summary.csv',index=False);bs.to_csv(out/'energy_bucket_summary.csv',index=False);ps.to_csv(out/'per_stock_summary.csv',index=False);cs.to_csv(out/'per_category_summary.csv',index=False)
    metaout={'baseline_id':'TECH20_v2.6_PRICE_VOLUME_BASELINE','version':'v2.6','data_family':'PRICE_VOLUME','common_start':str(start.date()),'common_end':str(end.date()),'buy_threshold':BUY,'sell_threshold':SELL,'zero_band':ZERO,'cooldown':COOL,'retrieved_at':datetime.now().isoformat(timespec='seconds'),'source_repo':REPO,'source_paths':paths};(out/'baseline_meta.json').write_text(json.dumps(metaout,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# TECH20 v2.6 Baseline — PRICE_VOLUME','',f'- Window: **{start.date()} → {end.date()}**','- Basket: locked TECH20','- Cooldown: 10 trading days','- Split: TRAIN 60% / VALID 20% / TEST 20%','','## Coverage','',cov.to_markdown(index=False),'','## Signal summary (ALL)','']
    t=ss[ss['split']=='ALL'][['signal','direction','samples','hit_5','hit_10','hit_20','hit_60','avg_ret_20','avg_mfe20','avg_mae20']].copy()
    for c in ['hit_5','hit_10','hit_20','hit_60','avg_ret_20','avg_mfe20','avg_mae20']:t[c]=t[c].map(pct)
    lines+= [t.to_markdown(index=False),'','## Out-of-sample TEST summary',''];t=ss[ss['split']=='TEST'][['signal','direction','samples','hit_5','hit_10','hit_20','hit_60','avg_ret_20']].copy()
    for c in ['hit_5','hit_10','hit_20','hit_60','avg_ret_20']:t[c]=t[c].map(pct)
    lines += [t.to_markdown(index=False),'','## Energy bucket diagnostic',''];t=bs[['bucket','direction','samples','hit_20','avg_ret_20','avg_mfe20','avg_mae20']].copy()
    for c in ['hit_20','avg_ret_20','avg_mfe20','avg_mae20']:t[c]=t[c].map(pct)
    lines += [t.to_markdown(index=False),'','This report is the immutable v2.6 TECH20 PRICE_VOLUME baseline for later version comparisons.']
    (out/'TECH20_V26_BASELINE_REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print('done',out)
if __name__=='__main__':main()
