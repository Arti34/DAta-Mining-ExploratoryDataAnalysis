"""Execute notebooks in clean kernels and verify outputs. Smoke mode uses TEST DATA ONLY."""
import argparse, json, os, tempfile, shutil, traceback, time
from pathlib import Path
import numpy as np
import pandas as pd
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOKS=[('part1/01_airbnb_tabular.ipynb','airbnb_outputs'),('part1/02_delhi_weather_timeseries.ipynb','weather_outputs'),('part2/03_agentic_eda.ipynb','agent_outputs')]

def fixtures(work):
    rng=np.random.default_rng(42); n=1400
    room=rng.choice(['Private room','Entire home/apt','Shared room'],n)
    borough=rng.choice(['Manhattan','Brooklyn','Queens','Bronx','Staten Island'],n)
    a=pd.DataFrame({'id':np.arange(n),'host_id':rng.integers(1,300,n),'name':rng.choice(['test listing','sample room',None],n),'neighbourhood_group':borough,'neighbourhood':rng.choice(['A','B','C','D'],n),'room_type':room,'latitude':rng.uniform(40.5,40.9,n),'longitude':rng.uniform(-74.1,-73.6,n),'price':np.maximum(10,70+100*(room=='Entire home/apt')+70*(borough=='Manhattan')+rng.normal(0,25,n)),'minimum_nights':rng.integers(1,100,n),'number_of_reviews':rng.integers(0,40,n),'last_review':rng.choice(['2019-06-01','2019-01-01',None],n),'reviews_per_month':rng.choice([.5,1.,3.,np.nan],n),'calculated_host_listings_count':rng.integers(1,5,n),'availability_365':rng.integers(0,366,n)})
    a.loc[0,'price']=0; a.loc[1,'latitude']=90; a.loc[2,'availability_365']=999; a.loc[3,'minimum_nights']=0
    a=pd.concat([a,a.iloc[[4]]],ignore_index=True); a.to_csv(work/'AB_NYC_2019.csv',index=False)
    dates=pd.date_range('2013-01-01',periods=900); w=pd.DataFrame({'date':dates,'meantemp':22+10*np.sin(np.arange(900)*2*np.pi/365)+rng.normal(0,2,900),'humidity':rng.uniform(20,95,900),'wind_speed':rng.uniform(0,20,900),'meanpressure':rng.normal(1015,10,900)})
    w.loc[10,'meanpressure']=59; w.loc[20,'humidity']=np.nan; w.loc[30,'meantemp']=np.nan; w.loc[40,'humidity']=150
    w=w.drop(index=50); w.iloc[:780].to_csv(work/'DailyDelhiClimateTrain.csv',index=False); w.iloc[779:].to_csv(work/'DailyDelhiClimateTest.csv',index=False) # overlap on purpose

def check_outputs(out, report, smoke):
    if out.name=='agent_outputs':
        report['agent_status']='SETUP ONLY - live agent not tested'
        if not smoke and os.getenv('GEMINI_API_KEY'):
            for name in ['airbnb','weather']:
                trace=json.loads((out/name/'agent_trace.json').read_text())
                assert sum('observation' in x and 'error' not in x['observation'] for x in trace)>=5
                assert (out/name/'agent_report.md').stat().st_size>0
            report['agent_status']='PASS - live Gemini API tool calls and reports generated'
        return
    for fname in ['validation_scores.csv','test_scores.csv','test_predictions.csv','feature_scores.csv','raw_quality.csv']:
        assert (out/fname).is_file(), f'Missing {fname}'
    v=pd.read_csv(out/'validation_scores.csv'); t=pd.read_csv(out/'test_scores.csv'); p=pd.read_csv(out/'test_predictions.csv')
    assert len(v)>=6 and set(v.model)==set(t.model)
    assert np.isfinite(v[['MAE','RMSE','R2']].to_numpy()).all() and np.isfinite(t[['MAE','RMSE','R2']].to_numpy()).all()
    assert np.allclose(p.actual-p.prediction,p.error)
    assert (v.MAE>=0).all() and (t.RMSE>=t.MAE-1e-8).all()
    assert len(p)>0 and len(list(out.glob('*.png')))>=8
    report.update({'conventional_models':int((~v.model.str.startswith('AutoViML ')).sum()),'autoviml_models':int(v.model.str.startswith('AutoViML ').sum()),'prediction_rows':len(p),'charts':len(list(out.glob('*.png'))),'automl_status':'PASS' if v.model.str.startswith('AutoViML ').sum()>=2 else 'NOT COMPLETE - AutoViML not verified'})

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--skip-autoviml',action='store_true'); ap.add_argument('--output',type=Path,default=ROOT/'executed'); args=ap.parse_args()
    dest=args.output.resolve(); dest.mkdir(parents=True,exist_ok=True)
    os.environ.update({'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2','MPLBACKEND':'module://matplotlib_inline.backend_inline'})
    if args.smoke:
        os.environ['SKIP_AUTOVIML']='1'; os.environ.pop('GEMINI_API_KEY',None)
    elif args.skip_autoviml: os.environ['SKIP_AUTOVIML']='1'
    else: os.environ.pop('SKIP_AUTOVIML',None)
    status={'mode':'SYNTHETIC TEST FIXTURES - NOT KAGGLE RESULTS' if args.smoke else 'REAL KAGGLE CSV FILES (user supplied when available)','notebooks':[]}
    with tempfile.TemporaryDirectory(prefix='cmpe255_') as td:
        work=Path(td)
        if args.smoke: fixtures(work)
        else:
            for p in (ROOT/'data').glob('*.csv'): shutil.copy2(p,work/p.name)
        for rel,folder in NOTEBOOKS:
            start=time.monotonic(); report={'notebook':rel}; status['notebooks'].append(report)
            nb=nbformat.read(ROOT/rel,4); nbformat.validate(nb)
            for c in nb.cells:
                if c.cell_type=='code': compile(c.source,rel,'exec')
            if args.smoke:
                # Exercise the tool registry and agent orchestration in a real notebook kernel.
                # All responses below are mocked; they are NOT Gemini outputs.
                if folder=='agent_outputs':
                    nb.cells.append(nbformat.v4.new_code_cell('''\nfrom unittest.mock import patch\nassert clean_json(float('-inf')) is None\nassert clean_json('NaN') == 'NaN'\nfor label,frame,actions in [('airbnb',air,[('profile',{}),('group',{'group':'room_type','value':'price'}),('correlation',{}),('distribution',{'column':'price'}),('geo',{})]),('weather',weather,[('profile',{}),('time_check',{}),('invalid_range',{'column':'meanpressure','min':850,'max':1100}),('seasonality',{'column':'meantemp'}),('correlation',{})])]:\n    responses=[{'action':a,'args':b,'reason':'MOCK TEST'} for a,b in actions]+[{'action':'finish','args':{},'report':'MOCK TEST REPORT - NOT LIVE AI'}]\n    replies=iter(responses)\n    def mock_request(*args,**kwargs):\n        return {'candidates':[{'content':{'parts':[{'text':json.dumps(next(replies))}]}}]}\n    with patch('__main__.request_json',side_effect=mock_request):\n        MODEL='mock-model'; trace,report=agent(frame,'TEST ONLY','mock_'+label)\n    assert len(trace)==6 and all('error' not in x.get('observation',{}) for x in trace)\nprint('MOCK agent loop: PASS (two datasets, ten successful tool calls)')\n'''))
            try:
                print('RUN',rel,flush=True)
                NotebookClient(nb,timeout=3000,kernel_name='python3',resources={'metadata':{'path':str(work)}}).execute()
                code=[c for c in nb.cells if c.cell_type=='code']; assert all(c.execution_count is not None for c in code)
                report['executed_code_cells']=len(code); check_outputs(work/folder,report,args.smoke)
                report['inline_charts']=sum('image/png' in o.get('data',{}) for c in code for o in c.outputs)
                if folder!='agent_outputs': assert report['inline_charts']>=8, 'Plots were not captured inside the notebook'
                if args.smoke and folder=='agent_outputs': report['mock_agent_status']='PASS - scripted mock replies, 10 successful analysis calls; no live LLM'
                report['execution']='PASS'
            except Exception as exc:
                report['execution']='FAIL'; report['error']=str(exc)[-3000:]; traceback.print_exc()
            report['seconds']=round(time.monotonic()-start,2)
            if not args.smoke:
                # Save actual executed notebooks, even partial failures, with a clear status report.
                nbformat.write(nb,dest/Path(rel).name)
                source=work/folder
                if source.exists():
                    for p in source.rglob('*'):
                        if p.is_file() and ('autoviml_work' not in p.parts or p.name=='training.log') and p.suffix in {'.csv','.png','.json','.md','.log'}:
                            target=dest/folder/p.relative_to(source); target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,target)
            print(json.dumps(report,indent=2),flush=True)
    status['all_notebook_kernels_passed']=all(x['execution']=='PASS' for x in status['notebooks'])
    status['all_assignment_requirements_verified']=not args.smoke and status['all_notebook_kernels_passed'] and all(x.get('automl_status')=='PASS' for x in status['notebooks'][:2]) and status['notebooks'][2].get('agent_status','').startswith('PASS')
    (dest/'verification.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(status,indent=2),flush=True)
    return 0 if status['all_notebook_kernels_passed'] else 1
if __name__=='__main__': raise SystemExit(main())
