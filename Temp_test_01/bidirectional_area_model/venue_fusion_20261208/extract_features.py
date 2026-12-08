"""Extract per-image pillar features for all labelled capture folders.
usage: python -I extract_features.py <repo_root> <folder with venue captures> <out.json> <green_v_min>"""
import sys, json, importlib.util
from pathlib import Path
import numpy as np, cv2
repo=Path(sys.argv[1]); dl=Path(sys.argv[2]); out=Path(sys.argv[3]); GV=int(sys.argv[4])
spec=importlib.util.spec_from_file_location('pcp', repo/'recording_color_swap'/'pillar_color_processor.py')
pcp=importlib.util.module_from_spec(spec); sys.modules['pcp']=pcp; spec.loader.exec_module(pcp)
LAB={'tall':'tall','standard':'stand','short':'low','mid':'stand','regular':'stand'}
sources=[]
old=repo/'Temp_test_01'/'pillar_area_model'
for c in ['red','green']:
    for f in ['tall','standard','short']:
        sources.append(('s1115',c,LAB[f],old/f'captures_320x240_{f}_{c}'))
bid=repo/'Temp_test_01'/'bidirectional_area_model'
for c in ['red','green']:
    for f in ['short','mid','tall']:
        sources.append(('s1122',c,LAB[f],bid/f'captures_bidirectional_320x240_{c}_{f}'))
for c,f in [('red','regular'),('red','short'),('red','tall'),('green','regular'),('green','tall')]:
    sources.append(('s1207',c,LAB[f],dl/f'captures_bidirectional_320x240_xianchang_{c}_{f}'))
sources.append(('s1207','green','low',dl/'captures_bidirectional_320x240'))
sources.append(('neg','red','none',dl/'captures_bidirectional_320x240_no_red'))
KEYS=['model_area_pixels','model_area_fraction','log_area','box_ratio','avg_ratio','full_box_ratio','full_avg_ratio','bottom_y','bbox_xywh','partial_view','touches_image_border']
rows=[]
for session,color,label,folder in sources:
    files=sorted(folder.glob('*_raw.png'))
    files=[p for p in files if p.stat().st_size>0]
    for idx,p in enumerate(files):
        rgb=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
        assert rgb.shape==(240,320,3),p
        board=pcp.parking_board_mask(rgb)
        ST=lambda c: pcp.Settings(v_min=GV) if c=='green' else pcp.Settings()
        _,ds=pcp.extract_color(rgb,color,ST(color),board_mask=board)
        other='green' if color=='red' else 'red'
        _,dso=pcp.extract_color(rgb,other,ST(other),board_mask=board)
        # deployed decision per detection, single-frame (no tracker)
        def dec(d,c):
            lab,mar=pcp.infer_exported(pcp.MODELS[c],d['metrics'])
            return lab,mar
        r={'session':session,'folder':folder.name,'file':str(p),'color':color,'label':label,'index':idx,'n_files':len(files),'target_count':len(ds)}
        if ds:
            d=max(ds,key=lambda d:d['metrics']['model_area_pixels'])
            m=d['metrics']; r.update({k:(m[k] if not isinstance(m[k],(np.generic,)) else m[k].item()) for k in KEYS})
            r['bbox_xywh']=[int(v) for v in m['bbox_xywh']]
            lab,mar=dec(d,color); r['deployed_label']=lab; r['deployed_margin']=mar
            r['secondary']=[{'area':int(e['metrics']['model_area_pixels']),'bbox':[int(v) for v in e['metrics']['bbox_xywh']],'pred':dec(e,color)} for e in ds if e is not d]
        r['opposite']=[{'area':int(e['metrics']['model_area_pixels']),'bbox':[int(v) for v in e['metrics']['bbox_xywh']],'pred':dec(e,other)} for e in dso]
        rows.append(r)
    print(session,color,label,folder.name,len(files),flush=True)
out.write_text(json.dumps(rows,indent=1))
