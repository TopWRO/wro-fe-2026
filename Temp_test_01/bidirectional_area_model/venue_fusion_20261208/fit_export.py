"""Fit final red/green SVMs on all plausible full-view rows and export models.json format.
usage: final.py rows.json build_model_dir current_models.json out_models.json"""
import sys, json, warnings; warnings.filterwarnings('ignore')
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
sys.path.insert(0,sys.argv[2]); from build_model import export, evaluate
allr=json.load(open(sys.argv[1])); cur=json.load(open(sys.argv[3]))
def top_only(r):
    x,y,w,h=r['bbox_xywh']; return y==0 and x>0 and x+w<320 and y+h<240
def plausible(r):
    x,y,w,h=r['bbox_xywh']; return r['model_area_pixels']/(w*h)>=.35 and r['box_ratio']<=2.5 and r['full_box_ratio']<=2.5
rows=[r for r in allr if r['session']!='neg' and 'deployed_label' in r and plausible(r)]
CFG={'red':dict(features=['log_area','box_ratio'],scope='pooled',C=10,gamma=0.2,jitter=0,venue_w=1,top_clipped=True),
     'green':dict(features=['log_area','full_box_ratio','bottom_y'],scope='color_specific',C=10,gamma=1.0,jitter=8,venue_w=1,top_clipped=False)}
out={}
for color,c in CFG.items():
    T=[r for r in rows if (c['scope']=='pooled' or r['color']==color) and (not r['partial_view'] or (c['top_clipped'] and top_only(r)))]; X=[];Y=[];W=[]
    for r in T:
        for s in ([0,-c['jitter'],c['jitter']] if c['jitter'] else [0]):
            X.append([r[k]+(s/240 if k=='bottom_y' else 0) for k in c['features']]);Y.append(r['label']);W.append(c['venue_w'] if r['session']=='s1207' else 1)
    X=np.array(X);sc=StandardScaler().fit(X);m=SVC(C=c['C'],gamma=c['gamma'],decision_function_shape='ovo').fit(sc.transform(X),Y,sample_weight=W)
    e=export(sc,m); e['features']=c['features']
    xt=np.array([[r[k] for k in c['features']] for r in T]); _,_,score=evaluate(e,xt)
    assert np.allclose(score,m.decision_function(sc.transform(xt)),atol=1e-8)
    fr=[r['model_area_fraction'] for r in T]; e['area_range']=[min(fr),max(fr)]
    by={}
    for r in T: k='%s_%s_%s'%(r['session'],r['color'],r['label']); by[k]=by.get(k,0)+1
    e['training_samples']=len(T)
    e['selection']=dict(scope=c['scope'],C=c['C'],gamma=c['gamma'],stand_weight=1.0,bottom_row_training_jitter_px=c['jitter'],venue_weight=c['venue_w'],includes_top_clipped_frames=c['top_clipped'],
                        training_frames_by_session=by,training_filter='largest target; fill>=0.35; box_ratio and full_box_ratio <=2.5',green_strong_v_min=55)
    e['default_margin']=0.15; e['calibration_date']='2026-12-08'
    if 'parking_board' in cur[color]: e['parking_board']=cur[color]['parking_board']
    out[color]=e; print(color,len(T),'SV',sum(e['n_support']))
json.dump(out,open(sys.argv[4],'w'),indent=2)
