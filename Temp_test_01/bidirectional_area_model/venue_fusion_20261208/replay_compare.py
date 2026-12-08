"""Run old and new processors frame by frame (no tracker). usage: fullframe.py old.py new.py rows.json out.json"""
import sys,json,importlib.util,collections,cv2,numpy as np
def load(p,n):
    sp=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(sp); sys.modules[n]=m; sp.loader.exec_module(m); return m
old,new=load(sys.argv[1],'pold'),load(sys.argv[2],'pnew')
files=[(r['session'],r['color'],r['label'],r['file'],r['folder']) for r in json.load(open(sys.argv[3]))]
T=collections.defaultdict(lambda: collections.defaultdict(collections.Counter)); details=[]
for sess,color,label,f,folder in files:
    rgb=cv2.cvtColor(cv2.imread(f),cv2.COLOR_BGR2RGB); key=' '.join([sess,color,label]); rec={'file':f,'key':key}
    for name,mod in [('old',old),('new',new)]:
        out,changed,ds=mod.process_frame(rgb)
        t=T[key][name]; t['n']+=1
        mine=[d for d in ds if d['metrics']['source_color']==color]
        main=max(mine,key=lambda d:d['metrics']['model_area_pixels']) if mine and label!='none' else None
        swap_main=bool(main and main['metrics']['decision'].endswith('TEXTURE'))
        if label!='none':
            if main is None: t['no_target']+=1
            want = label!='stand'
            ok = (swap_main==want) if main is not None else (not want)
            t['ok']+=ok; t['clipped']+=bool(main and main['metrics']['partial_view'])
            if main and main['metrics']['partial_view']: t['clip_ok']+=ok
        spur=[d for d in ds if d is not main and d['metrics']['decision'].endswith('TEXTURE') and d['metrics']['changed_pixels']>0]
        t['frames_spurious']+=bool(spur); t['spurious_px']+=sum(d['metrics']['changed_pixels'] for d in spur)
        rec[name]=dict(swap_main=swap_main,spur=[(d['metrics']['source_color'],d['metrics']['bbox_xywh'],d['metrics']['changed_pixels']) for d in spur])
    details.append(rec)
print('%-22s | %-24s | %-24s'%('group','OLD ok / clipped ok / spurious frames','NEW'))
for k in sorted(T):
    o,n=T[k]['old'],T[k]['new']
    f=lambda t:'%3d/%-3d clip %2d/%-2d sp %3d'%(t['ok'],t['n'],t['clip_ok'],t['clipped'],t['frames_spurious'])
    print('%-22s | %s | %s'%(k,f(o),f(n)))
json.dump(details,open(sys.argv[4],'w'),indent=1,default=str)
