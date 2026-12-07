"""WP5: cache low-score predictions, choose confidence on val only, evaluate test."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.common.io import read_coco, read_pred, write_csv, write_pred
from src.eval_det import evaluate, load_preds, prf
from src.wp56_utils import b2_config, digest_file, disable_external_tracking, environment, fingerprint, locked_config, log_setup, progress, rows, scale_boxes, seed_everything, select_device, sync, write_json


# I save low-confidence detections once so I can sweep confidence without rerunning inference.
# AP needs the score ranking; using only the final confidence cutoff would truncate it more.
LOW_CONF=.001
CONF_GRID=sorted(set([.001,.005]+[round(x/100,2) for x in range(1,100)]))


def threshold_predictions(preds, threshold):
    return {s:(b[c>=threshold],c[c>=threshold]) for s,(b,c) in preds.items()}


def choose_confidence(gt, preds, grid=CONF_GRID):
    """Only pass val GT here; no test data is accepted or inspected."""
    scores=[]
    for conf in grid:
        result=prf(gt,threshold_predictions(preds,conf))
        scores.append({'conf':float(conf),**{k:float(result[k]) for k in ('precision','recall','f1')}})
    # Pick the highest val F1; on a tie, keep the higher cutoff. Test is not used here.
    pick=max(scores,key=lambda x:(x['f1'],x['conf']))
    return pick,scores


def yolo_predict(model,image,device,imgsz,conf):
    r=model.predict(source=image,imgsz=imgsz,conf=conf,iou=.7,max_det=500,
        device=device,half=False,batch=1,rect=True,verbose=False,save=False)[0]
    return r.boxes.xyxy.detach().cpu().numpy(),r.boxes.conf.detach().cpu().numpy()


def cache_predictions(root,weights,device,imgsz,force=False):
    disable_external_tracking()
    from ultralytics import YOLO
    root=Path(root)
    val=read_coco(root/'annotations/val_gt.json')
    # I need the manually annotated val subset for tuning and all test images for WP9.
    wanted=set(val)|{r['stem'] for r in rows(root,'test')}
    metadata={r['stem']:r for r in rows(root)}
    signature=fingerprint({'weights':digest_file(weights),'imgsz':imgsz,'conf':LOW_CONF,'iou':.7,'max_det':500,
        'half':False,'images':{s:digest_file(root/'images_1600'/f'{s}.jpg') for s in sorted(wanted)}})
    pred_dir=root/'preds/yolov8n_low';pred_dir.mkdir(parents=True,exist_ok=True)
    marker=Path('results/wp5/prediction_manifest.json')
    if marker.exists() and not force and json.loads(marker.read_text())['signature']!=signature:
        raise ValueError('Prediction inputs changed. Use --force explicitly to rebuild predictions and the val confidence lock.')
    reuse=marker.exists() and json.loads(marker.read_text())['signature']==signature and not force
    write_json(marker,{'signature':signature,'complete':False,'environment':environment(device)})
    model=None
    for stem in tqdm(sorted(wanted),desc='YOLO predictions'):
        dest=pred_dir/f'{stem}.json';meta=metadata[stem]
        if reuse and dest.exists():
            saved=read_pred(dest)
            if (saved['width'],saved['height'])==(int(meta['width']),int(meta['height'])):
                continue
        if model is None:model=YOLO(str(weights))
        with Image.open(root/'images_1600'/f'{stem}.jpg') as im:pic=im.convert('RGB')
        sync(device);t=time.perf_counter()
        b,s=yolo_predict(model,pic,device,imgsz,LOW_CONF)
        sync(device);elapsed=time.perf_counter()-t
        # Convert predictions back to original pixels before saving the team handoff.
        b=scale_boxes(b,pic.size,(int(meta['width']),int(meta['height'])))
        write_pred(dest,stem,meta['width'],meta['height'],b,s,elapsed,
                   score_floor=LOW_CONF,note='Timing is diagnostic only; use WP6 for speed comparisons.')
    write_json(marker,{'signature':signature,'complete':True,'environment':environment(device)})
    del model
    return pred_dir,signature


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',default='data')
    ap.add_argument('--weights',default='runs/v8n_pseudo/weights/best.pt');ap.add_argument('--device',default='auto')
    ap.add_argument('--imgsz',type=int,default=None);ap.add_argument('--force',action='store_true')
    a=ap.parse_args();log_setup('run_e2');seed_everything();device=select_device(a.device)
    root=Path(a.data_root).resolve();weights=Path(a.weights).resolve();cfg=locked_config()
    completion=weights.parents[1]/'wp5_complete.json'
    if not completion.exists():raise RuntimeError('Complete WP5 training before evaluation')
    train=json.loads(completion.read_text());imgsz=a.imgsz or train['settings']['imgsz']
    if digest_file(weights)!=train['sha256']:raise ValueError('Weights differ from the recorded completed run')
    pred_dir,signature=cache_predictions(root,weights,device,imgsz,a.force)
    val=read_coco(root/'annotations/val_gt.json')
    val_preds,_=load_preds(pred_dir,val,filt=False)
    conf_path=Path('configs/yolo.yaml')
    lock_key=fingerprint({'prediction_signature':signature,'val_gt':digest_file(root/'annotations/val_gt.json'),'grid':CONF_GRID})
    # Keep the val-selected confidence after reconnecting rather than retuning each time.
    if conf_path.exists() and not a.force:
        import yaml
        lock=yaml.safe_load(conf_path.read_text())
        if lock['lock_key']!=lock_key:raise ValueError('YOLO confidence lock belongs to different inputs. Use --force deliberately.')
        confidence=lock['conf']
    else:
        import yaml
        pick,sweep=choose_confidence(val,val_preds)
        confidence=pick['conf']
        lock={'lock_key':lock_key,'conf':confidence,'selected_on':'val_gt only','val_f1':pick['f1'],
            'imgsz':imgsz,'iou':.7,'max_det':500,'half':False,'weights_sha256':digest_file(weights)}
        conf_path.parent.mkdir(exist_ok=True);conf_path.write_text(yaml.safe_dump(lock,sort_keys=False))
        write_csv('results/wp5/yolo_val_sweep.csv',sweep,['conf','precision','recall','f1'])
    print('[C3] YOLO confidence locked on val:',confidence,flush=True)
    # These thresholded test predictions are the files the downstream task should use.
    operating=root/'preds/yolov8n';operating.mkdir(parents=True,exist_ok=True)
    for r in rows(root,'test'):
        p=read_pred(pred_dir/f"{r['stem']}.json");keep=p['scores']>=confidence
        write_pred(operating/f"{r['stem']}.json",r['stem'],p['width'],p['height'],p['boxes'][keep],p['scores'][keep],p['time_s'],
            conf=confidence,imgsz=imgsz,weights_sha256=digest_file(weights))
    # Test is accessed only after the val confidence has been locked.
    test=read_coco(root/'annotations/test_gt.json')
    low,_=load_preds(pred_dir,test,filt=False)
    op,_=load_preds(operating,test,filt=False)
    model_results={}
    yo=evaluate(test,op);ranked=evaluate(test,low)
    # Report P/R/F1 at the locked confidence, but AP from the low-score ranking.
    model_results['yolov8n']={**yo,'ap50_at_operating_conf':yo['ap50'],'map_at_operating_conf':yo['map'],
        'ap50':ranked['ap50'],'map':ranked['map'],'conf':confidence,'ap_score_floor':LOW_CONF}
    # Reproduce WP4 teacher protocols: .25 tiled, .15 full; AP from its lowest sweep threshold .10.
    # The full-image teacher cutoff (.15) is from WP4 val selection, not a new test choice.
    for name,sources,conf in [('gdino_tiled',None,cfg['pseudo_thr']),('gdino_full',['full'],.15)]:
        op_teacher,_=load_preds(root/'preds/gdino_raw',test,b2_config(cfg,conf),use_sources=sources)
        ap_teacher,_=load_preds(root/'preds/gdino_raw',test,b2_config(cfg,.10),use_sources=sources)
        at_op=evaluate(test,op_teacher);at_low=evaluate(test,ap_teacher)
        model_results[name]={**at_op,'ap50_at_operating_conf':at_op['ap50'],'map_at_operating_conf':at_op['map'],
            'ap50':at_low['ap50'],'map':at_low['map'],'conf':conf,'ap_score_floor':.10}
    result={'exp':'E2','config':{'weights':str(weights),'weights_sha256':digest_file(weights),'imgsz':imgsz,
        'yolo_conf':confidence,'teacher_pseudo_thr':cfg['pseudo_thr'],'teacher_full_conf':.15,'max_det':500,
        'gt_sha256':digest_file(root/'annotations/test_gt.json'),
        'ap_note':'AP uses lower score floors (YOLO .001; teacher .10 per WP4). These finite floors truncate the available rankings. P/R/F1 use each val-chosen operating threshold.'},
        'metrics':{'models':model_results},'device':environment(device),'timestamp':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    write_json('results/E2.json',result)
    table=[{'model':name,**{k:r[k] for k in ('conf','precision','recall','f1','ap50','map','ap_score_floor')}} for name,r in model_results.items()]
    write_csv('results/wp5/e2_comparison.csv',table,list(table[0]))
    lines=['# E2: test detection results','','| Model | Conf | P | R | F1 | AP50 | AP50:95 |','|---|---:|---:|---:|---:|---:|---:|']
    for name,r in model_results.items():
        lines.append(f"| {name} | {r['conf']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['ap50']:.3f} | {r['map']:.3f} |")
    lines+=['',result['config']['ap_note'],'','Teacher values are recomputed with the shared WP4 evaluation code. Speed is measured separately in WP6.']
    Path('results/E2_report.md').write_text('\n'.join(lines)+'\n')
    from src.run_e1 import draw_case
    examples=Path('results/e2_examples');examples.mkdir(exist_ok=True)
    per=sorted(yo['per_image'],key=lambda r:r['f1'])
    for tag,subset in [('worst',per[:3]),('best',per[::-1][:3])]:
        for r in subset:
            stem=r['stem'];b,s=op[stem]
            draw_case(root/'images_1600'/f'{stem}.jpg',test[stem],b,s,examples/f'{tag}_{stem}.jpg',
                      f"{stem} F1={r['f1']:.3f}; green TP / red FP / yellow FN")
    progress('C3 locked YOLO conf on val; evaluated test with WP4 metrics; wrote results/E2.json and examples.')
    print('\n'.join(lines));print('[C3] test predictions for downstream WP9:',operating)

if __name__=='__main__':main()
