"""WP6: same process/device, batch=1, 10 warmups, 50 fixed test images."""
import argparse
import gc
import json
import random
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

from src.common.postprocess import filter_boxes
from src.run_e2 import yolo_predict
from src.wp56_utils import b2_config, digest_file, disable_external_tracking, environment, fingerprint, locked_config, log_setup, progress, rows, seed_everything, select_device, sync, write_json


def measure(fn, stems, warmup=10, synchronize=lambda:None):
    if not stems:raise ValueError('No benchmark images')
    # Warm up each setting before collecting timings; startup is not steady-state inference.
    for i in tqdm(range(warmup),desc='Warmup'):
        fn(stems[i%len(stems)])
        synchronize()
    times=[]
    for stem in tqdm(stems,desc='Timed inference'):
        # The synchronization brackets include the GPU work in the measured wall time.
        synchronize();start=time.perf_counter()
        output=fn(stem)
        synchronize();elapsed=time.perf_counter()-start
        times.append({'stem':stem,'seconds':elapsed,'detections':len(output[0])})
    values=np.array([r['seconds'] for r in times])
    return {'n_images':len(stems),'warmup':warmup,'mean_ms':float(values.mean()*1000),
            'p90_ms':float(np.percentile(values,90)*1000),'median_ms':float(np.median(values)*1000),
            'fps':float(1/values.mean()),'per_image':times}


def cached_hf_weight_bytes(model_id):
    from huggingface_hub import hf_hub_download
    for filename in ('model.safetensors','pytorch_model.bin'):
        try:
            path=Path(hf_hub_download(model_id,filename,local_files_only=True))
            return path.stat().st_size
        except Exception:
            pass
    for filename in ('model.safetensors.index.json','pytorch_model.bin.index.json'):
        try:
            index=Path(hf_hub_download(model_id,filename,local_files_only=True))
            names=set(json.loads(index.read_text())['weight_map'].values())
            return sum(Path(hf_hub_download(model_id,n,local_files_only=True)).stat().st_size for n in names)
        except Exception:
            pass
    return None


def main():
    import torch
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',default='data')
    ap.add_argument('--weights',default='runs/v8n_pseudo/weights/best.pt');ap.add_argument('--device',default='auto')
    ap.add_argument('--n-images',type=int,default=50);ap.add_argument('--warmup',type=int,default=10)
    ap.add_argument('--force',action='store_true')
    a=ap.parse_args();log_setup('benchmark_speed');seed_everything();device=select_device(a.device)
    root=Path(a.data_root).resolve();cfg=locked_config();env=environment(device)
    if a.n_images<1 or a.warmup<1:raise ValueError('Positive sample count and warmup required')
    all_test=sorted(r['stem'] for r in rows(root,'test'))
    if len(all_test)<a.n_images:raise ValueError('Not enough test images for the requested sample')
    # All three settings get exactly the same 50 test images in the same order.
    stems=random.Random(42).sample(all_test,a.n_images)
    e2=json.loads(Path('results/E2.json').read_text())
    if digest_file(a.weights)!=e2['config']['weights_sha256']:
        raise ValueError('Benchmark weights differ from the evaluated model')
    if digest_file(root/'annotations/test_gt.json')!=e2['config']['gt_sha256']:
        raise ValueError('GT changed since E2 evaluation')
    yolo_conf=e2['config']['yolo_conf'];imgsz=e2['config']['imgsz']
    signature=fingerprint({'environment':env,'weights':digest_file(a.weights),'cfg':cfg,
        'yolo_conf':yolo_conf,'imgsz':imgsz,'sample':stems,'warmup':a.warmup,'protocol':2,
        'gt_sha256':e2['config']['gt_sha256'],
        'files':{s:digest_file(root/'images'/f'{s}.jpg') for s in stems},
        'code':{str(p):digest_file(p) for p in [Path(__file__),Path('src/gdino_infer.py'),Path('src/run_e2.py')]}})
    out=Path('results/E2_speed.json')
    if out.exists() and not a.force:
        old=json.loads(out.read_text())
        if old['config']['signature']==signature:
            print('[WP6] complete matching benchmark already exists; use --force to repeat');return
        raise ValueError('A different benchmark already exists. Use --force to rerun all three models in this session.')
    measurements={}
    def read_original(stem):
        with Image.open(root/'images'/f'{stem}.jpg') as im:return im.convert('RGB')
    # Both teacher settings share one FP32 model; setup and downloads are outside timing.
    from src.gdino_infer import GDino,MODEL,detect_image
    teacher=GDino(device,fp16=False)
    gdino_parameters=sum(p.numel() for p in teacher.model.parameters())
    gdino_file_bytes=cached_hf_weight_bytes(MODEL)
    # batch=1 also applies to tile forwards. Tiled means 3x3 tiles plus one full image.
    for name,nx,ny,threshold in [('gdino_full',1,1,.15),('gdino_tiled',3,3,cfg['pseudo_thr'])]:
        settings=SimpleNamespace(no_full=False,prompt=cfg['prompt'],raw_thr=cfg['raw_thr'],overlap=cfg['overlap'],batch=1)
        def infer(stem):
            # Loading and decoding are inside the timer for an end-to-end pipeline measurement.
            im=read_original(stem)
            b,s,_,sources,_,_=detect_image(teacher,im,settings,nx,ny)
            b,s,_=filter_boxes(b,s,im.width,im.height,b2_config(cfg,threshold),sources=sources)
            return b,s
        print('[WP6]',name,device,env['hardware'],flush=True)
        measurements[name]={**measure(infer,stems,a.warmup,lambda:sync(device)),
            'parameters':gdino_parameters,'weight_file_bytes':gdino_file_bytes,'conf':threshold,
            'precision':'FP32','batch':1,'tile_forward_batch':1,
            'input':'original image; processor resizing; 3x3 tiles + full for tiled setting'}
        write_json('results/wp6/partial_current_session.json',{'environment':env,'models':measurements,'complete':False})
    del teacher
    gc.collect()
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    elif device=='mps':torch.mps.empty_cache()
    disable_external_tracking()
    from ultralytics import YOLO
    student=YOLO(str(a.weights))
    params=sum(p.numel() for p in student.model.parameters())
    # YOLO follows the project's 1600px pipeline; GDINO follows its original-image pipeline.
    # I record this difference so the latency comparison is interpretable.
    def infer_yolo(stem):
        im=read_original(stem)
        small=im
        if max(im.size)>1600:
            ratio=1600/max(im.size)
            small=im.resize((round(im.width*ratio),round(im.height*ratio)),Image.Resampling.LANCZOS)
        b,s=yolo_predict(student,small,device,imgsz,yolo_conf)
        # Include original-coordinate conversion in the timed path, as in the project handoff.
        from src.wp56_utils import scale_boxes
        return scale_boxes(b,small.size,im.size),s
    print('[WP6] yolov8n',device,env['hardware'],flush=True)
    measurements['yolov8n']={**measure(infer_yolo,stems,a.warmup,lambda:sync(device)),
        'parameters':params,'weight_file_bytes':Path(a.weights).stat().st_size,'conf':yolo_conf,
        'precision':'FP32','batch':1,'input':f'original image -> long side 1600 -> YOLO imgsz {imgsz}'}
    result={'exp':'E2_speed','config':{'signature':signature,'session_id':uuid.uuid4().hex,'seed':42,
        'weights_sha256':e2['config']['weights_sha256'],'gt_sha256':e2['config']['gt_sha256'],
        'test_stems':stems,'n_images':a.n_images,'warmup':a.warmup,'batch':1,'precision':'FP32',
        'timing_scope':'JPEG decode, RGB conversion, resize/tile, preprocessing, model, CPU transfer, postprocessing and coordinate conversion; excludes model loading and downloads',
        'note':'Each setting uses its project-specific resolution pipeline; GPU is synchronized before and after each sample.'},
        'metrics':measurements,'device':env,'timestamp':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    write_json(out,result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.5))
    for name,col in [('gdino_full','#2c7bb6'),('gdino_tiled','#d7191c'),('yolov8n','#2e8b57')]:
        # Accuracy comes from E2; latency comes only from this new benchmark session.
        x=measurements[name]['mean_ms'];y=e2['metrics']['models'][name]['ap50']
        ax.scatter(x,y,color=col,s=65);ax.annotate(name,(x,y),xytext=(7,7),textcoords='offset points',fontsize=9)
    ax.set_xscale('log');ax.set_xlabel('Mean latency (ms/image, log scale)');ax.set_ylabel('Test AP50')
    ax.set_ylim(0,1);ax.grid(alpha=.25);ax.set_title('Detection accuracy vs latency')
    fig.tight_layout();fig.savefig('results/e2_speed_vs_map.png',dpi=200);plt.close(fig)
    print('\nModel                mean ms    p90 ms    parameters    weight MB')
    for name,r in measurements.items():
        mb=f"{r['weight_file_bytes']/1e6:.1f}" if r['weight_file_bytes'] else 'unavailable'
        print(f"{name:20s} {r['mean_ms']:9.1f} {r['p90_ms']:9.1f} {r['parameters']:12,d} {mb:>10}")
    progress(f'WP6 completed all 3 models in one {env["hardware"]} session, n={a.n_images}, warmup={a.warmup}; wrote results/E2_speed.json.')

if __name__=='__main__':main()
