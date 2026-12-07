"""WP5 C2: one YOLOv8n model, whole images, persistent checkpoints."""
import argparse
import json
from pathlib import Path

from src.wp56_utils import digest_file, disable_external_tracking, environment, fingerprint, locked_config, log_setup, progress, seed_everything, select_device, write_json


def main():
    import torch
    disable_external_tracking()
    from ultralytics import YOLO
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-root',default='data');ap.add_argument('--device',default='auto')
    ap.add_argument('--imgsz',type=int,default=None);ap.add_argument('--batch',type=int,default=None)
    ap.add_argument('--epochs',type=int,default=80);ap.add_argument('--patience',type=int,default=20)
    ap.add_argument('--runs',default='runs');ap.add_argument('--name',default='v8n_pseudo')
    a=ap.parse_args();log_setup('train_yolo');locked_config();seed_everything()
    root=Path(a.data_root).resolve();device=select_device(a.device)
    env=environment(device)
    high=str(device).startswith('cuda') and torch.cuda.get_device_properties(device).total_memory/2**30>=7.5
    imgsz=a.imgsz or (1024 if high else 640)
    batch=a.batch if a.batch is not None else (-1 if high else 8 if device=='mps' else 4)
    # The dataset signature lets me check that a resumed run uses the same inputs.
    manifest=json.loads((root/'yolo/wp5_manifest.json').read_text())
    run=Path(a.runs).resolve()/a.name;run.mkdir(parents=True,exist_ok=True)
    settings={'dataset_signature':manifest['signature'],'model':'yolov8n.pt','epochs':a.epochs,
        'patience':a.patience,'imgsz':imgsz,'batch':batch,'seed':42,'close_mosaic':10,
        'max_det':500,'whole_images':True,'optimizer':'auto'}
    signature=fingerprint(settings)
    run_manifest=run/'wp5_run.json';done=run/'wp5_complete.json'
    if run_manifest.exists():
        if json.loads(run_manifest.read_text())['signature']!=signature:
            raise ValueError('Training configuration changed. Choose a new --name; do not overwrite another run.')
    elif (run/'weights/last.pt').exists():
        raise ValueError('Unrecognized existing run. Choose a different --name.')
    write_json(run_manifest,{'signature':signature,'settings':settings,'environment':env})
    best=run/'weights/best.pt';last=run/'weights/last.pt'
    # A completed run should not train again just because this cell was rerun.
    if done.exists() and best.exists():
        print('[C2] completed run found; reusing',best);return
    resume=False
    # last.pt is for resuming; best.pt is the model used for evaluation.
    if last.exists():
        # Only load the checkpoint produced in this verified run directory.
        ck=torch.load(last,map_location='cpu',weights_only=False)
        resume=ck.get('optimizer') is not None and ck.get('epoch',-1)>=0
        if not resume and best.exists():
            print('[C2] checkpoint is already finalized; recording completion without retraining')
            write_json(done,{'signature':signature,'weights':str(best),'sha256':digest_file(best),'settings':settings,'environment':env});return
        if not resume:
            raise RuntimeError('Checkpoint is not resumable and no best.pt exists. Inspect the run before continuing.')
        del ck
    print('[C2] device:',device,'imgsz:',imgsz,'batch:',batch,'resume:',resume,flush=True)
    model=YOLO(str(last) if resume else 'yolov8n.pt')
    # Resume restores the optimizer and epoch instead of starting over from best.pt.
    if resume:
        model.train(resume=True,device=device,data=str(root/'yolo/dataset.yaml'),workers=2)
    else:
        # I use the same seed and only train v8n on whole images.
        # Validation during training uses pseudo-labels, as specified in the plan.
        model.train(data=str(root/'yolo/dataset.yaml'),epochs=a.epochs,patience=a.patience,
            imgsz=imgsz,batch=batch,device=device,seed=42,deterministic=True,workers=2,
            project=str(Path(a.runs).resolve()),name=a.name,exist_ok=True,
            close_mosaic=10,max_det=500,save=True,save_period=5,cache=False,plots=True)
    if not best.exists():raise RuntimeError('Training returned without best.pt')
    write_json(done,{'signature':signature,'weights':str(best),'sha256':digest_file(best),'settings':settings,'environment':env})
    progress(f'C2 completed YOLOv8n: {best}; imgsz={imgsz}; whole-image training.')
    print('[C2] best weights:',best)

if __name__=='__main__':main()
