"""WP5/6 regression tests: split leakage, coordinate conversion, thresholds and timing."""
import csv
import json
import sys
import zipfile
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.build_yolo_dataset import build,normalized_labels
from src.benchmark_speed import measure
from src.eval_det import evaluate
from src.run_e2 import choose_confidence,threshold_predictions
from src.wp56_utils import scale_boxes,write_json


@pytest.fixture
def fixture_data(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    root=tmp_path/'data';root.mkdir()
    meta=[]
    for stem,split,keep in [('a','train','1'),('b','val','1'),('c','test','1'),('d','ood','0')]:
        meta.append({'stem':stem,'file':stem+'.JPG','width':400,'height':200,'split':split,'keep':keep})
        for folder,size in [('images',(400,200)),('images_1600',(200,100))]:
            (root/folder).mkdir(exist_ok=True);Image.new('RGB',size,'white').save(root/folder/(stem+'.jpg'))
        write_json(root/'preds/gdino_raw'/f'{stem}.json',{'stem':stem,'width':400,'height':200,
            'boxes':[[40,20,120,80],[200,20,240,60]],'scores':[.8,.24],
            'source':['full','tile'],'time_s':.1})
    with (root/'meta.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=meta[0].keys());writer.writeheader();writer.writerows(meta)
    for stem,split in [('b','val'),('c','test')]:
        write_json(root/'annotations'/f'{split}_gt.json',{'images':[{'id':1,'file_name':stem+'.jpg','width':400,'height':200}],
            'annotations':[{'id':1,'image_id':1,'category_id':1,'bbox':[40,20,80,60]}],
            'categories':[{'id':1,'name':'product'}]})
    config=tmp_path/'gdino.yaml';config.write_text(yaml.safe_dump({'pseudo_thr':.25,'max_area_frac':.30,'contain_thr':.85,'nms_iou':.5}))
    return root,config


def test_coordinate_roundtrip():
    original=np.array([[40,20,120,80]],np.float32)
    small=scale_boxes(original,(400,200),(200,100))
    np.testing.assert_allclose(normalized_labels(small,200,100),[[.2,.25,.2,.3]])
    np.testing.assert_allclose(scale_boxes(small,(200,100),(400,200)),original)


def test_training_data_excludes_test_and_ood(fixture_data):
    root,config=fixture_data;build(root,config)
    assert {p.stem for p in (root/'yolo/images/train').glob('*.jpg')}=={'a'}
    assert {p.stem for p in (root/'yolo/images/val').glob('*.jpg')}=={'b'}
    assert not (root/'yolo/images/test').exists()
    assert 'test' not in yaml.safe_load((root/'yolo/dataset.yaml').read_text())
    lines=(root/'yolo/labels/train/a.txt').read_text().splitlines()
    assert len(lines)==1  # .24 is removed by the locked teacher threshold .25
    np.testing.assert_allclose([float(x) for x in lines[0].split()[1:]],[.2,.25,.2,.3])
    # A lost cached label is regenerated; changed pseudo-label inputs cannot be silently reused.
    (root/'yolo/labels/train/a.txt').unlink();build(root,config)
    assert (root/'yolo/labels/train/a.txt').exists()
    p=root/'preds/gdino_raw/a.json';d=json.loads(p.read_text());d['scores'][0]=.7;write_json(p,d)
    with pytest.raises(ValueError,match='inputs changed'):build(root,config)


def test_val_confidence_selection_rejects_false_positives():
    gt={'v':{'width':400,'height':200,'boxes':np.array([[40,20,120,80]])}}
    preds={'v':(np.array([[40,20,120,80],[200,20,240,60]]),np.array([.8,.4]))}
    pick,_=choose_confidence(gt,preds,[.1,.5,.9])
    assert pick['conf']==.5 and pick['f1']==1


def test_ap_uses_low_score_ranking_not_only_operating_point():
    gt={'v':{'width':400,'height':200,'boxes':np.array([[40,20,120,80],[200,20,240,60]])}}
    preds={'v':(gt['v']['boxes'].copy(),np.array([.9,.1]))}
    full=evaluate(gt,preds);cut=evaluate(gt,threshold_predictions(preds,.5))
    assert full['ap50']>.99 and cut['recall']==.5 and cut['ap50']<.6


def test_warmup_and_sample_accounting():
    calls=[];synchronizations=[]
    def infer(stem):calls.append(stem);return np.zeros((2,4)),np.ones(2)
    sample=['c','b','a'];r=measure(infer,sample,warmup=10,synchronize=lambda:synchronizations.append(1))
    assert len(calls)==13 and calls[-3:]==sample
    assert len(synchronizations)==16
    assert r['n_images']==3 and len(r['per_image'])==3 and r['mean_ms']>=0


def test_split_mismatch_fails_before_dataset_build(fixture_data):
    root,config=fixture_data
    gt=root/'annotations/val_gt.json';d=json.loads(gt.read_text());d['images'][0]['file_name']='c.jpg';write_json(gt,d)
    with pytest.raises(ValueError,match='split or coordinate mismatch'):build(root,config)


def test_prediction_cache_scales_to_original_and_invalidates(fixture_data,monkeypatch,tmp_path):
    import src.run_e2 as e2
    root,_=fixture_data;monkeypatch.chdir(tmp_path)
    weights=tmp_path/'best.pt';weights.write_bytes(b'test fixture, not model weights')
    calls=[]
    class Tensor:
        def __init__(self,a):self.a=np.array(a,dtype=np.float32)
        def detach(self):return self
        def cpu(self):return self
        def numpy(self):return self.a
    class Model:
        def __init__(self,path):pass
        def predict(self,**kwargs):
            calls.append(kwargs)
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=Tensor([[20,10,60,40]]),conf=Tensor([.8])))]
    monkeypatch.setitem(sys.modules,'ultralytics',SimpleNamespace(YOLO=Model))
    monkeypatch.setattr(e2,'sync',lambda d:None);monkeypatch.setattr(e2,'environment',lambda d:{'device':d})
    directory,signature=e2.cache_predictions(root,weights,'cpu',640)
    assert len(calls)==2 and all(c['max_det']==500 and c['conf']==.001 for c in calls)
    p=json.loads((directory/'c.json').read_text());assert p['boxes']==[[40,20,120,80]]
    e2.cache_predictions(root,weights,'cpu',640);assert len(calls)==2
    weights.write_bytes(b'changed test fixture')
    with pytest.raises(ValueError,match='inputs changed'):e2.cache_predictions(root,weights,'cpu',640)


def test_e2_pipeline_with_fixture_predictions(fixture_data,monkeypatch,tmp_path):
    import src.run_e2 as e2
    from src.wp56_utils import digest_file
    root,config=fixture_data;monkeypatch.chdir(tmp_path)
    Path('configs').mkdir();Path('configs/gdino.yaml').write_text(config.read_text())
    weights=Path('runs/v8n_pseudo/weights/best.pt').resolve();weights.parent.mkdir(parents=True);weights.write_bytes(b'fixture')
    write_json(weights.parents[1]/'wp5_complete.json',{'settings':{'imgsz':640},'sha256':digest_file(weights)})
    low=root/'preds/yolov8n_low'
    for stem in ['b','c']:
        write_json(low/f'{stem}.json',{'stem':stem,'width':400,'height':200,'boxes':[[40,20,120,80]],'scores':[.8],'time_s':.1})
    monkeypatch.setattr(e2,'cache_predictions',lambda *a,**k:(low,'fixture_signature'))
    monkeypatch.setattr(e2,'seed_everything',lambda:None)
    monkeypatch.setattr(e2,'select_device',lambda d:'cpu');monkeypatch.setattr(e2,'environment',lambda d:{'device':d})
    monkeypatch.setattr(sys,'argv',['run_e2','--data-root',str(root),'--weights',str(weights)])
    e2.main()
    result=json.loads(Path('results/E2.json').read_text())
    assert result['metrics']['models']['yolov8n']['f1']==1
    assert result['metrics']['models']['yolov8n']['ap50']>.99
    assert (root/'preds/yolov8n/c.json').exists()
    assert not (root/'preds/yolov8n/a.json').exists()
    assert Path('configs/yolo.yaml').exists() and Path('results/E2_report.md').exists()


def test_shared_input_preparation_and_upright_conversion(fixture_data,monkeypatch,tmp_path):
    from src.prepare_wp56 import main as copy_inputs
    from src.prepare_images import main as prepare_images
    from src.wp56_utils import digest_file,validate_inputs
    root,_=fixture_data
    shared=tmp_path/'shared';(shared/'WP0-2').mkdir(parents=True);(shared/'WP4').mkdir();(shared/'Data').mkdir()
    (shared/'WP0-2/meta.csv').write_bytes((root/'meta.csv').read_bytes())
    with zipfile.ZipFile(shared/'WP0-2/gdino_raw.zip','w') as z:
        for p in (root/'preds/gdino_raw').glob('*.json'):z.write(p,'gdino_raw/'+p.name)
    with zipfile.ZipFile(shared/'WP4/annotations_gt.zip','w') as z:
        for p in (root/'annotations').glob('*.json'):z.write(p,'annotations/'+p.name)
    with zipfile.ZipFile(shared/'Data/standardized_images-fixture.zip','w') as z:
        for p in (root/'images').glob('*.jpg'):z.write(p,'standardized_images/'+p.stem+'.JPG')
    before={str(p):digest_file(p) for p in shared.rglob('*') if p.is_file()}
    dest=tmp_path/'prepared'
    monkeypatch.setattr(sys,'argv',['prepare_wp56','--shared-root',str(shared),'--data-root',str(dest)])
    copy_inputs();copy_inputs()  # idempotent copy/extraction
    monkeypatch.setattr(sys,'argv',['prepare_images','--data-root',str(dest)])
    prepare_images()
    assert validate_inputs(dest)=={'train':1,'val':1,'test':1}
    assert before=={str(p):digest_file(p) for p in shared.rglob('*') if p.is_file()}
