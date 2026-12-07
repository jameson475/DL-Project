"""Build a local handoff. This script has no Git/GitHub/upload operations."""
import argparse
import importlib.metadata
import json
import zipfile
from pathlib import Path

from src.wp56_utils import digest_file,write_json

PATCH_FILES=[
    'src/wp56_utils.py','src/prepare_wp56.py','src/build_yolo_dataset.py','src/train_yolo.py',
    'src/run_e2.py','src/benchmark_speed.py','src/package_wp56.py','tests/test_wp56.py',
    'requirements_wp56.txt','README_WP56.md','GITHUB_UPLOAD.md','WP56_FILES.json']


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',default='data')
    ap.add_argument('--weights',default='runs/v8n_pseudo/weights/best.pt');ap.add_argument('--out',default='deliverables/wp56_handoff.zip')
    a=ap.parse_args()
    # Check that the model, GT and confidence match before combining the results.
    e2=json.loads(Path('results/E2.json').read_text());speed=json.loads(Path('results/E2_speed.json').read_text())
    if digest_file(a.weights)!=e2['config']['weights_sha256']:raise ValueError('Packaging a different model from the evaluated one')
    root=Path(a.data_root)
    if digest_file(root/'annotations/test_gt.json')!=e2['config']['gt_sha256']:raise ValueError('GT changed after E2')
    if speed['config']['weights_sha256']!=e2['config']['weights_sha256'] or speed['config']['gt_sha256']!=e2['config']['gt_sha256'] or speed['metrics']['yolov8n']['conf']!=e2['config']['yolo_conf']:
        raise ValueError('WP6 does not match the current E2 model/GT/confidence; rerun the benchmark')
    if set(speed['metrics'])!={'gdino_full','gdino_tiled','yolov8n'}:raise ValueError('Complete all three WP6 measurements first')
    versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
    write_json('results/wp56_package_versions.json',versions)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    # This only creates a local ZIP. It does not call git or upload anything.
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for name in PATCH_FILES:
            p=Path(name)
            if p.is_file():z.write(p,'github_upload/'+name)
        # Only small numerical results and plots are placed in the manual GitHub upload directory.
        for p in [Path('configs/yolo.yaml'),Path('results/E2.json'),Path('results/E2_speed.json'),
                  Path('results/E2_report.md'),Path('results/e2_speed_vs_map.png'),Path('results/wp56_package_versions.json')]:
            if p.is_file():z.write(p,'github_upload/'+str(p))
        for p in Path('results/wp5').glob('*.csv'):z.write(p,'github_upload/'+str(p))
        # Keep weights and prediction files separate from the small GitHub-ready files.
        for p in (root/'preds/yolov8n').glob('*.json'):z.write(p,'drive_artifacts/preds/yolov8n/'+p.name)
        z.write(a.weights,'drive_artifacts/runs/v8n_pseudo/weights/best.pt')
        for p in Path('results/e2_examples').glob('*.jpg'):z.write(p,'drive_artifacts/e2_examples/'+p.name)
        for name in ['args.yaml','results.csv','wp5_run.json','wp5_complete.json']:
            p=Path(a.weights).parents[1]/name
            if p.exists():z.write(p,'drive_artifacts/runs/v8n_pseudo/'+name)
    print('[handoff]',out.resolve())
    print('github_upload/: files for your manual review/upload; no automatic Git operations.')
    print('drive_artifacts/: weights, predictions and example photos for the group Drive.')

if __name__=='__main__':main()
