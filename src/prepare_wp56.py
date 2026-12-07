"""Copy upstream inputs into a separate workspace. Never write to the shared source folder."""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

from src.wp56_utils import digest_file, fingerprint, write_json


# I flatten the JSON paths when copying; the stems are the keys used downstream.
def unpack_json_zip(src,dest,allowed=None):
    src,dest=Path(src),Path(dest)
    marker=dest.parent/(dest.name+'_input_signature.json')
    signature=digest_file(src)
    with zipfile.ZipFile(src) as z:
        items=[n for n in z.namelist() if n.endswith('.json') and '__MACOSX' not in n]
        if allowed is not None:items=[n for n in items if Path(n).name in allowed]
        names=[Path(n).name for n in items]
        if len(set(names))!=len(names) or not names:raise ValueError(f'Invalid or duplicate JSON filenames in {src.name}')
        reuse=marker.exists() and json.loads(marker.read_text()).get('signature')==signature
        if reuse and all((dest/name).exists() for name in names):return
        dest.mkdir(parents=True,exist_ok=True)
        for name in items:(dest/Path(name).name).write_bytes(z.read(name))
    write_json(marker,{'signature':signature,'files':names})


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--shared-root',required=True);ap.add_argument('--data-root',default='data')
    a=ap.parse_args();shared=Path(a.shared_root).resolve();root=Path(a.data_root).resolve()
    if not shared.is_dir():
        raise FileNotFoundError('Shared root not found. Add the shared project folder as a shortcut in My Drive, then set SHARED_ROOT to that shortcut path.')
    if root==shared or shared in root.parents:raise ValueError('Use a separate local data-root, not a directory inside the shared source folder')
    # Read the completed upstream outputs instead of regenerating the split or labels.
    source_meta=shared/'WP0-2/meta.csv';source_preds=shared/'WP0-2/gdino_raw.zip';source_gt=shared/'WP4/annotations_gt.zip'
    for p in (source_meta,source_preds,source_gt):
        if not p.is_file():raise FileNotFoundError(f'Missing upstream input: {p}')
    # Everything below is written to my workspace, not to the shared input folder.
    root.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source_meta,root/'meta.csv')
    unpack_json_zip(source_preds,root/'preds/gdino_raw')
    unpack_json_zip(source_gt,root/'annotations',{'val_gt.json','test_gt.json'})
    import csv
    with open(root/'meta.csv',newline='') as f:metadata=list(csv.DictReader(f))
    # Use meta.csv as the image list so filenames stay aligned across tasks.
    wanted={r['stem']:r['file'] for r in metadata}
    raw=root/'raw';raw.mkdir(exist_ok=True)
    # Prefer the original standardized JPEG archive; do not use the older HEIC data ZIP.
    archives=sorted((shared/'Data').glob('standardized_images-*.zip'))
    if len(archives)>1:raise ValueError('Multiple standardized-image archives found. Keep the intended archive in Data or use the image folder.')
    if archives:
        source=archives[0]
        local=root/'standardized_images_input.zip'
        signature=fingerprint({'size':source.stat().st_size,'mtime':source.stat().st_mtime_ns,'name':source.name})
        marker=root/'original_image_source.json'
        reuse=marker.exists() and json.loads(marker.read_text()).get('signature')==signature
        # Copy the archive once to avoid repeatedly reading many small files over Drive.
        if not reuse or not local.exists() or local.stat().st_size!=source.stat().st_size:
            print('[inputs] copying standardized image ZIP from Drive; this may take a few minutes',flush=True)
            tmp=local.with_suffix('.zip.tmp');shutil.copyfile(source,tmp);tmp.replace(local)
        with zipfile.ZipFile(local) as z:
            matches={}
            for n in z.namelist():
                p=Path(n)
                if p.suffix.lower() not in ('.jpg','.jpeg') or '__MACOSX' in p.parts or p.name.startswith('.'):
                    continue
                stem=p.stem.lower()
                if stem not in wanted:continue
                if stem in matches:raise ValueError(f'Duplicate raw image stem: {stem}')
                matches[stem]=n
            missing=set(wanted)-set(matches)
            if missing:raise ValueError(f'Original images missing: {sorted(missing)[:8]}')
            for stem,n in matches.items():
                dest=raw/Path(wanted[stem]).name
                if not reuse or not dest.exists():dest.write_bytes(z.read(n))
        write_json(marker,{'signature':signature,'images':len(matches)})
    else:
        folder=shared/'Data/standardized_images'
        files={}
        for p in folder.rglob('*'):
            if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg'):
                stem=p.stem.lower()
                if stem in files:raise ValueError(f'Duplicate raw image: {stem}')
                files[stem]=p
        missing=set(wanted)-set(files)
        if missing:raise ValueError(f'Original JPEGs missing: {sorted(missing)[:8]}')
        for stem,name in wanted.items():
            dest=raw/Path(name).name
            if not dest.exists():shutil.copy2(files[stem],dest)
    print('[inputs] source data copied; shared files unchanged. Run src.prepare_images, then src.build_yolo_dataset.',flush=True)

if __name__=='__main__':main()
