"""Create the separate all-images review from the combined three-class project."""
import argparse
import os
import json
import time
import shutil
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
import cv2
import numpy as np
from core.project import Project, atomic_write
from core.dataset import read_image
from core.multiscale import MultiClip, views


def extract(src, latest, output, checkpoint, cuda):
    cv2.setNumThreads(1)
    keys = src.index_images()
    if latest:
        latest.index_images()
    output.mkdir(exist_ok=False)
    (output/'progress').mkdir()
    shutil.copyfile(src.root/'reference.csv', output/'reference.csv')
    shutil.copyfile(src.root/'source.json', output/'source.json')
    shutil.copyfile(src.root/'images.txt', output/'images.txt')
    train = set((src.root/'training.txt').read_text().splitlines())
    train.update(k for k in keys if k.startswith('ShipRSImageNet/'))
    (output/'training.txt').write_text(''.join(k+'\n' for k in sorted(train)))
    todo = []
    for k in keys:
        origin = src
        if latest and k.startswith('YOLODIOR-R/') and latest.progress_path(k).exists():
            if not src.progress_path(k).exists() or latest.progress_path(k).stat().st_mtime_ns > src.progress_path(k).stat().st_mtime_ns:
                origin = latest
        state = origin.progress_path(k)
        if state.exists():
            data = json.loads(state.read_text())
            data.pop('drafts', None)
            if k.startswith('BARTIN'):
                for row in data['boxes']:
                    row[1] = 1
            dest = output/state.relative_to(origin.root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(data))
            boxes = [b for b,c in data['boxes'] if c is None]
        else:
            boxes = list(src.proposals[k])
        if boxes:
            todo.append((k, boxes))
    print('images',len(keys),'with drafts',len(todo),'pending boxes',sum(len(b) for _,b in todo))
    (output/"checkpoint.txt").write_text(str(checkpoint), encoding="utf8")
    model = MultiClip(checkpoint, cuda)
    start = time.time()
    count = 0
    for pos in range(0, len(todo), 40):
        inputs, results, owners = [], [], []
        def flush():
            if inputs:
                results.append(model.encode(inputs))
                inputs.clear()
        for k, boxes in todo[pos:pos+40]:
            im = read_image(Path(src.settings['images'])/k)
            for box in boxes:
                owners.append((k,box))
                inputs.extend(views(im,box))
                if len(inputs)>=48:
                    flush()
        flush()
        scores = np.concatenate(results).reshape(-1,3,3)
        assert len(scores)==len(owners) and np.isfinite(scores).all()
        atomic_write(output/'clip'/f'{pos:04}.npz', lambda f: np.savez(f, keys=[k for k,b in owners],
                     boxes=[b for k,b in owners], scores=scores))
        count += len(scores)
        print(pos,count,round(time.time()-start,1),'GPU' if model.gpu is not None else 'CPU')
    print('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--latest',type=Path)
    parser.add_argument('--checkpoint', default='openai/clip-vit-base-patch32')
    parser.add_argument('--cuda',action='store_true')
    args = parser.parse_args()
    extract(Project.load(args.source),Project.load(args.latest) if args.latest else None,
            args.output.resolve(),args.checkpoint,args.cuda)
