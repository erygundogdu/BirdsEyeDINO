"""Build and refresh the confirmed-only satellite reference and automatic YOLO output."""
import os
os.environ.update(OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", HF_HUB_OFFLINE="1")
import argparse
from collections import Counter
from pathlib import Path
import json
from threading import Event

import numpy as np
from PIL import Image
from core.project import Project, atomic_write
from core.workers import Engine
from core.feature_bank import FeatureBank
from core.dataset import read_image


def prepare(source, root):
    settings = dict(source.settings)
    settings.pop("yolo_manifests", None)
    settings.pop("reference_mask", None)
    settings.pop("margin_snapshot", None)
    settings.pop("proposal_export", None)
    settings.update(name="ShipRS + DIOR + Bartin | DINO + Multi-scale CLIP",
                    reference=str(root/"reference.csv"), cpu_only=True, margin_vectors="vectors")
    p = Project(root/"review.yaml",settings)
    if p.config_path.exists():
        raise FileExistsError(p.config_path)
    keys = p.index_images()
    engine = Engine(p)
    bank = FeatureBank.load(source.bank_path)
    engine.bank = bank
    training = set((root/"training.txt").read_text().splitlines())
    feats, classes, sizes = [], [], {}
    stats = Counter()
    for n,k in enumerate(keys):
        if n%500==0:
            print(n, stats)
        path = Path(settings["images"])/k
        with Image.open(path) as im:
            w,h = sizes[k] = im.size
        rows = p.load_labels(k,w,h)
        if len({i.box for i in rows}) != len(rows) or any(i.box is None for i in rows):
            raise ValueError(k)
        group = k.split('/')[0]
        confirmed = [r for r in rows if r.class_id is not None]
        if group.startswith("BARTIN"):
            assert all(r.class_id==1 for r in rows)
        stats[group,'boxes'] += len(rows)
        stats[group,'confirmed'] += len(confirmed)
        if not rows or group.startswith("BARTIN"):
            continue
        cache = source.root/source.settings['margin_vectors']/Path(k).with_suffix('.npz')
        known = {}
        if cache.exists():
            with np.load(cache) as v:
                known = dict(zip(map(tuple,v['boxes']), v['features']))
        missing = [r.box for r in rows if r.box not in known]
        if missing:
            stats[group,'missing'] += len(missing)
            known.update(zip(missing,engine.encode_boxes(k,read_image(path),missing)))
        vec = np.stack([known[r.box] for r in rows])
        assert np.allclose(np.linalg.norm(vec,axis=1),1,atol=.001), k
        dest = root/'vectors'/Path(k).with_suffix('.npz')
        atomic_write(dest,lambda f: np.savez(f,boxes=[r.box for r in rows],features=vec))
        if k in training and confirmed:
            stats[group,'bank'] += len(confirmed)
            features = np.stack([known[r.box] for r in confirmed])
            feats.append(features)
            classes.extend(r.class_id for r in confirmed)
    (root/"sizes.json").write_text(json.dumps(sizes))
    bank = FeatureBank.build(np.concatenate(feats), np.array(classes), [0,1,2])
    bank.save(p.bank_path)
    print('bank',bank.counts,stats)
    print('prepared')


def export(root, source=None):
    import csv
    from core.multiscale import decisions, load_scores
    from core.feature_bank import KNNIndex
    config = root/'review.yaml'
    if source:
        if config.exists():
            raise FileExistsError(config)
        settings = dict(source.settings)
        for k in ('yolo_manifests','reference_mask','margin_snapshot','proposal_export'):
            settings.pop(k,None)
        settings.update(name='ShipRS + DIOR + Bartin | DINO + Multi-scale CLIP',
                        reference=str(root/'reference.csv'),cpu_only=True,margin_vectors='vectors')
        p = Project(config,settings)
        keys = p.index_images()
        engine = Engine(p)
        engine.bank = FeatureBank.load(p.bank_path)
        engine.knn = KNNIndex(FeatureBank.build(engine.bank.features[:0],engine.bank.labels[:0],range(3)),'cpu')
        engine.training_keys = set((root/'training.txt').read_text().splitlines())
        p.proposals = {k:{} for k in keys}
        checkpoint = root/'checkpoint.txt'
        p.settings.update(proposal_export='YOLO/labels', multiscale=True,
                          clip_checkpoint=checkpoint.read_text(encoding='utf8') if checkpoint.exists()
                          else 'openai/clip-vit-base-patch32')
    else:
        p = Project.load(config)
        engine = Engine(p)
        keys,_ = engine.prepare(lambda *_:None, Event())
    sizes = json.loads((root/'sizes.json').read_text())
    cache = load_scores(root)
    engine.clip_scores = cache
    if source:
        for k in keys:
            if k not in engine.training_keys:
                continue
            w,h = sizes[k]
            rows = p.load_labels(k,w,h)
            confirmed = [r for r in rows if r.class_id is not None]
            if not confirmed:
                continue
            with np.load(root/'vectors'/Path(k).with_suffix('.npz')) as f:
                vectors = f['features'][[r.class_id is not None for r in rows]]
            classes = np.array([r.class_id for r in confirmed])
            engine.knn.replace(k,vectors,classes)
        assert engine.knn.size == len(engine.bank.labels)
        print('indexed',engine.knn.size)
    snap = {}
    counts = Counter()
    with (root/'decisions.csv').open('w',newline='') as out:
        report = csv.writer(out)
        report.writerow('image row x1 y1 x2 y2 class_id status flag clip_m clip_civil clip_cargo mix_m mix_civil mix_cargo knn_m knn_civil knn_cargo'.split())
        for n,k in enumerate(keys):
            if n%500==0:
                print(n, 'images processed')
            w,h = sizes[k]
            rows = p.load_labels(k,w,h)
            pending = [r.box for r in rows if r.class_id is None]
            details = {}
            if pending:
                if source:
                    with np.load(root/'vectors'/Path(k).with_suffix('.npz')) as f:
                        vectors = f['features'][[r.class_id is None for r in rows]]
                    scores = np.stack([cache[k][b] for b in pending])
                    p.proposals[k],details = decisions(engine.knn,k,pending,vectors,scores, civil_split=k.startswith("YOLODIOR-R/"))
                else:
                    im,_ = engine.open_image(k)
                    p.proposals[k],details = engine.multiscale_predict(k,im,rows)
            else:
                p.proposals[k] = {}
            snap[k] = [[box,*value] for box,value in p.proposals[k].items()]
            for j,r in enumerate(rows):
                c = r.class_id
                kind = 'confirmed' if c is not None else 'automatic'
                flags,extra = False,[]
                if c is None:
                    c,flags,_ = p.proposals[k][r.box]
                    extra = sum(details[r.box],[])
                counts[k.split('/')[0],kind,c] += 1
                report.writerow([k,j,*r.box,c,kind,flags,*extra])
            if source:
                if p.progress_path(k).exists() or any(r.class_id is not None for r in rows):
                    content = p.save_labels(k,rows,w,h)
                else:
                    p.export_proposals(k,rows,w,h)
                    atomic_write(p.label_path(k), lambda f: f.write(b""))
                    content = b""
                if k in engine.knn.ranges:
                    sl = engine.knn.ranges[k]
                    confirmed = [r for r in rows if r.class_id is not None]
                    engine.learn(k,None,confirmed,content,engine.knn.features[sl].numpy().copy())
            else:
                p.export_proposals(k,rows,w,h)
    atomic_write(root/'proposals.json',lambda f:f.write(json.dumps(snap,separators=(',',':')).encode()))
    p.settings.update(margin_snapshot='proposals.json')
    p.save(p.settings['classes'])
    print(counts)
    print('complete',len(keys),sum(counts.values()))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--prepare',action='store_true')
    args = parser.parse_args()
    source = Project.load(args.source) if args.source else None
    if args.prepare:
        prepare(source,args.root.resolve())
    export(args.root.resolve(),source)
