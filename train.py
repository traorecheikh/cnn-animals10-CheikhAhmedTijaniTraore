# python train.py --phase lrsearch | final | all
import argparse, json
from typing import cast
from pathlib import Path
from src.animals import RESULTS, DEFAULT_DATA, train_run, write_csv

COMMON = dict(batch_size=64, max_epochs=60, patience=10, warmup_epochs=1, label_smoothing=0.1,
              num_workers=12, seed=42, clip=5.0)
EXPERIMENTS = {
    'A1': dict(family='scratch', optimizer='sgd', weight_decay=5e-4, lrs=[0.05, 0.1, 0.2]),
    'A2': dict(family='scratch', optimizer='adamw', weight_decay=0.05, lrs=[1e-3, 2e-3, 4e-3]),
    'B1': dict(family='transfer', optimizer='sgd', weight_decay=1e-4, backbone_mult=0.1, lrs=[0.01, 0.03, 0.1]),
    'B2': dict(family='transfer', optimizer='adamw', weight_decay=0.05, backbone_mult=0.1, lrs=[3e-4, 1e-3, 3e-3]),
}
LRS_EPOCHS, LRS_SUBSET = 4, 0.25


def log_to(path):
    def log(msg):
        print(msg, flush=True)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')
    return log


def lrsearch(data_root, log):
    out = RESULTS / 'lr_search.json'
    done = json.loads(out.read_text()) if out.exists() else {}
    for exp, spec in EXPERIMENTS.items():
        for lr in cast(list, spec['lrs']):
            key = f'{exp}_lr{lr:g}'
            if key in done:
                continue
            cfg = {**COMMON, **{k: v for k, v in spec.items() if k != 'lrs'}, 'lr': lr,
                   'max_epochs': LRS_EPOCHS, 'patience': 99, 'train_subset': LRS_SUBSET}
            s, _ = train_run(cfg, data_root, f'lrs_{key}', save=False, log=log)
            done[key] = {'exp': exp, 'lr': lr, 'val_f1_macro': s['best_val_f1_macro'],
                         'minutes': s['train_time_min']}
            out.write_text(json.dumps(done, indent=2))
    return done


def best_lr(exp):
    done = json.loads((RESULTS / 'lr_search.json').read_text())
    cands = [v for v in done.values() if v['exp'] == exp]
    return max(cands, key=lambda v: v['val_f1_macro'])['lr']


def final(data_root, log):
    out = RESULTS / 'experiments.json'
    done = json.loads(out.read_text()) if out.exists() else {}
    for exp, spec in EXPERIMENTS.items():
        if exp in done:
            continue
        cfg = {**COMMON, **{k: v for k, v in spec.items() if k != 'lrs'}, 'lr': best_lr(exp)}
        log(f'=== {exp} : {cfg}')
        s, _ = train_run(cfg, data_root, exp, save=True, log=log)
        done[exp] = s
        out.write_text(json.dumps(done, indent=2))
        write_csv(RESULTS / 'experiments.csv', list(done.values()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['lrsearch', 'final', 'all'], default='all')
    ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    log = log_to(RESULTS / 'train_log.txt')
    if a.phase in ('lrsearch', 'all'):
        lrsearch(a.data_root, log)
    if a.phase in ('final', 'all'):
        final(a.data_root, log)
