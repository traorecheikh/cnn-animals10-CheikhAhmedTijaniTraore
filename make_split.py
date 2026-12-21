# split 70/15/15 stratifié, seed 42
import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from torchvision import datasets
from src.animals import ARTIFACTS, DEFAULT_DATA, SEED

ap = argparse.ArgumentParser(); ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
root = ap.parse_args().data_root
base = datasets.ImageFolder(root)
targets = np.asarray(base.targets); all_idx = np.arange(len(base))
tr, ho = train_test_split(all_idx, test_size=0.30, stratify=targets, random_state=SEED)
va, te = train_test_split(ho, test_size=0.50, stratify=targets[ho], random_state=SEED)
ARTIFACTS.mkdir(exist_ok=True)
with open(ARTIFACTS / 'split.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['relative_path', 'label', 'class_name', 'split'])
    for name, idx in (('train', tr), ('val', va), ('test', te)):
        for i in idx:
            p, l = base.samples[int(i)]
            w.writerow([Path(p).relative_to(root).as_posix(), l, base.classes[l], name])
json.dump(base.class_to_idx, open(ARTIFACTS / 'class_to_idx.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print({k: len(v) for k, v in (('train', tr), ('val', va), ('test', te))})
