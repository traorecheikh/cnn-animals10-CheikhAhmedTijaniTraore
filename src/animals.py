from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts'
RESULTS = ROOT / 'results'
CKPT_DIR = ROOT / 'checkpoints'
DEFAULT_DATA = Path.home() / '.cache/kagglehub/datasets/alessiocorrado99/animals10/versions/2/raw-img'

SEED = 42
IMAGE_SIZE = 224
NUM_CLASSES = 10
ERASE_RANDOM: dict = {'value': 'random'}
ZERO_DIV: dict = {'zero_division': 0}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASS_NAMES_FR = {
    'cane': 'Chien', 'cavallo': 'Cheval', 'elefante': 'Éléphant', 'farfalla': 'Papillon',
    'gallina': 'Poule', 'gatto': 'Chat', 'mucca': 'Vache', 'pecora': 'Mouton',
    'ragno': 'Araignée', 'scoiattolo': 'Écureuil',
}


# reproductibilité
def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


# données
def _rgb_loader(path: str):
    from PIL import Image
    with open(path, 'rb') as f:
        img = Image.open(f)
        # png transparents -> fond blanc
        if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
            img = img.convert('RGBA')
            bg = Image.new('RGB', img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[-1])
            return bg
        return img.convert('RGB')


def train_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.35, 1.0),
                                     interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomHorizontalFlip(),
        transforms.TrivialAugmentWide(interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), **ERASE_RANDOM),
    ])


def eval_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(236, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def load_split(data_root: Path):
    base = datasets.ImageFolder(data_root, loader=_rgb_loader)
    rel = {Path(p).relative_to(data_root).as_posix(): i for i, (p, _) in enumerate(base.samples)}
    split = {'train': [], 'val': [], 'test': []}
    with open(ARTIFACTS / 'split.csv', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            idx = rel[row['relative_path']]
            assert base.targets[idx] == int(row['label'])
            split[row['split']].append(idx)
    return base, {k: np.array(sorted(v)) for k, v in split.items()}


def make_loaders(data_root: Path, batch_size: int, num_workers: int = 10,
                 train_subset: float | None = None, seed: int = SEED):
    base, split = load_split(data_root)
    train_full = datasets.ImageFolder(data_root, transform=train_transforms(), loader=_rgb_loader)
    eval_full = datasets.ImageFolder(data_root, transform=eval_transforms(), loader=_rgb_loader)
    assert train_full.samples == eval_full.samples == base.samples
    train_idx = split['train']
    if train_subset:  # sous-ensemble fixe pour la recherche de lr
        rng = np.random.default_rng(seed)
        train_idx = np.sort(rng.choice(train_idx, int(len(train_idx) * train_subset), replace=False))
    g = torch.Generator().manual_seed(seed)

    def loader(ds, bs, train):
        return DataLoader(ds, batch_size=bs, shuffle=train, drop_last=train,
                          generator=g if train else None, num_workers=num_workers, pin_memory=True,
                          worker_init_fn=seed_worker, persistent_workers=num_workers > 0)
    loaders = {
        'train': loader(Subset(train_full, train_idx.tolist()), batch_size, True),
        'val': loader(Subset(eval_full, split['val'].tolist()), batch_size * 2, False),
        'test': loader(Subset(eval_full, split['test'].tolist()), batch_size * 2, False),
    }
    return loaders, base.class_to_idx


# modèles
class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1):
        super().__init__(nn.Conv2d(cin, cout, k, s, k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = ConvBNAct(cin, cout, 3, stride)
        self.conv2 = nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.short = (nn.Identity() if stride == 1 and cin == cout else
                      nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)))
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + self.short(x))


class ScratchCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, widths=(64, 128, 256, 512), drop=0.4, drop2d=0.1):
        super().__init__()
        self.stem = nn.Sequential(ConvBNAct(3, 32, 3, 2), ConvBNAct(32, widths[0], 3, 1),
                                  nn.MaxPool2d(3, 2, 1))  # 224 -> 56
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            layers += [ResBlock(cin, w, 1 if i == 0 else 2), ResBlock(w, w, 1)]
            cin = w
        self.features = nn.Sequential(*layers)
        self.drop2d = nn.Dropout2d(drop2d)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop),
                                  nn.Linear(cin, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01); nn.init.zeros_(m.bias)
        for b in self.features:
            if isinstance(b, ResBlock):
                nn.init.zeros_(cast(nn.BatchNorm2d, b.conv2[1]).weight)

    def forward(self, x):
        return self.head(self.drop2d(self.features(self.stem(x))))


TRANSFER_WEIGHTS = 'ConvNeXt_Tiny_Weights.IMAGENET1K_V1'


def build_transfer(num_classes=NUM_CLASSES, drop=0.3):
    m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    in_f = cast(nn.Linear, m.classifier[2]).in_features
    head = nn.Linear(in_f, num_classes)
    nn.init.trunc_normal_(head.weight, std=0.02)
    nn.init.zeros_(head.bias)
    m.classifier[2] = nn.Sequential(nn.Dropout(drop), head)
    return m


def build_model(family: str):
    return ScratchCNN() if family == 'scratch' else build_transfer()


def param_groups(model, family, lr, wd, backbone_mult):
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = family == 'transfer' and name.startswith('classifier.2')
        is_backbone = family == 'transfer' and not is_head
        no_wd = p.ndim <= 1
        key = (is_backbone, no_wd)
        if key not in groups:
            groups[key] = {'params': [], 'lr': lr * (backbone_mult if is_backbone else 1.0),
                           'weight_decay': 0.0 if no_wd else wd}
        groups[key]['params'].append(p)
    return list(groups.values())


def build_optimizer(model, family, opt, lr, wd, backbone_mult=1.0):
    groups = param_groups(model, family, lr, wd, backbone_mult)
    if opt == 'sgd':
        return torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True)
    if opt == 'adamw':
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999))
    raise ValueError(opt)


def warmup_cosine(optimizer, total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


# métriques
def compute_metrics(y_true, y_pred, loss_sum, n):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(range(NUM_CLASSES)),
                                                  average='macro', **ZERO_DIV)
    return {'loss': loss_sum / n, 'acc': accuracy_score(y_true, y_pred),
            'precision_macro': p, 'recall_macro': r, 'f1_macro': f1}


def evaluate(model, loader, device) -> dict:
    return predict(model, loader, device)[0]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    crit = nn.CrossEntropyLoss(reduction='sum')
    ys, ps, logits_all, loss_sum, n = [], [], [], 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
            out = model(x)
        loss_sum += crit(out.float(), y).item()
        n += y.numel()
        ys.append(y.cpu()); ps.append(out.argmax(1).cpu()); logits_all.append(out.float().cpu())
    y_true, y_pred = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return compute_metrics(y_true, y_pred, loss_sum, n), y_true, y_pred, torch.cat(logits_all)


# entraînement
def train_run(cfg: dict, data_root: Path, tag: str, save: bool = True, log=print):
    seed_everything(cfg.get('seed', SEED))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loaders, class_to_idx = make_loaders(data_root, cfg['batch_size'], cfg.get('num_workers', 10),
                                         cfg.get('train_subset'), cfg.get('seed', SEED))
    model = build_model(cfg['family']).to(device).to(memory_format=torch.channels_last)
    opt = build_optimizer(model, cfg['family'], cfg['optimizer'], cfg['lr'], cfg['weight_decay'],
                          cfg.get('backbone_mult', 1.0))
    steps_per_epoch = len(loaders['train'])
    sched = warmup_cosine(opt, cfg['max_epochs'] * steps_per_epoch,
                          cfg.get('warmup_epochs', 1) * steps_per_epoch)
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda')
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.get('label_smoothing', 0.1))
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    history, best_f1, best_epoch, bad = [], -1.0, 0, 0
    ckpt_path = CKPT_DIR / f'{tag}.pt'
    t_start = time.perf_counter()
    for epoch in range(1, cfg['max_epochs'] + 1):
        model.train()
        t0 = time.perf_counter()
        ys, ps, loss_sum, n = [], [], 0.0, 0
        for x, y in loaders['train']:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
                out = model(x)
                loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.get('clip', 5.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            # loss sans label smoothing pour comparer avec la val
            with torch.no_grad():
                loss_sum += nn.functional.cross_entropy(out.float(), y, reduction='sum').item()
            n += y.numel()
            ys.append(y.detach().cpu()); ps.append(out.argmax(1).detach().cpu())
        tr = compute_metrics(torch.cat(ys).numpy(), torch.cat(ps).numpy(), loss_sum, n)
        train_time = time.perf_counter() - t0
        va = evaluate(model, loaders['val'], device)
        row = {'epoch': epoch, **{f'train_{k}': v for k, v in tr.items()},
               **{f'val_{k}': v for k, v in va.items()},
               'lr': opt.param_groups[0]['lr'], 'epoch_time_s': time.perf_counter() - t0,
               'train_time_s': train_time}
        history.append(row)
        improved = va['f1_macro'] > best_f1
        if improved:
            best_f1, best_epoch, bad = va['f1_macro'], epoch, 0
            if save:
                CKPT_DIR.mkdir(parents=True, exist_ok=True)
                torch.save({'state_dict': model.state_dict(), 'config': cfg, 'epoch': epoch,
                            'val_f1_macro': best_f1, 'val_metrics': va,
                            'class_to_idx': class_to_idx,
                            'model': 'ScratchCNN' if cfg['family'] == 'scratch' else TRANSFER_WEIGHTS,
                            'preprocessing': {'eval': repr(eval_transforms()),
                                              'train': repr(train_transforms())}}, ckpt_path)
        else:
            bad += 1
        log(f'[{tag}] ep {epoch:02d} | train loss {tr["loss"]:.4f} acc {tr["acc"]:.4f} f1 {tr["f1_macro"]:.4f}'
            f' | val loss {va["loss"]:.4f} acc {va["acc"]:.4f} f1 {va["f1_macro"]:.4f}'
            f' | {row["epoch_time_s"]:.0f}s {"*" if improved else ""}')
        if save:
            RESULTS.mkdir(parents=True, exist_ok=True)
            write_csv(RESULTS / f'history_{tag}.csv', history)
        if bad >= cfg['patience']:
            log(f'[{tag}] arrêt anticipé à l\'époque {epoch} (meilleure : {best_epoch})')
            break
    total = time.perf_counter() - t_start
    summary = {'tag': tag, **cfg, 'trainable_params': n_trainable, 'best_epoch': best_epoch,
               'best_val_f1_macro': best_f1, 'epochs_run': len(history), 'train_time_min': total / 60,
               'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}
    return summary, history


def write_csv(path: Path, rows: list[dict]):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def load_checkpoint(path: Path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ck['config']['family'])
    model.load_state_dict(ck['state_dict'])
    return model.to(device).to(memory_format=torch.channels_last).eval(), ck
