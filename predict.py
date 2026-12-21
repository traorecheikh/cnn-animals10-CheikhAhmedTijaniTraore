# python predict.py checkpoints/B1.pt image.jpg
import sys
from pathlib import Path
import torch
from src.animals import CLASS_NAMES_FR, _rgb_loader, eval_transforms, load_checkpoint

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model, ck = load_checkpoint(Path(sys.argv[1]), device)
idx_to_class = {v: k for k, v in ck['class_to_idx'].items()}
tf = eval_transforms()
for p in sys.argv[2:]:
    x = torch.as_tensor(tf(_rgb_loader(p))).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = model(x).float().softmax(1)[0].cpu()
    top = prob.topk(3)
    print(p, '->', ', '.join(f'{CLASS_NAMES_FR[idx_to_class[int(i)]]} {v:.1%}' for v, i in zip(top.values, top.indices)))
