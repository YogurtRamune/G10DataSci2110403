# Zero-shot CLIP livery classification on bus crops + CLIP image embedding (for re-ID).
import sys, torch, pandas as pd, numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
ROOT = '/Users/fs-mk-mb-022/Downloads/cctv_images/'
d = pd.read_csv(sys.argv[1]); b = d[(d.cls == 'bus') & (d.conf >= .4)].copy()
b = b[(b.x2 - b.x1) * (b.y2 - b.y1) >= 600].reset_index(drop=True)  # ponytail: tiny far-away boxes are unclassifiable at 352px
LAB = {'red_cream': 'a red and cream colored city bus', 'orange': 'an orange city bus',
       'blue_ev': 'a dark blue electric city bus', 'white_blue': 'a white and blue city bus',
       'pink_purple': 'a pink or purple bus', 'green': 'a green bus', 'yellow': 'a yellow bus',
       'coach': 'a large tour coach bus', 'van': 'a passenger van', 'truck': 'a truck', 'other': 'a blurry photo of a road'}
feat = lambda o: o if torch.is_tensor(o) else o.pooler_output  # transformers 5 returns an output object
m = CLIPModel.from_pretrained('openai/clip-vit-large-patch14').to('mps').eval()
p = CLIPProcessor.from_pretrained('openai/clip-vit-large-patch14')
with torch.no_grad():
    t = feat(m.get_text_features(**p(text=list(LAB.values()), return_tensors='pt', padding=True).to('mps')))
    t = (t / t.norm(dim=-1, keepdim=True))
probs, embs = [], []
for i in range(0, len(b), 128):
    ims = [Image.open(ROOT + r.file).convert('RGB').crop((r.x1, r.y1, r.x2, r.y2)) for r in b.iloc[i:i+128].itertuples()]
    with torch.no_grad():
        e = feat(m.get_image_features(**p(images=ims, return_tensors='pt').to('mps'))); e = e / e.norm(dim=-1, keepdim=True)
    probs.append((100 * e @ t.T).softmax(-1).cpu().numpy()); embs.append(e.cpu().numpy().astype(np.float16))
    print(i, len(b), flush=True)
P = np.concatenate(probs); keys = list(LAB)
b['livery'] = [keys[j] for j in P.argmax(1)]; b['lp'] = P.max(1)
b.to_csv(sys.argv[2], index=False); np.save(sys.argv[2].replace('.csv', '_emb.npy'), np.concatenate(embs))
