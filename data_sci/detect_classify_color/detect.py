# Run YOLO over every frame; one CSV row per detection (+ an empty row per frame so zero-count frames survive).
import os, sys, csv, glob, time
from ultralytics import YOLO
root, out, wts = sys.argv[1], sys.argv[2], sys.argv[3]
files = [f'{root}/{l}' for l in open(sys.argv[4]).read().split()] if len(sys.argv) > 4 else sorted(glob.glob(f'{root}/*/*.jpg'))
m = YOLO(wts)
COCO = 'person' in m.names.values()  # ponytail: COCO weights -> filter; finetuned -> keep all classes
KEEP = {0: 'person', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'} if COCO else m.names
IMGSZ = 416 if COCO else m.ckpt['train_args']['imgsz']
t = time.time()
with open(out, 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['file', 'cls', 'conf', 'x1', 'y1', 'x2', 'y2'])
    for i in range(0, len(files), 64):
        batch = files[i:i+64]
        for f, r in zip(batch, m.predict(batch, imgsz=IMGSZ, conf=0.25, device='mps', verbose=False, classes=list(KEEP), stream=True)):
            rel = os.path.relpath(f, root); w.writerow([rel, '', '', '', '', '', ''])
            for c, p, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                w.writerow([rel, KEEP[int(c)], round(p, 3)] + [round(v) for v in b])
        if i % 3200 == 0: print(i, len(files), f'{time.time()-t:.0f}s', flush=True)
