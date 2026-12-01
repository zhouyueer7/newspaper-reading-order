#!/bin/bash
cd /nlp/scr2/zikai/yueerz/224V-OCR-JIT/OCR-JIT-main && { source env.sh >/dev/null 2>&1 || true; }
set -e
Y=/juice2/scr2/nlp/cs224v/yueerz/runs; mkdir -p $Y/vl_cut; ln -sfn $Y/vl_cut runs/vl_cut
for c in 0 1; do mkdir -p $Y/vc_${1:-q9cut}_cv$c; ln -sfn $Y/vc_${1:-q9cut}_cv$c runs/vc_${1:-q9cut}_cv$c; done
LABELS=claude_own .venv/bin/python ../analysis/vl_cut.py build runs/geo_out_x runs/vl_cut
.venv/bin/python -c "
import json,sys; sys.path.insert(0,'../analysis'); import vl_items as VL
it=[json.loads(l) for l in open('runs/vl_cut/items_cv0.jsonl')]
no=[x for x in it if x['gold']=='no'][:3]
for j,x in enumerate(no): VL.render(x['img'],'/juice2/scr2/nlp/cs224v/yueerz/images').save(f'runs/vl_cut/preview_no{j}.jpg')
print(no[0]['user'])"
