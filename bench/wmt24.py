#!/usr/bin/env python3
"""WMT24 英译中全集（997 段）：翻译一遍，再和赛事公开的各系统译文用同一个 COMET 打分。

  git clone --depth 1 https://github.com/wmt-conference/wmt24-news-systems
  python3 bench/wmt24.py translate wmt24-news-systems/txt out.txt
  pip install unbabel-comet 'setuptools<81'
  python  bench/wmt24.py score wmt24-news-systems/txt out.txt [本地 model.ckpt]
"""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

cmd, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
find = lambda name: next(p for p in root.rglob(name) if 'txt-ts' not in p.parts)
read = lambda p: p.read_text(encoding='utf-8').split('\n')[1:998]   # 第 0 行是防训练污染的标记
src = read(find('en-zh.txt'))

if cmd == 'translate':
    P = '将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n'
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def tr(s):
        r = urllib.request.Request('http://127.0.0.1:18099/v1/chat/completions',
                                   json.dumps(dict(messages=[dict(role='user', content=P + s)])).encode(), {'Content-Type': 'application/json'})
        return ' '.join(json.load(op.open(r, timeout=600))['choices'][0]['message']['content'].split())

    t = time.time()
    with ThreadPoolExecutor(8) as ex:
        hyp = []
        for h in ex.map(tr, src):
            hyp.append(h)
            if len(hyp) % 100 == 0:
                print(len(hyp), f'{time.time() - t:.0f}s', flush=True)
    t = time.time() - t
    out.write_text('\n'.join(['CANARY'] + hyp) + '\n', encoding='utf-8')
    print(f'{len(src)} 段 {t:.0f} 秒，{sum(map(len, hyp)) / t:.0f} 字/秒，空译文 {sum(not h for h in hyp)}')
else:
    import torch
    from comet import download_model, load_from_checkpoint
    m = load_from_checkpoint(sys.argv[4] if len(sys.argv) > 4 else download_model('Unbabel/wmt22-comet-da')).eval().to('mps' if torch.backends.mps.is_available() else 'cpu')
    ref = read(find('en-zh.refA.txt'))
    dom = [json.loads(x)['domain'] for x in read(find('en-zh.jsonl'))]
    files = [out] + sorted(p for p in find('GPT-4.txt').parent.glob('*.txt') if not p.name.startswith('en-zh'))
    res = {}
    for f in files:
        hyp = read(f)
        assert len(hyp) == len(src) == len(ref) == len(dom), f
        data = [dict(src=s, mt=h, ref=r) for s, h, r in zip(src, hyp, ref)]
        order = sorted(range(len(data)), key=lambda i: len(data[i]['src']) + len(data[i]['mt']))
        sc = [0.0] * len(data)
        with torch.no_grad():
            for i in range(0, len(order), 16):
                b = order[i:i + 16]
                x = m.prepare_sample([data[j] for j in b], stage='predict')
                x = [{k: v.to(m.device) for k, v in d.items()} for d in (x if isinstance(x, (list, tuple)) else [x])]
                for j, v in zip(b, m(**x[0]).score.view(-1).tolist()):
                    sc[j] = v
        res[f.stem] = dict(all=100 * sum(sc) / len(sc), seg=sc, **{d: 100 * sum(s for s, q in zip(sc, dom) if q == d) / dom.count(d) for d in sorted(set(dom))})
        print(f.stem, {k: round(v, 2) for k, v in res[f.stem].items() if k != 'seg'}, flush=True)
    out.with_suffix('.scores.json').write_text(json.dumps(res))
