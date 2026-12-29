#!/usr/bin/env python3
"""跑分：首字时间、总时间、每秒字数。只用标准库。

  python3 bench/bench.py                         测本项目（切块并行，和插件的做法一样）
  python3 bench/bench.py --port 8080 --whole     测 llama-server，整段一次请求（最常见的用法）
"""
import argparse, json, re, statistics, threading, time, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--port', type=int, default=18099)
ap.add_argument('--whole', action='store_true', help='整段一次请求，不切块')
ap.add_argument('--runs', type=int, default=3)
ap.add_argument('--show', action='store_true', help='打印译文')
A = ap.parse_args()
PROMPT = '将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n'
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def split(text):   # 与 extension/background.js 相同：按句凑成 200 字符左右的块
    out = []
    for i, line in enumerate(text.split('\n')):
        for j, s in enumerate(re.split(r'(?<=[.!?])\s+(?=[A-Z“"])', line)):
            sep = '\n' if i and not j else ''
            if out and len(out[-1]) + len(s) < 200:
                out[-1] += (sep or ' ') + s
            else:
                out.append(sep + s)
    return out


def stream(text, on_text):
    body = dict(messages=[dict(role='user', content=PROMPT + text.strip())], stream=True, max_tokens=2048,
                temperature=0.7, top_p=0.6, top_k=20, repeat_penalty=1.05, seed=1, cache_prompt=False)
    r = urllib.request.Request(f'http://127.0.0.1:{A.port}/v1/chat/completions', json.dumps(body).encode(),
                               {'Content-Type': 'application/json'})
    out = ''
    for line in OPEN.open(r, timeout=300):
        if line.startswith(b'data: {'):
            c = json.loads(line[6:])['choices']
            c = c and c[0]['delta'].get('content')
            if c:
                out += c
                on_text()
    return out


def translate(text):
    parts = [text] if A.whole else split(text)
    out, first, started, todo, lock = [''] * len(parts), [], threading.Event(), list(range(len(parts))), threading.Lock()
    t0 = time.time()

    def got():
        if not first:
            first.append(time.time() - t0)
        started.set()

    def worker(i):
        if i:
            started.wait()   # 第一块先独占，尽快出字
        while True:
            with lock:
                if not todo:
                    return
                k = todo.pop(0)
            out[k] = stream(parts[k], got)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(min(8, len(parts)))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return first[0], time.time() - t0, ''.join(out)


translate('Hello world.')   # 预热
for name, text in json.loads((Path(__file__).parent / 'texts.json').read_text()).items():
    r = [translate(text) for _ in range(A.runs)]
    f, t = (statistics.median(x[i] for x in r) for i in (0, 1))
    print(f'{name}: 首字 {f:.2f} 秒，全部 {t:.2f} 秒，{len(r[0][2]) / t:.0f} 字/秒', flush=True)
    if A.show:
        print('  ' + r[0][2].replace('\n', '\n  '))
