"""造校准数据：把几篇英文文章切段，用正在运行的翻译服务译一遍，存成 pairs.json。
python calib.py 文章1.txt 文章2.txt ...   （每篇按空行分段；一共 40–50 段就够）"""
import json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
P = '将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n'
T = []
for f in sys.argv[1:]:
    T += [p for p in (re.sub(r'\s+', ' ', p).strip()[:900] for p in open(f, encoding='utf-8').read().split('\n\n')) if len(p) > 200][:16]
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def q(t):
    r = urllib.request.Request('http://127.0.0.1:18099/v1/chat/completions', json.dumps(dict(messages=[dict(role='user', content=P + t)], max_tokens=900, temperature=0)).encode(), {'Content-Type': 'application/json'})
    return json.load(op.open(r))['choices'][0]['message']['content']
with ThreadPoolExecutor(8) as ex:
    R = list(ex.map(q, T))
json.dump([dict(src=a, prompt=P + a, out=b) for a, b in zip(T, R)], open('pairs.json', 'w'), ensure_ascii=False, indent=0)
print(len(T), '段')
