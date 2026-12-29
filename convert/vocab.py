"""从任意 Hy-MT3-7B 的 GGUF 里取出只含词表的小文件：python vocab.py 模型.gguf vocab.gguf"""
import sys, gguf
r=gguf.GGUFReader(sys.argv[1]); w=gguf.GGUFWriter(sys.argv[2],r.fields['general.architecture'].contents())
for k,f in r.fields.items():
    if k.startswith('GGUF.') or k=='general.architecture': continue
    t=f.types[0]; w.add_key_value(k,f.contents(),t,f.types[-1] if t==gguf.GGUFValueType.ARRAY else None)
w.write_header_to_file(); w.write_kv_data_to_file(); w.close()
