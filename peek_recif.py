"""看 RecIF benchmark 的真实样本格式——决定 prompt 该怎么构造。"""
import json
import pandas as pd

df = pd.read_parquet("recif/benchmark_data/video/video_test.parquet")
print(f"行数 {len(df):,}   列 {list(df.columns)}\n")

r = df.iloc[0]
print(f"hist_pid 长度 {len(r['hist_pid'])}   前 10 个: {list(r['hist_pid'][:10])}\n")

msgs = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
for m in msgs:
    c = m["content"]
    txt = c if isinstance(c, str) else "".join(x.get("text", "") for x in c)
    role = m["role"]
    print(f"===== role={role}   长度={len(txt)} =====")
    print(txt[:1800])
    if len(txt) > 1800:
        print(f"  …（省略 {len(txt) - 1800} 字）")
    print()

md = json.loads(r["metadata"]) if isinstance(r["metadata"], str) else r["metadata"]
print("===== metadata =====")
print(json.dumps(md, ensure_ascii=False)[:800])
