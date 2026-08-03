"""用 OneRec-1.7B 在 RecIF video 任务上跑官方口径的小样本评测。

官方设置（benchmarks/eval_script.sh 里 video 任务那段）：
    --num_beams 32 --num_return_sequences 32   → 生成 32 个候选物品
    max_new_tokens=3                            → 一个 SID 就 3 个 token
    metrics: pass@k / recall@k, k=[1,32]

样本格式（实测）：
    system  你是一位视频推荐系统专家…
    user    <|sid_begin|><s_a_X><s_b_Y><s_c_Z><|sid_end|> × N 个历史物品
    answer  10 个 SID（session-wise，一次预测一段）
"""
import argparse, json, re, time
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SID_RE = re.compile(r"<s_a_\d+><s_b_\d+><s_c_\d+>")


def sids_of(text):
    return SID_RE.findall(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="OneRec-1.7B")
    ap.add_argument("--data", default="recif/benchmark_data/video/video_test.parquet")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--beams", type=int, default=32)
    ap.add_argument("--max_hist", type=int, default=200, help="截断历史物品数，控显存")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    print(f"模型 {sum(p.numel() for p in model.parameters())/1e9:.2f}B  "
          f"beams={a.beams}  样本 {a.n}  历史截断 {a.max_hist}")

    df = pd.read_parquet(a.data).head(a.n)
    hit1 = hit32 = rec32 = 0
    n_hist = []
    t0 = time.time()

    for i in range(len(df)):
        r = df.iloc[i]
        msgs = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
        md = json.loads(r["metadata"]) if isinstance(r["metadata"], str) else r["metadata"]
        gold = set(sids_of(md["answer"]))

        conv = []
        for m in msgs:
            c = m["content"]
            txt = c if isinstance(c, str) else "".join(x.get("text", "") for x in c)
            if m["role"] == "user":                      # 只保留最近 max_hist 个物品
                items = re.findall(r"<\|sid_begin\|>.*?<\|sid_end\|>", txt)
                n_hist.append(len(items))
                txt = "".join(items[-a.max_hist:])
            conv.append({"role": m["role"], "content": txt})

        text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        text += "<|sid_begin|>"
        ids = tok(text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=3, num_beams=a.beams,
                                 num_return_sequences=a.beams, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        cands, seen = [], set()
        for o in out:
            g = tok.decode(o[ids["input_ids"].shape[1]:], skip_special_tokens=False)
            s = sids_of(g)
            if s and s[0] not in seen:
                seen.add(s[0]); cands.append(s[0])

        hit1 += int(bool(cands) and cands[0] in gold)
        inter = len(set(cands) & gold)
        hit32 += int(inter > 0)
        rec32 += inter / max(len(gold), 1)
        if i == 0:
            print(f"\n样例 0: 历史 {n_hist[0]} 个物品 → prompt {ids['input_ids'].shape[1]:,} tokens")
            print(f"  真值 {len(gold)} 个 SID: {list(gold)[:3]} …")
            print(f"  生成 {len(cands)} 个去重候选: {cands[:3]} …")
            print(f"  命中 {inter} 个\n")
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(df)}  pass@1 {hit1/(i+1):.3f}  "
                  f"pass@{a.beams} {hit32/(i+1):.3f}  recall@{a.beams} {rec32/(i+1):.4f}", flush=True)

    n = len(df)
    print(f"\n=== 结果（n={n}，官方口径 num_beams={a.beams}）===")
    print(f"  pass@1        {hit1/n:.4f}")
    print(f"  pass@{a.beams}       {hit32/n:.4f}")
    print(f"  recall@{a.beams}     {rec32/n:.4f}")
    print(f"  历史长度 中位 {int(pd.Series(n_hist).median())}  均值 {pd.Series(n_hist).mean():.0f}  "
          f"max {max(n_hist)}")
    print(f"  耗时 {time.time()-t0:.0f}s（{(time.time()-t0)/n:.1f}s/条）")


if __name__ == "__main__":
    main()
