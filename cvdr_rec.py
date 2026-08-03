"""CVDR-for-Rec：把「证据依赖奖励」从视频推理迁移到生成式推荐。

## 来源

USYD CS41-1 capstone《Enhanced T-GRPO for Video Temporal Reasoning》提出
Counterfactual Video Dependence Reward (CVDR)：

    不只奖励「答对」，而是奖励「答对且该答案由原视频支撑得更强」
    CVDR = logP(answer | 原视频) − logP(answer | 反事实遮蔽的视频)

## 迁移

    Video-QA:  答案该依赖视频，而不是语言先验
    GenRec:    推荐该依赖用户历史，而不是热度先验

    CVDR_rec = s(y | 该用户历史) − s(y | 破坏后的历史)
    其中 s(y|H) = Σ_l log P(c_l(y) | H)   （三层 SID 的对数概率之和）

实现上用一个成对对比损失（不需要上 RL 就能验证想法）：

    L = CE_next_item(H)  +  λ · [ −log σ( s(y|H) − s(y|H̃) ) ]

H̃ 取同 batch 内 roll 一位的历史（等价于「换成别人的历史」），
所以只多一次前向，几乎零额外成本。

## 为什么这个信号特别值钱

推荐领域的 reward 普遍被曝光偏差污染——因为它依赖点击标签。
而 CVDR 只用模型自己在两个输入下的概率，**不需要任何 outcome 标签**，
因此天然不含曝光偏差。在一个「拿不到干净 reward」的领域里，
这是少数可以离线构造的无偏信号。

## 判据

对 λ ∈ {0, 0.1, 0.3, 1.0} 各训一遍，同时看：
  · 无偏 user_AUC（随机曝光候选集内排序）—— 准确率有没有掉
  · 有效物品数 / Gini            —— 输出是否不再塌向热度先验
  · CVDR margin 本身             —— 模型是否真的更依赖历史了
若存在 λ 使 AUC 不降且有效物品数显著上升，即为真实提升。
"""
import argparse, json, os, sys, time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from blocks import FILES, FB
from genrec_sid import SIDGen
from shortcut_probe import load, cand_score


def concentration(w):
    w = np.asarray(w, float); w = w[w >= 0]; s = w.sum()
    if s <= 0:
        return float("nan"), float("nan")
    p = w / s; x = np.sort(p); n = len(x)
    gini = float((2 * np.arange(1, n + 1) - n - 1).dot(x) / n)
    nz = p[p > 0]
    return gini, float(np.exp(-(nz * np.log(nz)).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pure")
    ap.add_argument("--sid", default="data/sid_pure_c256_l3.npz")
    ap.add_argument("--arch", default="mamba2")
    ap.add_argument("--maxlen", type=int, default=512)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--d_state", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.1, 0.3, 1.0])
    ap.add_argument("--beam_m", type=int, default=12)
    ap.add_argument("--topc", type=int, default=64)
    ap.add_argument("--min_hist", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hist, gt, codes, item_ids, n_code, n_lay = load(a.dataset, a.sid, a.min_hist)
    keys = sorted(hist.keys()); L = a.maxlen
    print(f"[{a.dataset}] 用户 {len(keys):,}  可评测 {len(gt):,}  SID {n_code}x{n_lay}")

    sub, std_f, rnd_f = FILES[a.dataset]
    root = os.path.join(HERE, "data", sub, "data")
    std = pd.concat([pd.read_csv(os.path.join(root, f),
                                 usecols=["video_id"]) for f in std_f], ignore_index=True)
    exp = std.groupby("video_id").size().rename("n_exp")

    key_of = codes[:, 0].astype(np.int64)
    for l in range(1, n_lay):
        key_of = key_of * (n_code + 1) + codes[:, l]
    uniq_key = np.unique(key_of)
    bucket = defaultdict(list)
    pos_of = {k: i for i, k in enumerate(uniq_key)}
    for i, k in enumerate(key_of):
        bucket[pos_of[k]].append(i)
    bucket = {k: np.array(v) for k, v in bucket.items()}

    def make_batch(bs):
        ps = np.zeros((len(bs), L, n_lay), np.int64)
        pt = np.zeros((len(bs), L, n_lay), np.int64)
        last = np.zeros((len(bs), n_lay), np.int64)
        for r, k in enumerate(bs):
            c = hist[k][-(L + 1):]
            s_, t_ = c[:-1], c[1:]
            n = min(len(s_), L)
            ps[r, -n:], pt[r, -n:] = s_[-n:], t_[-n:]
            last[r] = t_[-1]                       # 真实的"下一个物品"，CVDR 的 y
        return (torch.from_numpy(ps).to(dev), torch.from_numpy(pt).to(dev),
                torch.from_numpy(last).to(dev))

    def score_y(model, h, y):
        """s(y|H) = Σ_l log P(c_l(y) | H)，h:(B,d) y:(B,L_sid)"""
        s = 0
        for l in range(n_lay):
            lp = F.log_softmax(model.heads[l](h).float(), -1)
            s = s + lp.gather(1, (y[:, l] - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
        return s

    from sklearn.metrics import roc_auc_score
    results = []
    for lam in a.lambdas:
        torch.manual_seed(a.seed); np.random.seed(a.seed)
        model = SIDGen(n_code, n_lay, a.arch, a.d, 2, L, a.d_state).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        t0 = time.time()
        for ep in range(1, a.epochs + 1):
            model.train(); kk = list(keys); np.random.shuffle(kk); tot = mg = 0
            for i in range(0, len(kk) - a.batch, a.batch):
                s, t, y = make_batch(kk[i:i + a.batch])
                with torch.autocast("cuda", torch.bfloat16, enabled=(a.amp and dev == "cuda")):
                    h_all = model.encode(s)
                    outs = [head(h_all) for head in model.heads]
                    msk = t[:, :, 0] != 0
                    loss = sum(F.cross_entropy(o[msk], t[:, :, l][msk] - 1)
                               for l, o in enumerate(outs)) / n_lay
                    if lam > 0:
                        # H̃ = 同 batch roll 一位（等价于"换成别人的历史"）
                        h_pos = h_all[:, -1]
                        h_neg = model.encode(torch.roll(s, 1, dims=0))[:, -1]
                        margin = score_y(model, h_pos, y) - score_y(model, h_neg, y)
                        loss = loss + lam * (-F.logsigmoid(margin).mean())
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                tot += float(loss.detach()); mg += 1
            if ep % 5 == 0 or ep == a.epochs:
                print(f"  [λ={lam}] epoch {ep}  loss {tot/mg:.4f}", flush=True)

        # 评测：无偏 AUC + CVDR margin + 输出集中度
        model.eval(); aucs = []; margins = []
        eu = sorted(gt.keys())
        with torch.no_grad():
            for i in range(0, len(eu), a.batch):
                bs = eu[i:i + a.batch]
                s, t, y = make_batch(bs)
                h = model.encode(s)[:, -1]
                hn = model.encode(torch.roll(s, 1, dims=0))[:, -1]
                margins.append((score_y(model, h, y) - score_y(model, hn, y)).cpu().numpy())
                for r, u in enumerate(bs):
                    cand, lab = gt[u]
                    sc = cand_score(model, h[r], cand, n_lay, dev).cpu().numpy()
                    aucs.append(roc_auc_score(lab, sc))
            cnt = np.zeros(len(item_ids))
            for i in range(0, len(keys), a.batch):
                bs = keys[i:i + a.batch]
                s, _, _ = make_batch(bs)
                h = model.encode(s)[:, -1]
                tv, ti = [], []
                for l in range(n_lay):
                    v, idx = F.log_softmax(model.heads[l](h).float(), -1).topk(a.beam_m, -1)
                    tv.append(v); ti.append(idx)
                j = (tv[0][:, :, None, None] + tv[1][:, None, :, None]
                     + tv[2][:, None, None, :]).reshape(len(bs), -1)
                sel = j.topk(min(a.topc, j.shape[1]), -1).indices.cpu().numpy()
                m2 = a.beam_m * a.beam_m
                ar = np.arange(len(bs))[:, None]
                c0 = ti[0].cpu().numpy()[ar, sel // m2]
                c1 = ti[1].cpu().numpy()[ar, (sel // a.beam_m) % a.beam_m]
                c2 = ti[2].cpu().numpy()[ar, sel % a.beam_m]
                kk2 = (((c0 + 1) * (n_code + 1) + c1 + 1) * (n_code + 1) + c2 + 1).ravel()
                p = np.searchsorted(uniq_key, kk2)
                ok = (p < len(uniq_key)) & (uniq_key[np.minimum(p, len(uniq_key)-1)] == kk2)
                for pp in p[ok]:
                    b = bucket[pp]; cnt[b] += 1.0 / len(b)

        gini, eff = concentration(cnt)
        rec = {"lambda": lam, "user_AUC": round(float(np.mean(aucs)), 5),
               "cvdr_margin": round(float(np.concatenate(margins).mean()), 4),
               "gini": round(gini, 4), "eff_items": round(eff, 1),
               "train_s": round(time.time() - t0, 1)}
        results.append(rec)
        print(f"  -> {json.dumps(rec, ensure_ascii=False)}\n", flush=True)

    print(f"{'λ':>6}{'user_AUC':>11}{'CVDR margin':>14}{'Gini':>9}{'有效物品':>10}")
    for r in results:
        print(f"{r['lambda']:>6}{r['user_AUC']:>11.5f}{r['cvdr_margin']:>14.4f}"
              f"{r['gini']:>9.4f}{r['eff_items']:>10,.0f}")

    b = results[0]
    cands = [r for r in results[1:] if r["user_AUC"] >= b["user_AUC"] - 0.002]
    print("\n=== 判据 ===")
    if cands:
        best = max(cands, key=lambda r: r["eff_items"])
        dm = best["eff_items"] / b["eff_items"] - 1
        print(f"  λ={best['lambda']}：AUC {best['user_AUC']-b['user_AUC']:+.5f}，"
              f"有效物品数 {dm:+.1%}，CVDR margin {b['cvdr_margin']:.3f} → {best['cvdr_margin']:.3f}")
        print("  -> 真实提升" if dm > 0.10 else "  -> 准确率保住了但多样性没起来")
    else:
        print("  -> 所有 λ>0 都损失了准确率，存在权衡")

    fp = os.path.join(HERE, f"results/cvdr_{a.dataset}.json")
    with open(fp, "w") as f:
        json.dump({"config": vars(a), "results": results}, f, indent=2, ensure_ascii=False)
    print(f"\n已写入 {fp}")


if __name__ == "__main__":
    main()
