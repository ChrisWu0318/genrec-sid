# 生成式推荐：自建语义 ID + 无偏评测

在快手 KuaiRand 上做生成式推荐（TIGER / HSTU / OneRec 那条线），两个自选动作：

1. **语义 ID 自己造**——KuaiRand 视频没有文本，走不了 OneRec 的「文本 → Qwen3-Embedding → 残差 K-Means」路线，改用行为共现。
2. **评测用随机曝光做无偏**——扫了几十篇工业论文，评测几乎全在有偏日志上；KuaiRand 的 `is_rand` 提供了现成的出口。

> 判别式 CTR / 因果增量估计那条线在另一个仓库：[mamba-cvr](https://github.com/ChrisWu0318/mamba-cvr)

---

## 主结论：SID 不是优化技巧，是使能技术

KuaiRand-1K = **998 个用户 / 437 万物品 / 1171 万交互 = 每物品 2.7 次观测**。

| 物品表示 | user_AUC | 一轮秒 | 峰值显存 | 参数量 | 训练表现 |
|---|---|---|---|---|---|
| 平铺物品词表 | 0.527 | 20.8 | 2,474 MB | ~11.2 亿 | **第 2 轮即停滞** |
| **SID (3×1024)** | **0.586** | **1.3** | **385 MB** | **~79 万** | 持续上升 |

平铺词表下模型要学 437 万个 embedding、每个只被看到两三次，**学不会**。
换成码本组合表示后立刻可训练，同时快 16 倍、省 6.4 倍显存、参数少三个数量级。

**而且加大频次过滤救不了**——没有甜蜜点：

| freq≥ | 物品数 | 保留交互 | 每用户序列 |
|---|---|---|---|
| 5 | 487,978 | 53.1% | 6,220 |
| 50 | 11,652 | 8.3% | 971 |
| **100** | **2,460** | **3.0%** | **357** |

要让物品可学（每物品 100+ 次观测）就得砍到 2,460 个物品、序列从 8,327 掉到 357。
**长序列和可学词表在这份数据上不可兼得——除非上 SID。**

这是先试平铺（失败）→ 查频次分布（发现无甜蜜点）→ 才反推出来的，不是照抄论文。

---

## 无偏评测

生成式推荐的评测普遍在推荐系统自己产生的日志上算 recall，**测的是"模型多像现在的推荐系统"**。

KuaiRand 的 `is_rand` 标记了一批**均匀随机曝光**的视频。本仓库用它做评测：

```
候选集 = 随机推给该用户的物品（均匀随机 → 无曝光偏差）
标签   = 用户是否点击
任务   = 给定历史，把点击的排到前面
指标   = user_AUC / NDCG@k / Recall@k
```

历史一律取自标准日志，时间上早于随机曝光窗口，避免泄漏。

> 早先试过更激进的版本（从 48.8 万全量物品里排出长尾 GT），随机命中率仅 0.0018，
> 测不出任何差异。候选集内排序才是有区分度且仍然无偏的设定。

---

## 方法论发现：指标噪声大于架构差异

三次被 seed 打脸后记下的（详见 commit 历史）：

```
KuaiRand-1K 上 user_AUC 的 seed 间标准差 = ±0.001 ~ 0.005
三个架构的差距                            = 0.001 ~ 0.007
```

**998 个用户、847 个可评测用户的规模下，指标噪声与常见架构改进同量级。**
在这种数据上用 1–2 个 seed 比架构，很可能在比噪声。

踩过的三个具体坑：
1. 单 seed 看到「Mamba-2 长桶反超」→ 补到 3 seed 后方向反转
2. 跨 seed 比较得出「长上下文没用」→ 匹配 seed 后推翻（+2.6%）
3. 现在：seed 方差 0.0045 > 架构间差距 0.002

---

## OneRec 复现（RTX 5090）

`onerec_eval.py` 在官方 RecIF benchmark 上跑 OneRec-1.7B：

```
词表 176,384 = Qwen3 原生约 151k + 3 × 8192 个 SID token
生成 max_new_tokens=3（一个 SID 三层），beam search 出 32 个候选

官方 video 任务 (n=200)
  max_hist    50      200      500
  recall@32  0.0188  0.0241  0.0226
  秒/条        0.2     0.7     1.7
```

50 → 200 三个指标齐涨，**200 之后饱和**且成本再翻 2.4 倍。
注意其历史中位仅 477，`max_hist=500` 已等于不截断——**基准喂不饱长程能力**，
所以「基准上长上下文没收益」不代表线上没有。

另一个实测细节：**必须用约束解码**。不限制词表时模型会漂出 SID 空间吐普通文本
（实测 32 个候选里出现 `<s_a_101><think>工作者`）。这也是 Multi-Decoder OneRec
专门做 Constrained Beam Search 的原因。

---

## 目录

```
blocks.py         Mamba-1 / Mamba-2(SSD) / Transformer 三种骨干（自包含）
build_sid.py      行为版语义 ID：物品-用户共现 → SVD → 残差 K-Means
genrec_sid.py     基于 SID 的生成式推荐，三臂对比
genrec_next.py    平铺词表版（对照组，证明 SID 的必要性）
onerec_eval.py    OneRec-1.7B 在官方 RecIF benchmark 上的复现
freq_diag.py      频次分布诊断（SID 必要性的证据）
peek_recif.py     RecIF 数据格式检视
scripts/          三个扫描：架构×长度、码本×层数、补 seed
results/*.json    全部实验原始结果
```

## 环境

RTX 5090 (sm_120) / torch 2.8.0+cu128 / mamba-ssm 2.3.2 / faiss-cpu

```bash
pip install --no-deps causal_conv1d-*.whl mamba_ssm-*.whl   # 必须 --no-deps
pip install pandas numpy scikit-learn scipy faiss-cpu pyarrow
```

`--no-deps` 不能省：`mamba-ssm` 的 metadata 依赖 `torch`，不加会把 torch 从 2.8
升到 2.13，而 .so 是按 2.8 编译的，报 `undefined symbol`。

数据：[KuaiRand](https://kuairand.com/)（Pure 与 1K），放 `data/`。
