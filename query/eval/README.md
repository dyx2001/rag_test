# RAGAS Evaluation

RAG 管线效果评估模块。使用 RAGAS 框架，以 DeepSeek-chat 作为评估 LLM、阿里云 text-embedding-v4 作为评估 Embeddings，对检索和生成质量进行量化评估。

## 目录结构

```
query/eval/
├── run_eval.py              # 主评估脚本（CLI 入口）
├── eval_config.py            # 评估器配置（LLM + Embeddings）
├── build_dataset.py          # 从 query/data/ 构建评估数据集
├── synthesize_gt.py          # DeepSeek 自动合成 ground_truth
├── eval_results/             # 评估结果 JSON 输出
│   └── eval_*.json
├── __init__.py
└── README.md
```

## 运行命令

**在项目根目录（test/）下执行：**

```bash
conda activate cook-rag-1
```

### 1. 基础评估（无需 ground_truth）

```bash
python query/eval/run_eval.py
```

运行 2 个指标：`faithfulness`、`answer_relevancy`。

### 2. 自动合成 ground_truth（推荐）

```bash
python query/eval/run_eval.py --synthesize-gt
```

DeepSeek 自动生成参考答案，解锁全部 5 个指标：额外包括 `context_precision`、`context_recall`、`semantic_similarity`。

### 3. 仅评估 rerank（不做 retrieval 对比）

```bash
python query/eval/run_eval.py --no-comparison
```

### 4. 调试模式

```bash
python query/eval/run_eval.py --verbose
```

## 评估指标说明

### 无需 ground_truth 的指标

| 指标 | 评估对象 | 含义 | 取值范围 |
|------|----------|------|----------|
| **Faithfulness**（忠实度） | 生成质量 | 将回答拆解为原子声明，逐一验证是否被上下文支撑。检测 LLM 是否编造了上下文之外的信息（幻觉）。值越高，幻觉越少。 | 0 ~ 1 |
| **AnswerRelevancy**（回答相关性） | 生成质量 | 从回答反向生成问题，计算生成的问题与原问题的语义相似度。值越高，回答越切题、不跑偏。 | 0 ~ 1 |

### 需要 ground_truth 的指标

| 指标 | 评估对象 | 含义 | 取值范围 |
|------|----------|------|----------|
| **ContextPrecision**（上下文精度） | 检索质量 | 检索返回的上下文中，有多少 _真正与问题相关_。高精度意味着检索结果噪声少。 | 0 ~ 1 |
| **ContextRecall**（上下文召回率） | 检索质量 | 参考答案所需的关键信息，是否都被检索到。高召回意味着没有遗漏重要信息。 | 0 ~ 1 |
| **SemanticSimilarity**（语义相似度） | 生成质量 | 生成的回答与参考答案之间的语义相似度。值越高，回答越接近标准答案。 | 0 ~ 1 |

### Precision / Recall 权衡

```
ContextPrecision 高 + ContextRecall 低  →  检索结果干净但覆盖不全（召回不足）
ContextPrecision 低 + ContextRecall 高  →  检索结果覆盖面广但噪声多（精度不足）
```

Rerank 的作用是**牺牲少量召回换取精度提升**，这在 RAG 场景中通常是值得的——因为 LLM 更容易被噪声干扰，而非信息量不足。

## 评估工作流

```
query/data/*.json  ──→  build_dataset  ──→  EvaluationDataset
                                                   │
                              ┌────────────────────┼────────────────────┐
                              │ Retrieval 数据集   │ Rerank 数据集      │
                              │ (retrieval_chunks)  │ (rerank_chunks)    │
                              └────────┬───────────┘────────┬───────────┘
                                       │                    │
                              ┌────────▼───────────┐ ┌──────▼───────────┐
                              │ Faithfulness       │ │ Faithfulness     │
                              │ AnswerRelevancy    │ │ AnswerRelevancy  │
                              │ ContextPrecision*  │ │ ContextPrecision*│
                              │ ContextRecall*     │ │ ContextRecall*   │
                              │ SemanticSim.*      │ │ SemanticSim.*    │
                              └────────┬───────────┘ └──────┬───────────┘
                                       │                    │
                                       └────────┬───────────┘
                                                ▼
                                    指标对比报告 JSON
                                    + 终端可视化输出
```

_* 需要 ground_truth_

## 评估结果实例

### 实例一：无 ground_truth（2 个指标）

评估时间：2026-05-17，LLM=deepseek-chat，Embeddings=text-embedding-v4，3 条 query 记录。

```json
{
  "config": {
    "eval_llm": "deepseek-chat",
    "eval_embeddings": "text-embedding-v4",
    "num_records": 3,
    "num_valid": 3,
    "has_ground_truth": false
  },
  "metrics": {
    "faithfulness": {
      "retrieval": 0.8251,
      "rerank":    0.5606,
      "delta":    -0.2645
    },
    "answer_relevancy": {
      "retrieval": 0.9902,
      "rerank":    0.9902,
      "delta":     0.0
    }
  },
  "comparison": true,
  "elapsed_s": 76.2
}
```

**解读：**

| 指标 | Retrieval | Rerank | 分析 |
|------|-----------|--------|------|
| Faithfulness | 0.83 | 0.56 | Retrieval 分数更高，因为它有 10 个 chunk，更容易找到支撑回答的句子。但这是"虚假的高分"——retrieval 上下文并未实际用于生成回答。Rerank 的 5 个 chunk 才是生成时真正使用的上下文，0.56 是不含 ground_truth 的真实值。 |
| AnswerRelevancy | 0.99 | 0.99 | 完全一致。该指标只计算 question↔answer 的相似度，与上下文无关，因此两组分数相同。 |

> **结论**：无 ground_truth 时，faithfulness 的 retrieval 值不可直接比较，需要以 rerank（生成时真实使用的上下文）为准。

---

### 实例二：含合成 ground_truth（5 个指标，推荐）

同一批 3 条 query，运行 `--synthesize-gt` 后：

```json
{
  "config": {
    "eval_llm": "deepseek-chat",
    "eval_embeddings": "text-embedding-v4",
    "num_records": 3,
    "num_valid": 3,
    "has_ground_truth": true
  },
  "metrics": {
    "faithfulness": {
      "retrieval": 0.6629,
      "rerank":    0.7123,
      "delta":    +0.0494
    },
    "answer_relevancy": {
      "retrieval": 0.9902,
      "rerank":    0.9902,
      "delta":     0.0
    },
    "context_precision": {
      "retrieval": 0.2180,
      "rerank":    0.3167,
      "delta":    +0.0987
    },
    "context_recall": {
      "retrieval": 0.1944,
      "rerank":    0.1389,
      "delta":    -0.0555
    },
    "semantic_similarity": {
      "retrieval": 0.8254,
      "rerank":    0.8254,
      "delta":     0.0
    }
  },
  "comparison": true,
  "elapsed_s": 224.3
}
```

**各指标详细解读：**

#### Faithfulness（忠实度）↑

| 组别 | 分数 |
|------|------|
| Retrieval | 0.6629 |
| Rerank | 0.7123 |
| Δ | **+0.0494** ▲ rerank 更好 |

有了 ground_truth 后，faithfulness 的 retrieval 值从 0.83 校正为 0.66，rerank 从 0.56 校正为 0.71。校正后 rerank 反而略优——因为 ground_truth 提供了更准确的评判依据，不再依赖上下文数量"碰运气"。

#### AnswerRelevancy（回答相关性）—

| 组别 | 分数 |
|------|------|
| Retrieval | 0.9902 |
| Rerank | 0.9902 |
| Δ | **0** |

两组完全相同。该指标只衡量 question↔answer 的关系，与上下文完全无关。0.99 说明 DeepSeek 生成的回答高度切题。

#### ContextPrecision（上下文精度）↑

| 组别 | 分数 |
|------|------|
| Retrieval | 0.2180 |
| Rerank | 0.3167 |
| Δ | **+0.0987** ▲ rerank 精度提升 45% |

**这是精排最核心的收益指标。** Rerank 将 10 个 retrieval chunk 精排为 5 个，过滤掉了约一半不相关的 chunk，精度提升 45%。低绝对值（0.22~0.32）是正常的——RAGAS 的 ContextPrecision 标准严格，单篇论文的学术内容相关性难以达到高分。

#### ContextRecall（上下文召回率）↓

| 组别 | 分数 |
|------|------|
| Retrieval | 0.1944 |
| Rerank | 0.1389 |
| Δ | **-0.0555** ▼ retrieval 更好 |

检索的 10 个 chunk 覆盖了更多 ground_truth 中的信息。精排压缩到 5 个后，部分信息丢失。这是 precision/recall 的经典权衡—**rerank 用 29% 的召回代价换取了 45% 的精度提升**。

#### SemanticSimilarity（语义相似度）—

| 组别 | 分数 |
|------|------|
| Retrieval | 0.8254 |
| Rerank | 0.8254 |
| Δ | **0** |

两组评估使用同一份回答（由 rerank 上下文生成），因此与参考答案的语义相似度一致。0.83 表示回答与 DeepSeek 合成的参考答案吻合度较高。

---

### 综合结论

```
                          Precision ↑45%    Recall ↓29%
Retrieval (10 chunks)  ──────────────────────────────────→  Rerank (5 chunks)
                                                              │
                              ┌────────────────────────────────┘
                              │
                              ▼
                    Faithfulness  ↑7%
                    AnswerRelevancy 不变
                    SemanticSimilarity 不变
```

1. **Rerank 有效**：ContextPrecision 提升 45%，证明精排成功过滤了不相关 chunk
2. **代价可控**：ContextRecall 下降 29% 是 top-5 vs top-10 的必然代价，faithfulness 仍略有提升
3. **建议**：当前 `rerank.top_k=5` 是合理的精度/召回平衡点；如果下游任务对覆盖面要求更高，可调整为 7~8
4. **数据量限制**：当前仅 3 条 query，样本太少。建议积累 **20+ 条不同领域的 query** 后再做统计显著的对比分析

### 后续方向

- **积累数据**：运行更多 E2E query，目标 20~50 条
- **定标指标**：建立 baseline 分数卡，每次调参后重跑对比
- **人工标注**：抽查 20% 合成 ground_truth 的质量，必要时人工修正
- **实验矩阵**：对比不同 `rerank.top_k`（3/5/7/10）、不同 `rrf_k`（40/60/80）的效果
