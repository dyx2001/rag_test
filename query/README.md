# Query Pipeline

RAG 检索与生成管线：Query Rewrite → Multi-Query → Hybrid Retrieval → Rerank → Answer Generation

## 目录结构

```
query/
├── main.py                           # 统一 CLI 入口（E2E 管线）
├── e2e_pipeline.py                   # 端到端编排器
├── llm_client.py                     # DeepSeek 统一客户端（重试 + 并发控制）
├── query_pipeline.py                 # 查询处理编排器
├── data/                             # E2E 管线运行记录
│   └── {query_id}.json
├── rewrite/                          # 查询改写
│   ├── rewriter.py                   #   利用 LLM 将用户查询改写为检索优化形式
│   └── prompt_templates.py           #   改写 Prompt 模板
├── multi_query/                      # 多角���查询生成
│   ├── generator.py                  #   利用 LLM 生成多个不同角度的检索查询
│   └── prompt_templates.py           #   多查询 Prompt 模板
├── retrieval/                        # 混合检索（BM25 + Vector + RRF + 多查询融合）
│   ├── main.py                       #   检索模块独立 CLI 入口
│   ├── retriever_pipeline.py         #   检索编排器
│   ├── bm25_retriever.py             #   BM25 稀疏检索
│   ├── vector_retriever.py           #   阿里云 embedding 稠密检索 + ChromaDB
│   ├── rrf_fusion.py                 #   RRF 融合（单 query 下 BM25 + Vector 合并）
│   └── multi_query_fusion.py         #   多查询融合（frequency boost 加权）
├── rerank/                           # 精排
│   └── reranker.py                   #   阿里云 gte-rerank-v2（HTTP REST API）
├── generate/                         # 回答生成
│   └── generator.py                  #   DeepSeek-chat 基于检索上下文生成最终回答
└── __init__.py
```

## 管线流程

```
用户查询 (query)
  │
  ├─ Step 1: Query Rewrite ─── 将口语化/不完整查询改写为检索友好的精确查询
  │
  ├─ Step 2: Multi-Query ─── 生成多个不同角度的子查询，提升召回覆盖
  │
  ├─ Step 3: Hybrid Retrieval ─── 每个子查询:
  │     ├─ BM25 稀疏检索 (top_k_bm25)
  │     ├─ Vector 稠密检索 (top_k_vector)
  │     └─ RRF 融合 → top_n_per_query
  │   └─ Multi-Query Fusion (frequency boost) → final_top_k
  │
  ├─ Step 4: Rerank ─── gte-rerank-v2 对检索结果进行语义精排
  │
  └─ Step 5: Generate ─── DeepSeek-chat 基于精排上下文生成最终回答
  │
  ▼
记录保存至 query/data/{query_id}.json
```

## 运行命令

**所有命令需在项目根目录（test/）下执行：**

```bash
conda activate cook-rag-1
```

### 1. 完整 E2E 管线（推荐）

```bash
python query/main.py --query "什么是P2P CDN"
```

### 2. 自定义参数

```bash
# 调整多查询数量、精排保留数
python query/main.py --query "P2P CDN如何优化视频传输效率" \
    --num-queries 3 \
    --rerank-top-k 5

# 调整检索参数
python query/main.py --query "深度学习" \
    --top-k-bm25 15 \
    --top-k-vector 15 \
    --final-top-k 10
```

### 3. 跳过部分阶段

```bash
# 仅查询处理（不检索、不精排、不生成回答）
python query/main.py --query "RAG检索" --no-retrieval

# 跳过查询改写
python query/main.py --query "P2P CDN" --no-rewrite

# 跳过精排
python query/main.py --query "P2P CDN" --no-rerank

# 跳过回答生成
python query/main.py --query "P2P CDN" --no-generate
```

### 4. 仅运行混合检索

```bash
# 单个查询
python query/retrieval/main.py --query "P2P CDN定义"

# 多个查询
python query/retrieval/main.py \
    --queries "P2P CDN定义" "P2P CDN工作原理" "P2P CDN优缺点"
```

### 5. 调试模式

```bash
python query/main.py --query "P2P CDN" --verbose
```

## 配置说明

相关配置在 `ingestion/config/config.yaml` 的 `query`、`retrieval`、`rerank`、`generate` 节点：

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `query.rewrite.enabled` | `true` | 启用查询改写 |
| `query.multi_query.enabled` | `true` | 启用多角度查询生成 |
| `query.multi_query.num_queries` | `4` | 生成的多角度查询数量 |
| `query.max_retries` | `3` | LLM 调用重试次数 |
| `query.timeout` | `30` | LLM 调用超时（秒） |
| `query.max_concurrent` | `5` | LLM 最大并发数 |
| `retrieval.top_k_bm25` | `20` | BM25 单 query 检索数 |
| `retrieval.top_k_vector` | `20` | 向量单 query 检索数 |
| `retrieval.top_n_per_query` | `10` | 单 query RRF 融合后保留数 |
| `retrieval.rrf_k` | `60` | RRF 融合参数 |
| `retrieval.alpha` | `0.3` | 多查询融合 frequency boost 权重 |
| `retrieval.final_top_k` | `10` | 最终返回结果数 |
| `rerank.enabled` | `true` | 启用精排 |
| `rerank.model` | `gte-rerank-v2` | 精排模型 |
| `rerank.top_k` | `5` | 精排后保留结果数 |
| `generate.enabled` | `true` | 启用回答生成 |

## 记录格式

每个查询运行完成后，完整链路记录保存至 `query/data/{query_id}.json`：

```json
{
  "query_id": "20260516_120106_54fc9f29",
  "query": "P2P CDN如何优化视频传输效率",
  "query_rewrite": "P2P CDN（点对点内容分发网络）如何优化视频传输效率",
  "multi_query": ["子查询1", "子查询2", "…"],
  "retrieval_chunks": [{ "chunk_id": "…", "score": 0.365, "content": "…", "metadata": {…} }],
  "rerank_chunks": [{ "chunk_id": "…", "rerank_score": 0.547, "content": "…" }],
  "answer": "基于参考资料的最终回答…",
  "timestamp": "2026-05-16T12:01:06.377077+00:00",
  "elapsed_ms": 10474.5
}
```
