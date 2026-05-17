# Dashboard

RAG 系统可视化面板，前端展示 ingestion 的 chunk 结果和 query 的检索/回答记录。

## 启动方式

```bash
conda activate cook-rag-1
python dashboard/app.py
```

启动后访问：**http://127.0.0.1:9527**

## 目录结构

```
dashboard/
├── app.py                  # Flask 后端 + API 端点
├── templates/
│   └── index.html          # 单页面可视化前端
└── README.md
```

## 功能说明

### Tab 1 — Chunks Overview（摄入数据可视化）

- **统计卡片**：文件数、总 chunk 数、平均每文件 chunk 数
- **柱状图**：各文件的 chunk 数量对比，点击柱子可切换查看对应文件的 chunk 列表
- **Chunk 列表**：分页展示，支持按内容/摘要/关键词搜索
- **详情弹窗**：点击 chunk ID 查看完整内容、元数据、LLM 增强结果（摘要、关键词、上下文）

数据来源：`ingestion/data/chunks/*.jsonl`

### Tab 2 — Query Records（查询记录展示）

- **统计卡片**：总查询数、平均召回 chunk 数、精排/回答启用比例
- **Query 列表**：每个查询显示原始查询、chunk 数、rerank 状态、耗时
- **展开详情**：展示完整链路 —— 改写查询 → 多角度查询 → 检索 chunk（含 RRF 分数和排名） → 精排 chunk（含 rerank 分数） → DeepSeek 生成的最终回答

数据来源：`query/data/*.json`

## API 端点

| 端点 | 说明 |
|------|------|
| `GET /api/chunks/stats` | 各文件 chunk 数量统计 |
| `GET /api/chunks/<doc_id>?q=&page=&per_page=` | 分页 + 搜索查询 chunk 列表 |
| `GET /api/chunks/<doc_id>/<chunk_id>` | 单个 chunk 完整信息 |
| `GET /api/queries` | 所有 query 记录摘要列表 |
| `GET /api/queries/<query_id>` | 完整 query record |
