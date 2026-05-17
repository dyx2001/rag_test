# Ingestion Pipeline

RAG 数据摄入管线：PDF → Markdown → Chunks → LLM 增强 → Embedding（BM25 + ChromaDB）

## 目录结构

```
ingestion/
├── main.py                        # CLI 入口
├── config/
│   ├── config.yaml                # 配置文件（API key、模型参数等）
│   └── config_loader.py           # 配置加载器
├── loader/                        # PDF → Markdown（可插拔 Loader）
│   ├── base_loader.py             #   抽象基类
│   ├── marker_loader.py           #   Marker-pdf 实现
│   └── loader_factory.py          #   Loader 工厂 + 注册表
├── chunk/                         # Markdown → Chunks（两阶段切分）
│   ├── schema.py                  #   Chunk 数据结构
│   ├── chunker.py                 #   切分编排器
│   ├── markdown_splitter.py       #   阶段1：按标题 + 段落结构切分
│   ├── sliding_window.py          #   阶段2：滑动窗口切分
│   └── chunk_id.py                #   SHA256 稳定 ID 生成
├── transform/                     # Chunk 增强（LLM）
│   ├── base_transformer.py        #   抽象基类
│   ├── deepseek_transformer.py   #   DeepSeek 实现
│   ├── transform_pipeline.py      #   增强编排器 + 工厂
│   ├── prompt_templates.py        #   Prompt 模板
│   ├── cache.py                   #   增强结果缓存
│   └── rate_limiter.py            #   并发控制
├── embedding/                     # 向量化
│   ├── embedder.py                #   抽象基类
│   ├── ali_embedder.py            #   阿里云 text-embedding-v4
│   └── embedding_pipeline.py      #   向量化编排器
├── index/                         # BM25 倒排索引
│   ├── bm25.py                    #   BM25 公式实现
│   └── bm25_storage.py            #   pickle 持久化
├── vectordb/                      # 向量数据库
│   └── chroma_store.py            #   ChromaDB 封装（含 hybrid search）
├── pipeline/                      # 流水线
│   ├── pdf_to_md.py               #   PDF → Markdown
│   └── ingestion_pipeline.py      #   PDF → Markdown → Chunks
├── utils/                         # 工具
│   ├── logger.py
│   └── text_utils.py
└── data/                          # 数据（运行时生成）
    ├── markdown_file/             #   中间 Markdown 文件
    ├── chunks/                    #   输出的 chunk JSONL 文件
    ├── transform_cache/           #   LLM 增强缓存
    ├── embedding_cache/           #   向量化缓存
    ├── bm25_index.pkl             #   BM25 索引文件
    └── chroma/                    #   ChromaDB 持久化目录
```

## 运行命令

**所有命令需在 `ingestion/` 目录下执行：**

```bash
cd ingestion
conda activate cook-rag-1
```

### 1. 完整管线（PDF → Chunks → Embedding）

```bash
python main.py \
    --input data/pdf_file/ \
    --chunks_dir data/chunks \
    --enhance \
    --embed \
    --config config/config.yaml
```

### 2. 仅 PDF → Markdown（不做切分）

```bash
python main.py --input data/pdf_file/test1.pdf --no-chunk
```

### 3. 从已有 JSONL 直接执行向量化（跳过前面所有步骤）

```bash
python main.py \
    --from_jsonl data/chunks/LiChaoYue_P2PCDN.jsonl \
    --config config/config.yaml \
    --embed
```

### 4. 仅切分 + 增强（不做向量化）

```bash
python main.py \
    --input data/pdf_file/ \
    --chunks_dir data/chunks \
    --enhance \
    --config config/config.yaml
```

### 5. 调试模式（详细日志）

```bash
python main.py --input data/pdf_file/test1.pdf --verbose
```

## 配置说明

编辑 `config/config.yaml`：

| 配置项 | 说明 |
|--------|------|
| `deepseek.api_key` | DeepSeek API key（LLM 增强用） |
| `ali.api_key` | 阿里云 API key（向量化用） |
| `ali.model` | embedding 模型，默认 `text-embedding-v4` |
| `embedding.batch_size` | 批量大小，阿里云上限 10 |
| `chroma.persist_dir` | ChromaDB 持久化目录 |
| `bm25.save_path` | BM25 索引保存路径 |
