# RAG System

基于 DeepSeek-chat + Alibaba text-embedding-v4 的端到端 RAG 检索增强生成系统。

## 项目结构

| 目录 | 说明 |
|------|------|
| [ingestion/](ingestion/) | PDF→Chunks→Embedding 数据摄入管线 |
| [query/](query/) | Rewrite→Multi-Query→Retrieval→Rerank→Generate 检索与生成管线 |
| [dashboard/](dashboard/) | Flask 可视化面板（Chunk 查看 + Query 记录展示） |

## 快速开始

```bash
conda create -n cook-rag-1 python=3.12
conda activate cook-rag-1
pip install -r requirements.txt

# 复制并填写 API key
cp ingestion/config/config.yaml.template ingestion/config/config.yaml
# 编辑 config.yaml，填入 DeepSeek 和阿里云 API key

# 摄入数据
cd ingestion && python main.py --input data/pdf_file/ --enhance --embed

# 运行查询
cd .. && python query/main.py --query "你的问题"
```

## 评估

```bash
python query/eval/run_eval.py --synthesize-gt
```
