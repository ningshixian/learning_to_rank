> **已归档（2027-01）**：本仓已与姊妹仓合并升级为 [embedding-rerank-lab](https://github.com/ningshixian/embedding-rerank-lab)（中文 FAQ/检索最小可复现基准与选型笔记），后续更新都在新仓。本仓历史含上游 vendored 整包/拷贝实现，新仓已全部移除、不迁移副本，归属见新仓 ATTRIBUTION.md。本仓只读留档。
>
> ---

# learning_to_rank

排序学习（Learning to Rank）实验仓：从经典 LTR 到 RAG rerank 的损失与示例整理。

## 内容

- `LambdaMART_lightgbm.py` / `lambdaMART_pyltr.py`：LambdaMART 两种实现（LightGBM / pyltr）。
- `cross_encoder/`：cross-encoder 排序损失（LambdaLoss、ListNet、ListMLE、RankNet、MarginMSE 等）与 GooAQ 训练脚本。
- `Learning-to-Rank-RAG-Systems/`：LTR 用于 RAG rerank 的系列示例（LambdaMART、nDCG 指标、reranking、RAG pipeline、Streamlit demo），入口见该目录 README。

## 与姊妹仓的边界

- 本仓管**排序**：给定候选集，学打分函数把相关文档排前面（pointwise/pairwise/listwise）。
- [metric-learning-for-embedding](https://github.com/ningshixian/metric-learning-for-embedding) 管**表征**：学 embedding 本身，让语义相近的文本向量更近。
- 两仓有少量损失重叠（如 MNRL、MarginMSE），在本仓是 rerank 视角，在姊妹仓是 embedding 训练视角。

## 状态

历史实验沉淀（2022 起，2026 年补充 RAG rerank 示例），非生产代码；依赖见各子目录。
