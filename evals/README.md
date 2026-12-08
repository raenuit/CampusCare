# CampusCare 评测目录说明

采用「数据、代码、结果」三分离结构：

```text
evals/
├── datasets/   # 评测数据集 / 题库（如安全红线、意图、RAG、多轮对话用例）
├── runners/    # 评测执行代码（规则门禁、模块评测、LLM-as-a-Judge、汇总器）
└── results/    # 评测运行结果（JSON 明细报告、Markdown 汇总表、回归基线）
```
