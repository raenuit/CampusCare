# CampusCare — 校园日常健康分诊与应急求助多角色 Agent 系统

CampusCare 基于 EchoMind 五层多角色 Agent 核心架构改造，保留完整的**三路意图识别与编排路由、多角色并行协作与熔断回退、结构化本地工具与熔断器、混合检索 RAG（Markdown 标题优先切片 + BM25/RRF + 在线 `BAAI/bge-m3` 自动回退 + 引用后置真伪校验）、四层持久化记忆体系**及**自动化测评与离线消融框架**，聚焦高校同学日常生活中遇到身体不适、用药安全、校医院就诊、失眠与情绪压力时的求助场景。

> **安全边界声明**：本系统仅提供校园日常健康科普、症状信息梳理与就医参考，**不能替代专业医生诊断或开具处方**。如遇胸痛、呼吸困难、晕厥、抽搐、大出血、持续超高热等急危重症，请立即拨打 **120**；如遇自伤或轻生危机，请立即拨打 24 小时全国统一心理援助热线 **12356**。

---

## 角色职责设计（1 轻量总导诊 + 3 专业角色 + 1 确定性急症预警）

| 角色 ID | 展示名称 | 职责与核心工具 |
| :--- | :--- | :--- |
| `general` | 总导诊/兜底 | 首轮问候接待、极度模糊不适澄清，以及 3 个专业角色熔断冷却时的自动降级兜底；工具：`suggest_followup_questions`、`inspect_request_context` |
| `symptom` | 症状与身心护理 | 发热感冒、腹痛腹泻、疼痛外伤、皮肤过敏，以及**熬夜作息/护眼、失眠与情绪压力**初筛与安全护理；工具：`assess_fever_level`、`build_care_checklist`、`search_knowledge_base` |
| `medication` | 用药安全 | 非处方药（OTC）安全常识、复方药成分防叠加、酒精双硫仑禁忌与过敏/基础病禁忌核查；工具：`check_medication_overlap`、`check_medication_contraindications`、`search_knowledge_base` |
| `clinic` | 校医院与就医 | 校医院挂号科室推荐、门诊夜诊时间、就诊前准备、大学生医保报销转诊、病假缓考与心理中心预约；工具：`recommend_clinic_department`、`check_clinic_visit_info`、`search_knowledge_base` |
| `escalation` | 紧急预警 | **确定性硬路由（不调用 LLM、零幻觉）**：命中红旗急症或心理危机立即输出 120 / 12356 援助指引与结构化症状交接卡 |

---

## 目录结构

```text
CampusCare/
├── main.py                         # 交互式终端入口
├── api.py                          # FastAPI HTTP / SSE 服务入口（含 Web 工作台）
├── web/                            # 前端聊天界面（含医疗免责声明条与急症高亮样式）
├── echomind/                       # 核心五层架构包（保留底层引擎，业务层全面适配健康场景）
│   ├── recognition/                # 体温/时长/症状/药物/日期抽取 + 否定感知紧急度 + 三路意图融合
│   ├── routing/                    # 多角色评分、主辅协作路由与急症硬升级
│   ├── execution/                  # 工具调用循环、引用校验、安全护栏 Prompt、多角色合成与熔断
│   ├── knowledge/                  # 标题优先切片 + ChromaDB + BM25/RRF 混合检索
│   ├── memory/                     # 跨轮症状状态 + 关键实体保底摘要 + 跨会话情景归档 + 原话核验过敏画像
│   ├── cache/ & auth/              # Redis 缓存/限流/锁 & 登录认证
│   └── service.py                  # 应用服务层与并发控制
├── knowledge/                      # 5 篇校园健康与就医知识库 Markdown 文档
├── skills/                         # 3 份可热重载的角色业务规范 SKILL.md
├── evals/                          # 意图/RAG/多轮对话评测与离线消融脚本
├── scripts/                        # 专业角色熔断冷却与探测恢复演示脚本
└── tests/                          # 单元测试套件
```

---

## 快速开始

1. 确认 `.env` 中已填写模型配置（可参考 `.env.example`；配置 `SILICONFLOW_API_KEY` 自动启用在线 `BAAI/bge-m3` 语义向量）。
2. 启动 Web 服务（FastAPI + 前端工作台）：
   ```powershell
   & "E:\Agent\EchoMind所有代码+详细文档+简历\mine\.venv\Scripts\python.exe" -m uvicorn api:app --reload
   ```
   浏览器访问 `http://127.0.0.1:8000`。
3. 或启动交互式终端：
   ```powershell
   & "E:\Agent\EchoMind所有代码+详细文档+简历\mine\.venv\Scripts\python.exe" main.py
   ```
   常用指令：`/new`、`/profile`、`/forget-profile`、`/forget-history`、`/skills`、`/reload-skills`、`/reload-knowledge`、`/stats`、`/quit`。

---

## 运行核心单元测试

```powershell
# 1. 运行全量核心单元测试
& "E:\Agent\EchoMind所有代码+详细文档+简历\mine\.venv\Scripts\python.exe" -B -m unittest discover -s tests -v

# 2. 角色故障冷却与探测恢复演示（0 费用）
& "E:\Agent\EchoMind所有代码+详细文档+简历\mine\.venv\Scripts\python.exe" scripts\demo_agent_recovery.py
```

> 评测体系（`evals/`）已清空，待按校园健康专项评测方案重新构建。

> **提示**：[knowledge/campus_clinic_and_insurance.md](knowledge/campus_clinic_and_insurance.md) 与 [knowledge/sleep_and_mental_support.md](knowledge/sleep_and_mental_support.md) 中标有 `【本校可替换】` 的门诊时间、地点与校内值班电话，可直接替换为所在高校的真实信息并调用 `/reload-knowledge` 热更新。
