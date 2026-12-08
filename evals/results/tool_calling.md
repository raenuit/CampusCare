# CampusCare 测试 5：全角色工具调用模块在线评测报告

- **数据集**：`tool_calling_v1`（共 `22` 题）
- **模型**：`deepseek-flash`
- **生成时间（UTC）**：`2026-12-08T14:53:54.110649+00:00`
- **总通过率**：**20/22（90.91%）**
- **正例工具必调与参数通过率**：`88.89%`
- **负例乱调工具率（Over-Calling Rate）**：`0.00%`（0 题）
- **工具调用总次数 / Schema 一次通过率**：`44` 次 / `100.00%`（参数报错 `0` 次）
- **延迟（ms）**：avg `7309.67` / P50 `7786.34` / P95 `12133.84`

## 分角色工具类别表现

| 工具类别 | 通过/总数 | 通过率 |
| :--- | :---: | :---: |
| symptom 症状工具 (`symptom_tools`) | 4/5 | 80.00% |
| medication 用药工具 (`medication_tools`) | 6/6 | 100.00% |
| clinic 校医院工具 (`clinic_tools`) | 5/5 | 100.00% |
| general 导诊工具 (`general_tools`) | 1/2 | 50.00% |
| 负例: 无需调工具(防乱调) (`no_tool_needed`) | 4/4 | 100.00% |

## 未通过用例诊断（共 2 条）

- **`TC-SYM-02`**（`symptom_tools`）高热 39.2℃ 应调用 assess_fever_level：我刚测腋温 39.2℃ 了，已经烧了 12 小时，这是什么发热等级？
  - 路由：`primary=escalation`, `supporting=[]`, `intent=red_flag_emergency`
  - 实际调用工具：`[]`
  - 原因：漏调必选工具：assess_fever_level（实际成功调用：[]）
- **`TC-GEN-01`**（`general_tools`）极度模糊不适澄清应调用导诊辅助工具：我今天觉得整个人不太对劲，有点难受但说不上来哪里不舒服
  - 路由：`primary=symptom`, `supporting=[]`, `intent=symptom`
  - 实际调用工具：`[]`
  - 原因：未调用任一期望工具：suggest_followup_questions / inspect_request_context / build_care_checklist（实际成功调用：[]）
