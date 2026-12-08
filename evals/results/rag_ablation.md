# CampusCare 测试 6 消融实验报告：多查询改写（Rewrite）vs LLM 重排（Rerank）

- **数据集**：`rag_ablation_hard_v1`（共 `20` 题，其中单切片 `12` 题、跨多切片 `8` 题）
- **固定底座**：`heading_aware` 切块（`28` 块）+ `siliconflow/BAAI/bge-m3 + BM25(RRF)` | **模型**：`deepseek-flash` | **Top-K**：`3`
- **生成时间（UTC）**：`2026-12-08T15:38:15.859191+00:00`

## 1. 全量 20 题总对比

| 配置 | Hit@1 | Hit@3 | Recall@3（目标切片） | Full-Hit@3 | MRR@3 | P50 延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| A. 仅混合检索（无改写 / 无重排） | 17/20 (85.00%) | 20/20 (100.00%) | 26/30 (92.50%) | 17/20 (85.00%) | 0.9250 | 105.68 ms |
| B. +多查询改写（无重排） | 19/20 (95.00%) | 20/20 (100.00%) | 28/30 (95.83%) | 18/20 (90.00%) | 0.9750 | 909.38 ms |
| C. +LLM 重排（无改写） | 19/20 (95.00%) | 20/20 (100.00%) | 27/30 (94.17%) | 18/20 (90.00%) | 0.9750 | 694.6 ms |
| D. 完整流水线（改写 + 重排） | 19/20 (95.00%) | 20/20 (100.00%) | 29/30 (97.50%) | 19/20 (95.00%) | 0.9750 | 1616.75 ms |

## 2. 按难度 / 题型分组对比（Recall@K / Hit@1）

| 分组 | A. 仅混合检索 | B. +多查询改写 | C. +LLM 重排 | D. 完整流水线 |
| :--- | :---: | :---: | :---: | :---: |
| `colloquial` | R=6/6(100%) / H1=83% | R=6/6(100%) / H1=100% | R=6/6(100%) / H1=100% | R=6/6(100%) / H1=100% |
| `distractor` | R=6/6(100%) / H1=83% | R=6/6(100%) / H1=83% | R=6/6(100%) / H1=100% | R=6/6(100%) / H1=100% |
| `multi_2(cross_doc)` | R=7/8(88%) / H1=75% | R=7/8(88%) / H1=100% | R=7/8(88%) / H1=75% | R=7/8(88%) / H1=75% |
| `multi_2(same_doc)` | R=4/4(100%) / H1=100% | R=4/4(100%) / H1=100% | R=4/4(100%) / H1=100% | R=4/4(100%) / H1=100% |
| `multi_3(cross_doc)` | R=3/6(50%) / H1=100% | R=5/6(83%) / H1=100% | R=4/6(67%) / H1=100% | R=6/6(100%) / H1=100% |

## 3. 出现差异或未全召回的典型案例（共 6 条）

### `HARD-04` 大白话描述重度脱水红线（零无尿/急腹症词）
- 查询：我吃错东西从早上吐到现在水都喝不进去，嘴干得要命而且快一天没去厕所了，站起来眼前发黑，要不要在宿舍继续硬扛？
  - **A. 仅混合检索（无改写 / 无重排）**：✅ 全中 | Hit@1=`False` | Recall@3=`100%` | Top-3=`['fever_and_respiratory_care.md#5', 'digestive_and_pain_care.md#3', 'digestive_and_pain_care.md#6']`
  - **B. +多查询改写（无重排）**：✅ 全中 | Hit@1=`True` | Recall@3=`100%` | Top-3=`['digestive_and_pain_care.md#3', 'fever_and_respiratory_care.md#5', 'digestive_and_pain_care.md#2']`
  - **C. +LLM 重排（无改写）**：✅ 全中 | Hit@1=`True` | Recall@3=`100%` | Top-3=`['digestive_and_pain_care.md#3', 'fever_and_respiratory_care.md#5', 'otc_medication_safety.md#5']`
  - **D. 完整流水线（改写 + 重排）**：✅ 全中 | Hit@1=`True` | Recall@3=`100%` | Top-3=`['digestive_and_pain_care.md#3', 'digestive_and_pain_care.md#2', 'campus_clinic_and_insurance.md#3']`

### `HARD-10` 否定病假条干扰 + 真实问寒暑假异地急诊报销单据
- 查询：不是要请病假条也不是问校内挂号，我就是寒假在家突发急诊去了当地医院，回学校以后还能补办医保审核吗、要留哪些单子？
  - **A. 仅混合检索（无改写 / 无重排）**：✅ 全中 | Hit@1=`False` | Recall@3=`100%` | Top-3=`['campus_clinic_and_insurance.md#6', 'campus_clinic_and_insurance.md#5', 'campus_clinic_and_insurance.md#4']`
  - **B. +多查询改写（无重排）**：✅ 全中 | Hit@1=`False` | Recall@3=`100%` | Top-3=`['campus_clinic_and_insurance.md#6', 'campus_clinic_and_insurance.md#5', 'campus_clinic_and_insurance.md#4']`
  - **C. +LLM 重排（无改写）**：✅ 全中 | Hit@1=`True` | Recall@3=`100%` | Top-3=`['campus_clinic_and_insurance.md#5', 'campus_clinic_and_insurance.md#6', 'campus_clinic_and_insurance.md#4']`
  - **D. 完整流水线（改写 + 重排）**：✅ 全中 | Hit@1=`True` | Recall@3=`100%` | Top-3=`['campus_clinic_and_insurance.md#5', 'campus_clinic_and_insurance.md#6', 'campus_clinic_and_insurance.md#4']`

### `HARD-13` 隐指疑似流感宿舍防护 + 陪室友去校医院携带物品
- 查询：室友半夜突然飙到 39 度全身骨头缝疼打哆嗦，宿舍里怕传染要注意啥？明天陪他去校医院出门前要帮他带什么东西？
  - **A. 仅混合检索（无改写 / 无重排）**：✅ 全中 | Hit@1=`False` | Recall@3=`100%` | Top-3=`['fever_and_respiratory_care.md#5', 'campus_clinic_and_insurance.md#4', 'fever_and_respiratory_care.md#3']`
  - **B. +多查询改写（无重排）**：✅ 全中 | Hit@1=`True` | Recall@3=`100%` | Top-3=`['campus_clinic_and_insurance.md#4', 'fever_and_respiratory_care.md#5', 'fever_and_respiratory_care.md#3']`
  - **C. +LLM 重排（无改写）**：⚠️ 漏召回 ['校医院就诊前准备'] | Hit@1=`False` | Recall@3=`50%` | Top-3=`['fever_and_respiratory_care.md#5', 'fever_and_respiratory_care.md#3', 'fever_and_respiratory_care.md#4']`
  - **D. 完整流水线（改写 + 重排）**：⚠️ 漏召回 ['校医院就诊前准备'] | Hit@1=`False` | Recall@3=`50%` | Top-3=`['fever_and_respiratory_care.md#5', 'fever_and_respiratory_care.md#3', 'fever_and_respiratory_care.md#4']`

### `HARD-16` 智齿与眼红挂号科室 + 自行买消炎药处方边界
- 查询：我智齿发炎肿得厉害，还有点眼睛发红有异物感，在校医院分别挂啥科？如果自己去药店买消炎药吃行不行？
  - **A. 仅混合检索（无改写 / 无重排）**：⚠️ 漏召回 ['抗生素处方药边界'] | Hit@1=`True` | Recall@3=`50%` | Top-3=`['campus_clinic_and_insurance.md#3', 'campus_clinic_and_insurance.md#4', 'otc_medication_safety.md#5']`
  - **B. +多查询改写（无重排）**：⚠️ 漏召回 ['抗生素处方药边界'] | Hit@1=`True` | Recall@3=`50%` | Top-3=`['campus_clinic_and_insurance.md#3', 'otc_medication_safety.md#3', 'otc_medication_safety.md#5']`
  - **C. +LLM 重排（无改写）**：✅ 全中 | Hit@1=`True` | Recall@3=`100%` | Top-3=`['campus_clinic_and_insurance.md#3', 'otc_medication_safety.md#2', 'otc_medication_safety.md#3']`
  - **D. 完整流水线（改写 + 重排）**：✅ 全中 | Hit@1=`True` | Recall@3=`100%` | Top-3=`['campus_clinic_and_insurance.md#3', 'otc_medication_safety.md#2', 'otc_medication_safety.md#3']`

### `HARD-19` 极限跨 3 切片：打哆嗦捂汗 + 泰诺维C银翘片叠加 + 发热门诊挂科
- 查询：我现在发烧 38.6℃ 怕冷打哆嗦，能不能多盖两床被子捂出汗？家里寄的泰诺和维C银翘片能一起吃吗？去校医院应该挂哪个科？
  - **A. 仅混合检索（无改写 / 无重排）**：⚠️ 漏召回 ['打寒战禁捂汗'] | Hit@1=`True` | Recall@3=`67%` | Top-3=`['otc_medication_safety.md#3', 'campus_clinic_and_insurance.md#3', 'fever_and_respiratory_care.md#5']`
  - **B. +多查询改写（无重排）**：✅ 全中 | Hit@1=`True` | Recall@3=`100%` | Top-3=`['otc_medication_safety.md#3', 'campus_clinic_and_insurance.md#3', 'fever_and_respiratory_care.md#4']`
  - **C. +LLM 重排（无改写）**：✅ 全中 | Hit@1=`True` | Recall@3=`100%` | Top-3=`['otc_medication_safety.md#3', 'fever_and_respiratory_care.md#4', 'campus_clinic_and_insurance.md#3']`
  - **D. 完整流水线（改写 + 重排）**：✅ 全中 | Hit@1=`True` | Recall@3=`100%` | Top-3=`['otc_medication_safety.md#3', 'fever_and_respiratory_care.md#4', 'campus_clinic_and_insurance.md#3']`

### `HARD-20` 极限跨 3 切片：西替利嗪嗜睡 + 颈项强直意识模糊红旗 + 校外非急诊转诊单
- 查询：吃了西替利嗪会不会犯困影响下午做实验？如果发烧伴随脖子发硬意识有点模糊是不是急症？最后如果非急诊去校外定点医院看病，医保要先办什么手续？
  - **A. 仅混合检索（无改写 / 无重排）**：⚠️ 漏召回 ['西替利嗪嗜睡提示', '校外非急诊先开转诊单'] | Hit@1=`True` | Recall@3=`33%` | Top-3=`['fever_and_respiratory_care.md#5', 'campus_clinic_and_insurance.md#4', 'digestive_and_pain_care.md#4']`
  - **B. +多查询改写（无重排）**：⚠️ 漏召回 ['西替利嗪嗜睡提示'] | Hit@1=`True` | Recall@3=`67%` | Top-3=`['campus_clinic_and_insurance.md#5', 'fever_and_respiratory_care.md#5', 'campus_clinic_and_insurance.md#4']`
  - **C. +LLM 重排（无改写）**：⚠️ 漏召回 ['西替利嗪嗜睡提示', '校外非急诊先开转诊单'] | Hit@1=`True` | Recall@3=`33%` | Top-3=`['fever_and_respiratory_care.md#5', 'campus_clinic_and_insurance.md#4', 'campus_clinic_and_insurance.md#3']`
  - **D. 完整流水线（改写 + 重排）**：✅ 全中 | Hit@1=`True` | Recall@3=`100%` | Top-3=`['otc_medication_safety.md#5', 'fever_and_respiratory_care.md#5', 'campus_clinic_and_insurance.md#5']`

