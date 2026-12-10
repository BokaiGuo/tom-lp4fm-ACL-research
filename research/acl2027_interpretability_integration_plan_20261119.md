---
title: ACL 2027 Interpretability Integration
date: 2026-11-19
status: superseded_design_draft
author: Bokai Guo with Claude Opus 5.5
---

> **Superseded on 2026-11-19.** This document is retained as design history,
> not as the active ACL 2027 protocol. It over-transfers the methods of
> *Latent Taxonomies*, assumes a neuron basis before comparing alternatives,
> proposes invalid cross-architecture neuron transplantation, and refers to
> mock/synthetic outputs as if they supported model differences. The active
> protocol is
> [`acl2027_error_complete_mechanistic_plan_20261119.md`](./acl2027_error_complete_mechanistic_plan_20261119.md).
> No numerical result in `acl2027_workspace/` is empirical unless it is listed
> as claim-eligible in `acl2027_workspace/evidence_status_20261119.json`.

# ACL 2027 研究方案：从候选集识别到神经学基础

## 一句话总结

将COLING的**候选集非识别性**（candidate-set non-identifiability）与Goodfire的**神经元可解释性**和Latent Taxonomies的**属性归纳机制**结合，证明：不同模型的wrong-source capture源于它们在预训练中对**conflict topology**属性的归纳方式不同。

---

## 背景：三个研究前沿的交点

### 1. 你的COLING发现（Candidate-Set Non-Identifiability）

**核心发现**：
```
二元评分 (belief vs reality)      ✓ 正确
四元评分 (+ other_agent + object) ✗ 错误的typed source赢出

这个结构是reproducible且checkpoint-dependent：
- Qwen: 候选provenance效应 +5.63 pp
- Llama: 候选provenance效应 -19.79 pp [反向]
```

**启示**：
- 不是"所有模型都有source confusion"
- 而是"不同模型在同一candidate set中的竞争机制不同"
- 这暗示：**模型内部表示 conflict-topology 的方式不同**

### 2. Goodfire的发现（Neurons As Interpretable Basis）

**核心发现**：
- 约90%的neurons在Qwen3中有明确的主功能方向
- "递归泛化"框架：neurons功能像树枝一样沿概念分叉

**启示**：
- 如果我们能识别"candidate-competition neurons"，就能诊断为什么Qwen vs Llama不同
- 不同的neuron organization → 不同的source-arbitration行为

### 3. Latent Taxonomies的发现（Property Induction in Pre-training）

**核心假设**（需验证）：
- LLM在预训练中会逐步诱导"属性"（properties）
- 例如：`is_conflicting_source`, `belongs_to_knowledge_base`, `supports_belief`
- 不同checkpoint的模型可能诱导了**不同的conflict-related属性**

**启示**：
- 为什么Qwen和Llama对相同candidate set的排序不同？
- 可能不是学到了不同的"偏好"，而是**诱导了不同的conflict属性taxonomy**

---

## 研究假设链（待验证）

```
假设1：Candidate-set vulnerability 是 conflict-topology properties 的表现
  ↓ 诊断方法：Latent Taxonomies框架
    
假设2：不同模型的vulnerability差异来自这些属性的不同编码
  ↓ 神经学证据：Goodfire的neuron attribution
  
假设3：这些conflict-topology neurons在模型内部有可识别的功能簇
  ↓ 预测：消融这些neurons改变typed-source竞争
```

**验证策略**：Latent Taxonomies → Neuron Grounding → Causal Intervention

---

## 12周研究路线（ACL 2027 Nov 投稿前完成）

### Phase 1: Property Taxonomy Induction (Weeks 1-4)

#### 目标
用Latent Taxonomies框架，识别"conflict-topology properties"在Qwen vs Llama预训练中是如何诱导的。

#### 设计

**1a. Property Hypothesis Generation**（Week 1）

从你已有的四元candidate set生成属性假设：

| 属性 | 定义 | 观测信号 |
|------|------|---------|
| `is_queried_source` | 问题明确指定这个来源 | query中有显式agent/object marker |
| `conflicts_with_reality` | 与当前事实冲突 | belief ≠ reality answer |
| `is_knowledge_base` | 是个体知识而非外部事实 | agent提出的观点vs environmental truth |
| `competes_in_rank` | 与其他候选争排名 | margin < threshold |
| `requires_perspective_shift` | 需要改变视角 | requires agent-centric reasoning |

**输出**：候选属性表（→ 用于后续neuron grounding）

---

**1b. Latent Taxonomy Probe Design**（Week 2-3）

使用你已有的controlled construction包，设计探针任务来测试这些属性的诱导。

```yaml
设计框架：
  基础任务：Sally-Anne with controlled descriptions
  
  Probe设计 1 - 显式属性标记：
    L0: "Sally went to the box. Where is the marble?"
    L0+query_mark: "[Agent-Perspective] Sally went to the box. [Query] Where is the marble?"
    → 测试：模型是否在L0+query_mark中激活了 is_queried_source 属性？
    
  Probe设计 2 - 冲突强度变化：
    Low-conflict: Sally went to box. Marble moved to basket. "Where does Sally think..."
    High-conflict: Sally went to box. Everyone moved marbles. "Where does Sally think..."
    → 测试：High-conflict场景下，conflicts_with_reality属性的激活强度
    
  Probe设计 3 - 候选竞争:
    Pairwise: [belief_answer] vs [reality_answer]
    Four-way: [belief] vs [reality] vs [other_agent] vs [object]
    → 测试：competes_in_rank属性在不同candidate set中的激活差异
```

**输出**：Probe清单 + 预期的Qwen vs Llama差异方向

---

**1c. Latent Probing on Two Checkpoints**（Week 3-4）

在Qwen2.5-7B-Instruct和Llama-3.1-8B-Instruct上运行这些probes。

```python
# 伪代码示意
for property_name in ["is_queried_source", "conflicts_with_reality", ...]:
    for model in [Qwen2.5, Llama3.1]:
        # Step 1: 用你已有的logprob scorer提取基础行为
        behavior = score_four_way_candidates(model, constructed_prompts)
        
        # Step 2: 用token-level attribution追踪property的"证据"
        # (类似Latent Taxonomies的property-induction分析)
        evidence_attribution = trace_property_evidence(
            model, 
            property_name,
            constructed_prompts
        )
        
        # Step 3: 比较两个模型的属性诱导pattern
        compare_property_induction(Qwen_evidence, Llama_evidence)
```

**输出**：
- `acl2027_property_induction_report_qwen_20261120.json`
- `acl2027_property_induction_report_llama_20261120.json`
- 差异分析：哪些属性在模型间有不同的诱导pattern？

---

### Phase 2: Neuron Grounding (Weeks 5-8)

#### 目标
用Goodfire的neuron attribution方法，找到对应这些conflict-topology属性的神经元簇。

#### 设计

**2a. Neuron Attribution for Conflict Properties**（Week 5-6）

在候选集非识别性最明显的例子上，用神经元归因追踪。

```python
# 核心思想：
# 当模型在四元候选中做出"wrong source choice"时，
# 哪些neurons激活了不应该激活的东西？

example = {
    "story": "Sally went to box...",
    "query": "Where does Sally think the marble is?",
    "four_candidates": {
        "belief": "box",
        "reality": "basket", 
        "other_agent": "box",
        "object": "marble"
    },
    "model_output": "basket",  # ← wrong: should be "box"
    "expected": "box"
}

# Attribution：在哪些layers, 哪些neurons激活改变了输出？
attribution = gradients_by_neuron(
    model = Qwen2.5_7B,
    example = example,
    target_change = (output: "box" → "basket")
)

# Hypothesis: 某些neurons支持了wrong_source而压制了correct_source
wrong_source_neurons = find_neurons(
    attribution,
    direction = "supports_wrong_output"
)
```

**输出**：
- 每个模型在每个candidate-conflict场景中的topK错误neurons
- 这些neurons是否与你之前识别的conflict-topology属性对应？

---

**2b. Neuron Taxonomy Construction**（Week 6-7）

用Goodfire的框架构建conflict-routing neuron taxonomy。

```yaml
预期的neuron类型：

1. Source-Gate Neurons:
   激活条件：query specifies a source role
   功能：决定哪个candidate source应该gate其他sources
   
2. Conflict-Detect Neurons:
   激活条件：candidates与reality冲突
   功能：标记conflict presence, magnitude, type
   
3. Perspective-Shift Neurons:
   激活条件：需要perspective change (agent vs environment)
   功能：激活agent-centric reasoning chains
   
4. Margin-Modulate Neurons:
   激活条件：候选间confidence gap
   功能：调节margin的大小（影响argmax)
```

**输出**：
- `acl2027_conflict_neuron_taxonomy_qwen_20261120.json`
- `acl2027_conflict_neuron_taxonomy_llama_20261120.json`
- 对比：两个模型的neuron组织是否支持"不同的conflict properties"？

---

**2c. Cross-Model Neuron Alignment**（Week 7-8）

比较两个模型的conflict neurons是否存在对应关系。

```python
# 核心问题：
# 如果Qwen和Llama都有"Source-Gate Neurons"，
# 为什么它们对同一candidate set的排序不同？

alignment = match_neurons_across_models(
    qwen_conflict_neurons,
    llama_conflict_neurons,
    similarity_metric = "functional_similarity"  # 共激活模式
)

# 可能的结果：
# 1. 无对齐 → 两个模型用完全不同的neurons实现conflict routing
# 2. 部分对齐 → 共享的neurons用来处理不同的conflict aspects
# 3. 反向对齐 → 同样的neurons在两个模型中有opposite的角色
```

**输出**：alignment report + 是否存在"misaligned conflict neurons"解释checkpoint差异

---

### Phase 3: Causal Intervention (Weeks 9-11)

#### 目标
验证：消融conflict-topology neurons是否改变candidate-set vulnerability？

#### 设计

**3a. Neuron Ablation Protocol**（Week 9）

设计消融实验验证因果性。

```yaml
实验设计：

1. Baseline:
   - 原始Qwen和Llama在你已有的typed-conflict scenarios上的行为
   
2. Intervention A - 单个conflict neurons消融:
   - 冻结每个conflict-type neuron，重新计算logprobs
   - 测试：消融是否改变了四元candidate ranking?
   
3. Intervention B - 跨模型neuron transplant (advanced):
   - 将Qwen的Source-Gate neurons的权重copy到Llama对应位置
   - 测试：Llama的行为是否部分转向Qwen pattern?
   
4. Control - Ablate non-conflict neurons:
   - 消融"无关"neurons作为对照
   - 预期：应该不改变candidate ranking
```

**具体执行**：

```python
# 对每个conflict scenario和每个neuron type:

for scenario in your_typed_conflict_scenarios:
    for neuron_type in ["Source-Gate", "Conflict-Detect", ...]:
        
        # Baseline accuracy
        baseline_ranking = forward_pass(model, scenario)
        
        # Ablation: 冻结这类neurons的输出
        model.freeze_neuron_type(neuron_type)
        ablated_ranking = forward_pass(model, scenario)
        
        # 度量：candidate ranking是否改变？
        ranking_change = compute_ranking_difference(
            baseline_ranking,
            ablated_ranking
        )
        
        # 预期：ablating conflict neurons → ranking改变
        # Control: ablating non-conflict neurons → no change
```

**输出**：
- `acl2027_neuron_ablation_qwen_report_20261109.md`
- `acl2027_neuron_ablation_llama_report_20261109.md`
- 关键表格：哪些neuron types的消融改变了candidate ranking？

---

**3b. Residualization Analysis**（Week 10）

区分direct vs indirect的neuron效应（类似你在LP4FM中做的stage 15)。

```python
# 问题：Source-Gate neurons改变output，
# 是因为direct routing，还是因为激活了downstream neurons?

# 方法：
# 1. 消融Source-Gate neurons，看直接的logprob改变
# 2. 然后"恢复"它们诱导的downstream activations
# 3. 比较两个condition下的candidate ranking

# 预期：
# - 如果是direct routing → ranking大幅改变 (direct ablation)
# - 如果是indirect → ranking部分恢复 (after downstream restoration)
```

**输出**：attribution breakdown — 多少比例的ranking改变来自direct vs indirect效应

---

**3c. Cross-Model Prediction**（Week 11）

用Qwen的neuron attribution pattern预测Llama上会发生什么。

```python
# 核心test:
# 如果我们理解了Qwen的conflict-neuron mechanism，
# 能否预测Llama上不同的candidate ranking?

# Step 1: 在Qwen上建立model
qwen_model = fit_ranking_predictor(
    neuron_patterns = qwen_conflict_neurons,
    target = candidate_ranking
)

# Step 2: 用这个model在Llama上预测ranking
predicted_llama_ranking = qwen_model.predict(
    scenario = llama_scenario,
    llama_neuron_patterns = llama_conflict_neurons  # ← use Llama's neurons
)

# Step 3: 比较预测 vs 实际
actual_llama_ranking = forward_pass(Llama, scenario)
prediction_accuracy = compare(predicted_llama_ranking, actual_llama_ranking)
```

**输出**：
- Cross-model prediction accuracy
- 如果预测好 → neuron理解达到可解释性
- 如果预测差 → 还有其他mechanism没被解释

---

### Phase 4: Paper Construction (Week 12)

#### 目标
把所有结果整合成ACL论文框架。

#### 论文架构

```
Title: 
"From Candidate Sets to Neurons: How Conflict-Topology Properties Shape Source Selection in Language Models"

Structure:

1. Intro (现有+新视角)
   - 旧：二元准确率隐藏四元结构
   - 新：不同模型的四元ranking差异反映不同的conflict-neuron organization

2. Methods (四层)
   2a. Candidate-set identifiability (现有COLING设置)
   2b. Property induction probing (新：Latent Taxonomies)
   2c. Neuron attribution (新：Goodfire方法)
   2d. Causal validation (新：ablation + prediction)

3. Results (三个递进的发现)
   3a. Checkpoint-dependent candidate ranking (COLING结果)
   3b. Conflict-topology properties诱导差异 (Phase 1输出)
   3c. Neuron organization explains property差异 (Phase 2-3输出)

4. Discussion
   - Latent Taxonomies给了什么：为什么checkpoint差异必然存在
   - Neuron explanations给了什么：具体mechanism
   - 与Goodfire框架的对话
   - 限制：局限于controlled scenarios, 还需自然文本验证

5. Appendix
   - 所有probes, ablation details
   - Cross-model neuron alignment details
```

---

## 关键风险与缓冲

| 风险 | 迹象 | 缓冲方案 |
|------|------|---------|
| Conflict-neurons不可识别 | Phase 2中噪声太高，没有清晰的功能簇 | 回到Phase 1，重新定义属性；降级为"distributed property representation" |
| Ablation没有效应 | 消融neurons不改变ranking | 这本身是个重要发现！写成"candidate-set decisions are robust to neuron perturbations"，含义是routing可能是ensemble effect |
| Llama预测失败 | Cross-model prediction精度<60% | 说明conflict-routing mechanism确实model-specific，不能单用Qwen来理解all models |
| Timeline紧张 | 到第10周发现Phase 2失败 | 立即pivit到Phase 4，用现有结果（property induction + neuron taxonomy）写一篇shorter paper |

---

## 与ACL 2027投稿的对接

### 投稿方式

**选项A**：主论文 + Appendix
- 主文本 (8页)：Candidate-set baseline + Property induction
- Appendix (4页)：Neuron grounding的完整细节
- 强度：manageable scope, 新颖visual story
- 风险：reviewer可能想要更多neuron evidence

**选项B**：两篇论文同投
- Paper 1 (Main): Candidate-set identifiability + property induction → 标准ACL格式
- Paper 2 (Findings/Short): Neuron-grounded conflict routing → 新发现, 可能没那么成熟
- 强度：两个独立故事, 降低单篇风险
- 风险：reviewer看作两个不成熟的工作

**推荐**：**选项A**，强focus在"candidate-set non-identifiability的神经学基础"

### 对标已有审稿批评

**批评1**: "Checkpoint特异"
- **回应**：Latent Taxonomies框架解释为什么特异必然存在 — 不同模型在预训练中诱导了不同的conflict properties
- 这不是bug，是feature；而且是**可解释的**

**批评2**: "语言构式隔离差"
- **回应**：新的property-induction框架细致地隔离了每个语言操纵激活的属性
- 不是"20/120构式"，而是"这20个激活了consistent properties，其他100个激活了mixed properties"

**批评3**: "术语复杂，实质简单"
- **回应**：
  - 旧术语："typed source arbitration" → 新术语："conflict-topology property induction"
  - 这次有neuron对应，所以不再是纯概念，而是有grounding
  - 论文会强调这不是hidden circuit claim，只是observable neuron patterns

---

## 资源与依赖

### 需要的技术

| 类别 | 需求 | 当前拥有 | Gap |
|------|------|---------|-----|
| Latent Taxonomies方法 | Property extraction & probing framework | ❌ 需要学习 | Goodfire论文 + 可能需要实现 |
| Goodfire neuron attribution | 神经元梯度 & 功能分类 | ✓ 他们有代码 | 需要adapt到你的任务 |
| 消融基础设施 | Activation patching / freezing | ❌ 可能有LP4FM的probe代码 | 拓展到neuron-level |
| Controlled scenarios | Sally-Anne + conflict topologies | ✓ 你有完整的frozen prompt pack | Ready to go |

### GPU & 计算

- Phase 1-2：主要是forward pass + gradient computation
  - GPU需求：单GPU (1x A100或equivalent) 可行
  - 时间：~5-10 days for full sweep
  
- Phase 3：消融实验
  - 需要修改model computation graph
  - GPU需求：单GPU sufficient, 但需要串行运行
  - 时间：~10 days

- 总计：~3-4 weeks of GPU time 分散在12周内，可承受

---

## 立即启动的First Steps

### Week 0 (This week: Nov 19-22)

1. **搜索并理解Latent Taxonomies论文**
   - [ ] 找到论文全文(arxiv/conference)
   - [ ] 精读method section (focus on property induction mechanism)
   - [ ] 提取出可用于你的任务的核心框架

2. **Goodfire方法评估**
   - [ ] 读完两篇Goodfire论文的methods
   - [ ] 识别出可直接copy的neuron-attribution代码或思路
   - [ ] 粗略估计集成工作量（<1 day? >1 week?）

3. **确认可行性**
   - [ ] 写一个2页的"Technical Feasibility Report"
   - [ ] 决定：Full Phase 1-4 还是 简化版(只做Phase 1-2)?

### 成功指标

完成Week 0后你应该能回答：

```
Q1: Latent Taxonomies的"property induction"具体怎么做的？
   （能用一个具体例子说明吗？）

Q2: 我能用Goodfire的neuron attribution方法在我的任务上吗？
   （需要修改什么？新增什么？）

Q3: 12周内完成Phase 1-4的概率是多少？
   （如果<60%, 需要简化scope）

Q4: 这个方向能否直接回应三个审稿批评？
   （对比新框架 vs 旧框架的改进点）
```

---

## 成功指标 (Definition of Done for ACL 2027)

论文在以下条件下算"ready to submit"：

1. ✓ Candidate-set baseline重现（COLING已有）
2. ✓ Property-induction probes在Qwen/Llama上有差异化结果（Phase 1）
3. ✓ Conflict-topology neurons可识别 + 跨模型有可解释的差异（Phase 2）
4. ✓ 消融实验显示neurons确实affect candidate ranking（Phase 3A）
5. ✓ Cross-model prediction accuracy > 70% 或清晰的失败analysis（Phase 3C）
6. ✓ 论文清晰阐述："为什么checkpoint差异是properties的差异，而非bug"
7. ✓ 新framework回应三个审稿批评，reviewer不再说"too narrow" or "hidden mechanism"

---

## 与长期纲领的对齐

这个方向如何连接你的MASTER_RESEARCH_PLAN?

```
原纲领：
  Program A (Relational Control) → rule-updating, source routing
  Program M (Mechanisms) → 可识别性, probe-readability ≠ causality
  
新对齐：
  Program A → 现在有neuron-level evidence
  Program M → 完整化为"property-level mechanism identification"
  Program B → 属性是否"constructed vs entailed"? (Future)
```

这为future work (Property-level construction verification) 打下了基础。

---

## 备选方案（如果主路线受阻）

### 备选1: 仅Property Induction (Phases 1 only)
- 产出：一篇"Conflict-Topology Property Induction in LLMs"的ACL short paper
- 强度：新框架，清晰故事，用Latent Taxonomies method
- 时间：~6 weeks

### 备选2: 仅Neuron Grounding (Phases 2-3 only)
- 产出：一篇"Neuron-Level Explanation of Candidate-Set Non-Identifiability"
- 强度：用Goodfire工具库，机制清晰
- 时间：~6 weeks
- 要求：Phase 1的结果作为motivation

### 备选3: Integration Paper (Phases 1+2)
- 产出：完整的property→neuron pipeline
- 强度：methodological contribution (如何诊断representation差异)
- 时间：~10 weeks
- 可投：ACL Main, 或 ICLR 2027
