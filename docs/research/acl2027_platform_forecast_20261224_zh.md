# 从文件版本到车站站台：能否预测模型会答成什么？

在新任务上，加入时间信息没有改善错答预测。按人物归属和按时间建模给出了不同的概率，却选中了完全相同的模型和待查题目。单人和双人任务需要分别评价。

## 设计

每个模型用文件任务的 36 个配置、288 条回答估计频率（加一平滑，不训练模型）。站台任务含 120 个合成配置，每个询问两人；六种人物排列 × 四种时间顺序各重复五次。模型应选本人时间戳最新的通知。先在本地冻结预测和筛查名单，再收集 Llama-3.2-3B-Instruct 与 Qwen2.5-7B-Instruct 各 240 条回答。全部可判分，首行敏感性分析结果一致。

owner 按本人和同伴各自的显示顺序对齐记录；time 改按时间对齐，并区分本人最新记录显示在前还是在后。surface 平均行位置、颜色、编号和键表位置的预测。选模和筛错使用已知正确标签，适用于有答案的评测集。这里检验的是合成任务迁移，未做外部预注册。

## 结果

只在答错时预测具体错答，条件对数损失越低越好。差值为 time − owner，95% 区间按配置配对重采样 10,000 次。

|模型|错答数|owner|time|差值 [95% 区间]|
|---|---:|---:|---:|---:|
|Llama|136|0.79233|0.80919|+0.01686 [−0.00498, 0.03650]|
|Qwen|146|0.27867|0.33787|+0.05920 [0.03079, 0.08230]|

|目标|固定 Llama / Qwen 正确数|按源任务准确率选模|owner 或 time|surface|
|---|---:|---:|---:|---:|
|单人 / 240|104 / 94|94|114|114|
|双人全对 / 120|24 / 17|17|23|28|

单人各筛 48 题，owner 和 time 均找到 32 / 34 个错误（Llama / Qwen），surface 找到 37 / 38 个。双人各筛 24 组，分别为 22 / 20 和 24 / 22。上述比较不支持时间规则优于表面特征；不能据此定位模型内部在哪个阶段丢失人物区别。

## CPU 复算

在仓库根目录使用 Python 3.11、NumPy、pytest 和 PyTorch。以下命令读取已发布的合成输入和模型回答，重写对应分析汇总，无需下载权重。

```bash
python scripts/analyze_acl2027_platform_forecast.py
python scripts/analyze_acl2027_registry_control.py
python scripts/analyze_acl2027_local_swap.py
python scripts/audit_acl2027_local_swap_pairs.py
python scripts/analyze_acl2027_time_owner_transfer.py
python scripts/audit_acl2027_display_comparison.py
python -m pytest -q tests/test_acl2027_{platform_forecast,registry_control,local_swap,time_owner_transfer,perspective_cross,dual_person_ownership}.py
```

[预测协议](../../results/acl2027/platform_forecast_v1/protocol.json) · [完整结果](../../results/acl2027/platform_forecast_v1/analysis.json) · [逐题记录](../../runs/acl2027_platform_forecast_v1/)

相关实验：[追踪、选择与表达](acl2027_fantom_tracking_selection_readout_amendment_20261224_zh.md) · [时间与归属](acl2027_time_owner_transfer_20261224_zh.md) · [局部交换](acl2027_local_swap_20261224_zh.md) · [登记表对照](acl2027_registry_control_20261224_zh.md)。早期 cross_dev 仅发布汇总，模型本地路径替换为公开名称。重新推理需要另备本地检查点及清单。
