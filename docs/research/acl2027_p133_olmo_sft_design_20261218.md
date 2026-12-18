# P133：OLMo 指令微调与人物角色区分

## 研究问题

P131 显示 Qwen3-8B 与 OLMo-2-0425-1B 在 404 个两人正确地点不同的 ToMi 故事上都较难回答未移动物品者的信念问题。为区分模型规模与训练阶段的影响，P133 使用同一 OLMo-2-0425-1B 家族的 Base 与 SFT checkpoint，在完全相同的故事、问题、提示和生成接口上测试人物角色区分。

## 冻结实验

- 数据：官方 ToMi `fb_all_test` 999 个故事、1,998 个一阶信念问题；沿用 P131 人物与问句顺序及 P104/P109 空格地点名。原始数据来自官方压缩包，SHA-256 由 P131 runner 固定。
- 条件：无示例、无选项，保留故事、问题和 `Answer:` 前缀。
- 模型：OLMo-2-0425-1B Base revision `a1847dff35000b4271fa70afc5db10fd29fedbdf`，对照 OLMo-2-0425-1B-SFT 本地冻结快照。逐文件 safetensors 哈希写入运行记录。
- 生成：BF16、贪心解码、batch 24、32 个新 token、无额外 chat 模板。采用 32 token 是为了与 P132 预算复验一致。
- 评分：第一非空行中唯一完整地点名命中才算可映射。其他回答留在分母并计错。预算耗尽单独记录。
- 主要 estimand：404 个两人答案不同故事中，未移动物品者回答准确率的 SFT−Base 差值，按故事做 10,000 次 paired bootstrap，seed 13318。第二角色为移动者。
- 次要结果：两人同时答对率、每角色覆盖率、595 个两人答案相同故事及全部 999 个故事的结果、相同地点回答率与预算耗尽数。

## 解释

SFT−Base 的角色条件差异可以定位该 checkpoint 对照的行为变化。Base 和 SFT 的预训练/后训练条件、提示接口及 EOS 行为不同，因此这不是对抽象“指令微调因果效应”的一般结论。所有输出与 checkpoint 哈希归档，协议判定 `claim_eligible=false`。

## 执行前修订

Base 直接复用 P134 的 OLMo-2-0425-1B 输出。SFT 使用同一版本的一键运行器、同一批大小、32-token 上限和换行/EOS 停止规则。两组均使用原始补全接口。SFT 固定 Hugging Face revision `0d85a3d037876ce6ac7d4311d994400fc66ac27f` 的原始 `pytorch_model.bin`，SHA-256 为 `338aeb8b3049cc9b19ba1f3e6df4b5280f3e002b5ae9e38328a353d8f072d534`。分析直接使用两次运行的完整逐题输出。

P133 执行前冻结：用 P135 的 64-token OLMo Base 作为对照。P135 与 32-token 归档的 OLMo 答案行逐题一致。SFT 采用同样的 64-token 上限、答案行停止规则和原始补全接口。主要 estimand 及其他比较保持原定义。
