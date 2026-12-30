# 负载来源与“真实”的边界

## 本轮冻结的真实内容：WildChat

来源：[AllenAI WildChat-1M 官方数据卡](https://huggingface.co/datasets/allenai/WildChat-1M/blob/7d6490e462285cf85d91eabea0f9a954fbddcd1f/README.md)，revision `7d6490e462285cf85d91eabea0f9a954fbddcd1f`。官方卡标注 ODC-BY，当前公开版本有 837,989 条会话，完整压缩下载约 3.36 GB；**本轮没有下载完整数据集**。应保留数据及论文来源署名，且数据库许可不等于一揽子消除个人内容和隐私相关权利；参见 [ODC-BY 原文](https://opendatacommons.org/licenses/by/1-0/)。

数据卡把顶层 `timestamp` 定义为会话最后一轮时间，把 assistant turn 的 `timestamp` 定义为后端收完原始回答的时间。不能把它们当请求到达。本轮实际检查的前 256 行有 623 个 user turn：**user timestamp 全缺失，623 个 assistant timestamp 均存在**。因此本轮数据只支撑真实内容和模型路由观察，**不支撑“原始生产请求到达 trace”的表述**。重放到达必须由 runner 另外明确控制。

有效产物：

- [固定 128 条真实内容请求](data/wildchat_content_v2/requests.jsonl)：仅本机使用，不在报告粘贴用户原文。
- [manifest](data/wildchat_content_v2/manifest.json)：数据 revision、API 页面 URL/响应 hash/字节数、tokenizer、模板、时间戳审计及结果 SHA。
- [256 行选择账本](data/wildchat_content_v2/selection_ledger.json)：包括未选及拒绝原因，不按模型效果选题。
- [无效 v1 的失败说明](data/wildchat_content_v1/INVALID.md)：保留，禁止使用。

### 预先固定的抽样规则

1. 仅检查 train split 的原始 row index `[0,256)`，保持原行序，不按任务或模型结果筛选。
2. 每会话选其前三个 user turn 中的最后一个，保留到该 user 为止的原样历史。少于三轮则选最后一轮。不是展开每一轮为独立请求。
3. 去除空文本、角色顺序异常、toxic 标记异常、API truncated cells 和超过 16,384 本地 Qwen3 模板 token 的整条请求；不截断、不退回更早 turn。
4. 取前 128 条 eligible，保留所有语言及重复内容；剩余行也进入选择账本。
5. 仅保存 `messages`、数据源/行号/会话 hash/turn ID、语言、轮数、溯源完成时间、token 数等；不保存 IP、hashed IP、浏览器 header、地理位置或 moderation 原始 payload。
6. `arrival_timestamp=null` 且 `arrival_kind=externally_controlled_not_original_trace`。不由 assistant timestamp 推算 user arrival，也不将其他 trace 的时间强行配对后称为真实生产语义。

通过三页 datasets-server API 获取，总计约 3.36 MB，下载前后分别核对 HF API revision 一致；API 本身不提供这里宣称的不可变 revision 选择，故另保留每页响应 SHA256。未保存含人口统计信息的原始 API payload，只保存脱敏派生数据。有效 JSONL SHA256：`11db13adb6ddedf4d52043b67b0fb6c0a235140f1bf8ac63710db4da162e7323`。

128 条包含 English 77、Chinese 18，其余 33 条为其他语言。模板 token 数范围 9–4,699，总计 57,656，按排序第 65 条的中位点为 152，按 `floor(.95*(N-1))` 的 P95 为 1,790。选中源行 0–130；69 条选第一轮、25 条第二轮、34 条第三轮。128 个 turn ID 均不同，完整 messages hash 有 120 个不同值：**8 条重复内容按冻结规则保留，不把它们视为独立语义样本**。本地目录权限 0700，数据文件 0600。此小窗口不是整体 WildChat 的代表性任务分布，也不是官方质量榜单。

CPU 后验检查：128 条全部经独立的“先 render 文本，再 tokenize”路径复算，token 数零差异；另在实际 vLLM 环境的 tokenizer 复算 128 条，零差异。6 项 CPU 单元测试通过。七条拒绝均为空历史文本，未因为模型输出丢题。

### 复现与 CPU 检查

```bash
cd /data1/workspace/jingzhe/LLM/LLM-Inference/experiments/ep_serving_workload_observation
/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -m unittest test_prepare_workloads.py
/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python prepare_workloads.py --output data/wildchat_content_reproduce
```

输出目录必须不存在，脚本拒绝覆盖。若远端 dataset revision 改变，新提取不再视为本轮完全相同数据；优先使用已冻结文件与 hash。现有环境中 Transformers 的 chat template 默认返回 `BatchEncoding`，不能用其 `len()` 当 token 数。修复明确使用 `return_dict=False`，并有回归测试。

## 候选真实形状/到达 trace：不含用户内容

| 来源 | 官方公开内容 | 能观察什么 | 不能声称什么 |
|---|---|---|---|
| [Mooncake FAST'25 traces](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) | Conversation、Tool/Agent 是线上小时采样，arrival 毫秒、输入/输出长度及 512-token block hash；另有单列 Synthetic/Poisson | 原始到达、长短形状、KV 前缀重用 | 未提供原始 text/token，不能重现原始语义和专家路由；Synthetic 不能称生产到达 |
| [BurstGPT 官方 v2](https://github.com/HPMLL/BurstGPT) | 时间、请求/回答 token 长度；新版本另有 Session ID、完整响应 elapsed time；CC-BY-4.0 | 突发性、请求长度、会话/完成特征 | elapsed time 不是 TTFT；仍无真实 prompt，不能仅按长度生成 token 后声称生产路由 |

本轮根实验可能另选新的官方 trace，以上只是来源区分，不表示已经下载或运行。各源保持独立，不把真实语义与另一来源的 arrival 拼接成所谓“完全真实”负载。

## 未选为服务 trace 的来源

[OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) 虽包含 `created_date` 和真实众包文本，但它是人写、人工标注的会话树，不是线上 LLM 推理服务请求日志。因此不使用其创建时间充当 EP 服务到达时间。
