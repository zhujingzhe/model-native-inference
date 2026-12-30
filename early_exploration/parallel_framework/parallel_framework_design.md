# 并行早期退出推理框架设计规范

## 1. 概述
本文档概述了利用早期退出（Logit Lens）和 CUDA 流的大型语言模型（LLM）并行推理框架的设计。目标是通过重叠“验证”阶段（当前 token 的深层计算）与“草稿”阶段（下一个 token 的浅层计算）来加速推理。

## 2. 核心架构

### 2.1 并行流
系统利用两个并发的 CUDA 流来执行模型层：
*   **流 A（验证流）**：负责在识别出早期退出点后，计算当前 token $T_i$ 剩余的深层网络。
*   **流 B（草稿流）**：负责基于 $T_i$ 早期退出的草稿预测，推测性地计算下一个 token $T_{i+1}$ 的浅层网络（直到退出点）。

### 2.2 非破坏性 KV 缓存 (简化版)
由于 Stream A 和 Stream B 操作不同的层（深层 vs 浅层）和不同的位置（$T_i$ vs $T_{i+1}$），它们可以直接写入同一个静态 KV 缓存，无需物理隔离。
*   **主 KV 缓存**：统一存储所有层的 KV。
*   **回滚机制**：
    *   **命中情况**：无需操作。$T_{i+1}$ 的浅层 KV 已经写入正确位置，直接保留。
    *   **未命中情况**：无需显式清除。下次重新计算 $T_{i+1}$ 时，正确的数据会直接覆盖掉错误位置的脏数据。

## 3. 执行工作流

### 阶段 1：串行执行（Token $T_i$ 开始）
1.  模型开始在默认流上按顺序计算 Token $T_i$ 的层。
2.  **早期退出检查**：在特定层（例如第 28 层），系统使用 Logit Lens（Head）检查中间隐藏状态的置信度。
3.  **触发条件**：如果 `max(softmax(logits)) > Threshold`（例如 0.99），则触发早期退出。
    *   设 `ExitLayer` 为当前层索引。
    *   设 `DraftToken` 为早期退出预测的 token ID。

### 阶段 2：并行执行（分叉）
触发早期退出后，执行分叉为两个流：

*   **流 A（验证 $T_i$）**：
    *   **输入**：$T_i$ 在 `ExitLayer` 的隐藏状态。
    *   **任务**：计算层 `ExitLayer + 1` 到 `FinalLayer`。
    *   **输出**：$T_i$ 的最终 logits -> `TrueToken`。
    *   **KV 动作**：写入主 KV 缓存中 $T_i$ 的深层部分（位置 $Pos_i$）。

*   **流 B（草稿 $T_{i+1}$）**：
    *   **输入**：`DraftToken` 的 Embedding。
    *   **任务**：计算层 `0` 到 `ExitLayer`。
    *   **输出**：$T_{i+1}$ 在 `ExitLayer` 的隐藏状态。
    *   **KV 动作**：
        *   从主 KV 缓存读取历史。
        *   写入主 KV 缓存中 $T_{i+1}$ 的浅层部分（位置 $Pos_{i+1}$）。
        *   **注意**：此时 $Pos_{i+1}$ 处的数据是“推测性”的。

### 阶段 3：同步与验证
1.  调用 `torch.cuda.synchronize()` 等待两个流完成。
2.  **验证**：比较 `TrueToken`（来自流 A）与 `DraftToken`（流 B 使用的）。

### 阶段 4：决议

#### 情况 A：命中（预测正确）
*   **条件**：`TrueToken == DraftToken`。
*   **状态更新**：
    *   流 B 的计算有效。
    *   **KV 状态**：保留 $Pos_{i+1}$ 处的 KV 数据。
    *   **下一步**：直接从 `ExitLayer + 1` 继续计算 $T_{i+1}$（使用流 B 的输出作为输入）。

#### 情况 B：未命中（预测错误）
*   **条件**：`TrueToken != DraftToken`。
*   **状态更新**：
    *   流 B 的计算无效。
    *   **KV 状态**：$Pos_{i+1}$ 处的数据变为“脏数据”，但在逻辑上被忽略。
    *   **下一步**：使用正确的 `TrueToken`，从第 0 层重新开始计算 $T_{i+1}$。新计算会覆盖 $Pos_{i+1}$ 处的脏数据。

## 4. 数据流图

```mermaid
graph TD
    Start[开始 Token Ti] --> Serial[串行执行: 层 0 到 K]
    Serial --> Check{置信度 > 0.99?}
    
    Check -- 否 --> Continue[继续串行直到结束]
    Continue --> NextToken[下一个 Token Ti+1]
    
    Check -- 是 --> Fork[分叉流]
    
    subgraph 并行区域
        direction LR
        StreamA[流 A: 验证 Ti] -->|层 K+1 到 N| FinalTi[最终 Token Ti]
        StreamB[流 B: 草稿 Ti+1] -->|层 0 到 K| DraftHidden[隐藏状态 Ti+1]
    end
    
    Fork --> StreamA
    Fork --> StreamB
    
    FinalTi --> Sync[同步]
    DraftHidden --> Sync
    
    Sync --> Verify{最终 Ti == 草稿 Ti?}
    
    Verify -- 是 (命中) --> Merge[合并 KV 缓存]
    Merge --> Resume[从层 K+1 恢复 Ti+1]
    
    Verify -- 否 (未命中) --> Discard[丢弃草稿]
    Discard --> Restart[从层 0 重启 Ti+1]
```

## 5. 实现细节

### 5.1 KV 缓存管理 (简化)
*   **直接写入**：Stream B 直接写入主 KV 缓存的 $Pos_{i+1}$ 位置。
*   **覆盖更新**：由于 `StaticKVCache` 是预分配的，写入操作本质上是 `tensor[pos] = new_value`。如果预测错误，下次正确的计算会再次执行 `tensor[pos] = correct_value`，自然覆盖。

### 5.2 CUDA 流安全
*   确保流 A 在流 B 读取时不会原地修改 `past_key_values`。
*   由于流 B 读取层 `0..K` 而流 A 写入层 `K+1..N`，只要 KV 缓存实现为张量列表（每层一个），在 *相同* 张量索引上就没有读后写风险。

