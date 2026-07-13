# K-EmoCon 两阶段训练指南

## 概述

本项目支持两阶段训练策略，用于对话情感动态建模：

- **Stage 1**: 片段级特征预训练 - 学习单个5秒片段的多模态特征
- **Stage 2**: 图神经网络交互建模 - 学习10分钟对话中的情感交互关系

## 数据配置

### 关键参数（config.yaml）

```yaml
data_params:
  segment_duration: 5.0
  hop_duration: 2.5  # 50%重叠，10分钟对话约239个节点
  graph_window_size: 120  # 每个图窗口120个节点（约5分钟）
  graph_window_overlap: 80  # 窗口重叠80个节点

enable_gnn: false  # Stage 1设为false，Stage 2设为true
gnn_params:
  hidden_dim: 64
  num_layers: 2
  num_heads: 4
  dropout: 0.5
  freeze_encoder: true  # Stage 2冻结编码器
  modality_dropout: 0.2
  edge_hop: 3
```

## 使用步骤

### 1. 数据预处理

首先使用新的hop_duration重新生成特征：

```bash
# 重新生成Wav2Vec特征（50%重叠）
python preprocess_wav2vec_features.py --hop_duration 2.5

# 重新生成生理信号特征
python preprocess_physio_features.py --hop_duration 2.5
```

### 2. 生成会话索引

创建session_index.json文件，将散乱的片段按会话分组：

```bash
python generate_session_index.py \
    --data_dir /path/to/features \
    --output session_index.json
```

**文件命名要求**：
- 格式: `{session_id}_{speaker}_{segment_id}.npz`
- 示例: `S001_A_0001.npz`, `S001_B_0002.npz`

### 3. Stage 1 训练

训练片段级特征提取器：

```bash
# 只训练Stage 1
python train_two_stage.py --stage 1 --config config.yaml
```

输出：
- 模型保存在: `models/stage1_best_encoder.pth`
- 日志保存在: `logs/stage1_training.log`

### 4. Stage 2 训练

使用预训练编码器训练GNN：

```bash
# 只训练Stage 2
python train_two_stage.py \
    --stage 2 \
    --config config.yaml \
    --encoder_path models/stage1_best_encoder.pth
```

或者一次性运行两个阶段：

```bash
# 运行完整的两阶段训练
python train_two_stage.py --stage both --config config.yaml
```

输出：
- 模型保存在: `models/stage2_best_gnn.pth`
- 日志保存在: `logs/stage2_training.log`

## 数据量分析

### 10分钟对话的节点数

- **无重叠** (hop=5.0s): 600s / 5s = 120个节点
- **50%重叠** (hop=2.5s): (600-5) / 2.5 + 1 ≈ 239个节点

### 图窗口策略

为避免显存溢出，使用滑动窗口：

- 窗口大小: 120个节点（约5分钟）
- 窗口重叠: 80个节点（67%重叠）
- 步长: 40个节点（约1.7分钟）

一个10分钟对话（239个节点）会生成约 `(239-120)/40 + 1 ≈ 4` 个图窗口。

## 图结构

### 节点
每个节点代表一个5秒的音频/生理信号片段。

### 边类型

1. **时序边**: 同一说话人的相邻时刻 (t → t+1)
2. **交互边**: 不同说话人之间的双向连接

```python
# 边构建逻辑（edge_hop=3）
for i in range(num_nodes):
    for j in range(1, min(edge_hop + 1, num_nodes - i)):
        next_idx = i + j
        if speakers[i] == speakers[next_idx]:
            edges.append([i, next_idx])  # 时序边
        else:
            edges.append([i, next_idx])  # 交互边（双向）
            edges.append([next_idx, i])
```

## 模型架构

### Stage 1: MultiTaskEmotionClassifier
- 音频编码器: Wav2VecTransformerEncoder
- 生理编码器: HybridPhysioEncoder
- 融合层: FusionAttention
- 分类头: 多层MLP

### Stage 2: InteractionGNN
- 节点编码器: 预训练的MultiTaskEmotionClassifier（冻结）
- GNN层: GATv2Conv（2层，4头注意力）
- 分类头: MLP

## 可视化

### 提取注意力权重

```python
# 在推理时提取注意力权重
model.eval()
with torch.no_grad():
    outputs = model(batch_data, return_attention=True)
    attention_weights = outputs['attention_weights']

# attention_weights是一个列表，每个GNN层一个
# 可用于分析说话人之间的影响强度
```

### DNA交互图

使用注意力权重可视化情感交互：

```python
import matplotlib.pyplot as plt
import networkx as nx

# 构建图
G = nx.DiGraph()
for i, (src, dst) in enumerate(edge_index.t()):
    weight = attention_weights[0][i]  # 第一层的注意力
    G.add_edge(src.item(), dst.item(), weight=weight.item())

# 绘制
pos = nx.spring_layout(G)
nx.draw(G, pos, with_labels=True)
plt.savefig('interaction_graph.png')
```

## 依赖项

确保安装以下额外依赖：

```bash
pip install torch-geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
```

## 故障排除

### 1. FileNotFoundError: session_index.json

**问题**: 未生成会话索引文件

**解决**: 运行 `python generate_session_index.py`

### 2. 显存不足

**解决方案**:
- 减小 `graph_window_size` (120 → 80)
- 减小 `gnn_params.hidden_dim` (64 → 32)
- 减小 `gnn_params.num_heads` (4 → 2)

### 3. 节点编码器缺少extract_features方法

**问题**: 旧版本模型不支持特征提取

**解决**: 已在models.py中添加该方法，确保使用最新代码

## 性能预期

### Stage 1
- 训练时间: ~2-3小时（150 epochs）
- 验证准确率: ~85-90%

### Stage 2
- 训练时间: ~1-2小时（75 epochs）
- 验证准确率: ~88-93%（预期提升3-5%）

## 参考

- NNIME项目的两阶段训练实现
- 对话情绪动态建模研究计划
