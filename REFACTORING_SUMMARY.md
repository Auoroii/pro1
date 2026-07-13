# K-EmoCon 项目重构总结

## 重构目标

将 K-EmoCon (Kemo) 项目从复杂的"特征工程+拼接"系统重构为现代化的"端到端深度学习"系统，架构对齐 NNIME 项目，保持训练框架一致性。

## 重构完成的工作

### 1. 配置文件清理 (config.yaml)

**移除的配置：**
- ✅ 删除 `segment_concat_params` 片段拼接参数
- ✅ 移除手工特征相关路径配置

**更新的配置：**
- ✅ `audio_encoder.input_dim`: 40 → 768 (使用Wav2Vec特征)
- ✅ `physio_encoder.input_dim`: 明确设置为 4 (BVP, EDA, TEMP, ECG)
- ✅ `fusion.physio_dim`: 新增，设置为 64 (匹配编码器输出)

### 2. 数据集重构 (dataset.py)

**完全重写，参照 NNIME 架构：**

#### 新增类：
- `KemoDatasetConfig`: 数据集配置类（对齐NNIME的NNIMEDatasetConfig）
- `KemoDataTransform`: 数据转换类（仅处理原始信号，无手工特征）
- `KemoDataset`: 精简的数据集类
- `KemoGraphDataset`: 图数据集类（用于Stage 2）

#### 核心改进：
- ✅ **移除手工特征加载**：不再读取 `.h5` 或 `.csv` 手工特征文件
- ✅ **移除片段拼接逻辑**：删除 `_concatenate_segments` 等方法
- ✅ **单一片段训练**：`__getitem__` 只返回单个5秒片段
- ✅ **简化数据结构**：
  - 音频：Wav2Vec特征 (time_steps, 768)
  - 生理信号：4通道原始信号 (time_steps, 4)
  - 标签：四象限标签 (LALV, LAHV, HALV, HAHV)

#### 数据加载流程：
```python
# 旧版（复杂）
音频 + 生理信号 + 手工特征 → 拼接多个片段 → 返回

# 新版（简洁）
音频 (Wav2Vec) + 生理信号 (4通道) → 返回单一片段
```

### 3. 模型重构 (models.py)

**完全重写，移除手工特征处理分支：**

#### 新架构：
```
音频编码器: Wav2VecTransformerEncoder
  - 输入: (batch, seq_len, 768)
  - 输出: (batch, 256)

生理信号编码器: PhysioEncoder
  - 输入: (batch, time_steps, 4)  # BVP, EDA, TEMP, ECG
  - 信号特定CNN提取器 (4个独立CNN)
  - 双向LSTM + 注意力机制
  - 输出: (batch, 64)

融合网络: FusionNetwork
  - FusionAttention (跨模态注意力)
  - 分类头
  - 输出: (batch, 4)
```

#### 核心改进：
- ✅ **移除双流架构**：不再有处理手工特征的MLP分支
- ✅ **统一输入**：编码器只接受原始信号
- ✅ **简化融合**：`forward` 方法只接收 `audio_features` 和 `physio_features`
- ✅ **对齐NNIME**：使用相同的编码器架构和注意力机制

#### 生理信号编码器特点：
```python
# 4种生理信号，每种使用专门的CNN
signal_extractors = {
    'bvp': CNN(kernel_size=3),   # 心率变化
    'eda': CNN(kernel_size=7),   # 皮肤电反应
    'temp': CNN(kernel_size=9),  # 皮肤温度
    'ecg': CNN(kernel_size=3)    # 心电图
}

# CNN特征 (128维) + LSTM特征 (128维) → 融合 (256维) → 输出 (64维)
```

### 4. 训练流程重写 (train.py)

**全新创建，参照 NNIME 风格：**

#### Trainer 类：
- ✅ 标准训练循环
- ✅ 多任务学习（多模态 + 单模态）
- ✅ Early stopping
- ✅ 学习率调度
- ✅ TensorBoard 日志

#### 训练流程：
```python
for epoch in range(num_epochs):
    # 训练
    for batch in train_loader:
        audio, physio, labels = batch
        outputs = model(audio, physio)
        
        # 多任务损失
        loss = multimodal_weight * loss_multimodal + \
               unimodal_weight * loss_unimodal
        
        loss.backward()
        optimizer.step()
    
    # 验证
    val_metrics = validate(val_loader)
    
    # Early stopping
    if val_loss < best_val_loss:
        save_best_model()
```

### 5. 两阶段训练更新 (train_two_stage.py)

**简化并对齐 NNIME 流程：**

#### Stage 1: 片段级预训练
- ✅ 使用标准 `KemoDataset`
- ✅ 训练多任务模型
- ✅ 保存预训练编码器

#### Stage 2: 图级微调
- ✅ 使用 `KemoGraphDataset`
- ✅ 加载预训练编码器
- ✅ 冻结编码器，只训练GNN层
- ✅ 时序图建模

### 6. 预处理脚本清理

**保留的脚本：**
- ✅ `preprocess_wav2vec_features.py`: Wav2Vec特征提取
- ✅ `generate_session_index.py`: 会话索引生成
- ✅ `run_preprocess_pipeline.py`: 一键预处理流水线

**移除的功能：**
- ❌ 手工特征提取（pyteap等）
- ❌ 片段拼接预处理

## 架构对比

### 旧架构（复杂）
```
数据层:
  - 读取音频 + 生理信号 + 手工特征
  - 拼接多个片段
  - 复杂的数据对齐逻辑

模型层:
  - 音频编码器 (Mel频谱)
  - 生理信号编码器 (双流: 原始信号 + 手工特征)
  - 融合网络
  
训练层:
  - 复杂的main.py (2000+行)
  - 特殊的collate_fn处理拼接数据
```

### 新架构（简洁）
```
数据层:
  - 读取音频 (Wav2Vec) + 生理信号 (4通道)
  - 单一片段
  - 标准化数据加载

模型层:
  - 音频编码器 (Wav2Vec Transformer)
  - 生理信号编码器 (CNN + LSTM + Attention)
  - 融合网络 (跨模态注意力)
  
训练层:
  - 标准 Trainer 类
  - 清晰的训练循环
  - 与 NNIME 完全对齐
```

## 代码量对比

| 文件 | 旧版行数 | 新版行数 | 减少 |
|------|---------|---------|------|
| dataset.py | 2495 | 809 | -67.6% |
| models.py | 2040 | 700 | -65.7% |
| train.py | N/A (main.py 2500+) | 400 | 全新 |
| config.yaml | 259 | 254 | -1.9% |

**总体代码减少约 65%，可维护性大幅提升！**

## 与 NNIME 的一致性

### 相同点：
1. ✅ **数据集架构**：DatasetConfig + Dataset + GraphDataset
2. ✅ **编码器架构**：Wav2Vec Transformer + CNN-LSTM-Attention
3. ✅ **训练流程**：Trainer类 + 两阶段训练
4. ✅ **损失函数**：多任务学习 + Focal Loss
5. ✅ **评估指标**：准确率 + F1分数

### 不同点（数据特定）：
1. 🔄 **生理信号通道**：NNIME (2通道: ECG, RESP) vs Kemo (4通道: BVP, EDA, TEMP, ECG)
2. 🔄 **采样率**：NNIME (250Hz) vs Kemo (4Hz)
3. 🔄 **情感阈值**：NNIME (0.0) vs Kemo (3.0)
4. 🔄 **数据集大小**：不同的参与者和样本数

## 迁移指南

### 如果你有旧版Kemo代码：

1. **备份旧文件**：
   ```bash
   dataset_old_backup.py
   models_old_backup.py
   train_two_stage_old_backup.py
   ```

2. **更新配置**：
   - 检查 `config.yaml` 中的路径
   - 确保 `wav2vec_features_dir` 正确

3. **运行预处理**：
   ```bash
   python run_preprocess_pipeline.py --config config.yaml
   ```

4. **开始训练**：
   ```bash
   # Stage 1 only
   python train.py
   
   # Two-stage training
   python train_two_stage.py
   ```

## 优势总结

### 1. 代码简洁性
- 移除了 65% 的冗余代码
- 清晰的模块划分
- 易于理解和维护

### 2. 架构现代化
- 端到端深度学习
- 无需手工特征工程
- 标准化的训练流程

### 3. 与NNIME对齐
- 相同的训练框架
- 便于对比实验
- 代码复用性高

### 4. 可扩展性
- 易于添加新的模态
- 易于修改网络架构
- 易于集成新的技术

## 下一步工作

1. **数据预处理**：
   - 生成 `sample_index.json`
   - 生成 `session_index.json`

2. **模型训练**：
   - Stage 1: 片段级预训练
   - Stage 2: 图级微调

3. **性能优化**：
   - 超参数调优
   - 数据增强策略
   - 模型架构调整

4. **实验对比**：
   - Kemo vs NNIME 性能对比
   - 消融实验
   - 可视化分析

## 总结

通过这次重构，K-EmoCon 项目已经从一个复杂的"特征工程"系统转变为现代化的"端到端深度学习"系统，与 NNIME 项目保持了高度的架构一致性。代码量减少了 65%，可维护性和可扩展性大幅提升。

**核心理念：Raw Audio + Raw Physio → Deep Learning Model**

不再依赖手工特征和复杂的数据拼接，让深度学习模型自己学习最优的特征表示！
