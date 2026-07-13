import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import os
from typing import Dict, List, Tuple, Optional, Union, Any
import traceback
import math
import logging
import numpy as np

try:
    from torch_geometric.nn import GATv2Conv
except ImportError:
    print("Warning: torch_geometric not installed. InteractionGNN will not work.")


class PositionalEncoding(nn.Module):
    """位置编码层，给Transformer输入添加位置信息"""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x):
        if x.dim() == 3 and x.size(0) != self.pe.size(0):
            x = x + self.pe.transpose(0, 1)[:, :x.size(1), :]
        else:
            x = x + self.pe[:x.size(0), :, :]

        return self.dropout(x)


class Wav2VecTransformerEncoder(nn.Module):
    """
    Wav2Vec特征的Transformer编码器 - 适配K-EmoCon数据集
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 2,
                 num_heads: int = 8, dropout: float = 0.1):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = hidden_dim

        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout)

        encoder_layers = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layers,
            num_layers=num_layers
        )

        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask=None) -> torch.Tensor:
        """前向传播函数，带全填充mask防护"""
        batch_size = x.size(0)

        if x.dim() == 2:
            x = x.unsqueeze(1)
        seq_len = x.size(1)

        x = self.input_projection(x)
        x = self.pos_encoder(x)

        src_key_padding_mask = None
        original_mask = None
        if attention_mask is not None:
            original_mask = attention_mask
            if attention_mask.size(1) != seq_len:
                if seq_len > attention_mask.size(1):
                    pad_len = seq_len - attention_mask.size(1)
                    attention_mask = F.pad(attention_mask, (0, pad_len))
                else:
                    attention_mask = attention_mask[:, :seq_len]
            src_key_padding_mask = (attention_mask == 0)

        if src_key_padding_mask is not None:
            all_padding = src_key_padding_mask.all(dim=1)
            if all_padding.any():
                src_key_padding_mask = src_key_padding_mask.clone()
                src_key_padding_mask[all_padding, 0] = False

        x = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)

        if original_mask is not None:
            if original_mask.size(1) != seq_len:
                if seq_len > original_mask.size(1):
                    pad_len = seq_len - original_mask.size(1)
                    original_mask = F.pad(original_mask, (0, pad_len))
                else:
                    original_mask = original_mask[:, :seq_len]

            weights_mask = original_mask.float().unsqueeze(-1)
            num_actual_tokens = weights_mask.sum(dim=1)
            num_actual_tokens = torch.clamp(num_actual_tokens, min=1.0)
            x = (x * weights_mask).sum(dim=1) / num_actual_tokens
        else:
            x = torch.mean(x, dim=1)

        x = self.layer_norm(x)
        x = self.dropout(x)

        return x


# 为了向后兼容，保留AudioEncoder别名
AudioEncoder = Wav2VecTransformerEncoder


class PhysioEncoder(nn.Module):
    """
    增强版生理信号编码器 - 适配K-EmoCon数据集的4种生理信号

    包含信号特定CNN提取器、双向LSTM+注意力机制、双重特征融合
    支持: BVP, EDA, TEMP, ECG
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int,
                 dropout: float, bidirectional: bool = True):
        super().__init__()

        # K-EmoCon有4种生理信号：BVP, EDA, TEMP, ECG
        self.input_dim = input_dim  # 4
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
        self.num_layers = num_layers

        # 信号特定CNN提取器 - 针对不同生理信号的特性设计不同的卷积核
        self.signal_extractors = nn.ModuleDict({
            'bvp': nn.Sequential(
                # BVP血容积脉搏波，需要捕获心率变化
                nn.Conv1d(1, 16, kernel_size=3, padding=1),
                nn.BatchNorm1d(16),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Conv1d(16, 32, kernel_size=3, padding=1),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5)
            ),
            'eda': nn.Sequential(
                # EDA皮肤电反应，变化较慢，使用较大核
                nn.Conv1d(1, 16, kernel_size=7, padding=3),
                nn.BatchNorm1d(16),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Conv1d(16, 32, kernel_size=5, padding=2),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5)
            ),
            'temp': nn.Sequential(
                # TEMP皮肤温度，变化非常缓慢，使用大核
                nn.Conv1d(1, 16, kernel_size=9, padding=4),
                nn.BatchNorm1d(16),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Conv1d(16, 32, kernel_size=7, padding=3),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5)
            ),
            'ecg': nn.Sequential(
                # ECG心电图，需要较小的核来捕获QRS波等快速变化
                nn.Conv1d(1, 16, kernel_size=3, padding=1),
                nn.BatchNorm1d(16),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Conv1d(16, 32, kernel_size=3, padding=1),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5)
            )
        })

        # CNN特征的输出维度：4个信号 * 32个特征 = 128
        cnn_feature_dim = 32 * 4  # = 128

        # 双向LSTM编码器
        lstm_hidden_size = cnn_feature_dim // 2 if bidirectional else cnn_feature_dim

        self.lstm = nn.LSTM(
            input_size=cnn_feature_dim,
            hidden_size=lstm_hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )

        # LSTM输出维度
        lstm_output_dim = cnn_feature_dim  # = 128

        # 注意力机制组件
        self.tanh = nn.Tanh()
        self.context_vector = nn.Parameter(torch.randn(1, lstm_output_dim, 1))

        # 双重特征融合：CNN特征 + LSTM注意力特征
        total_feature_dim = cnn_feature_dim + lstm_output_dim  # = 128 + 128 = 256

        # 特征融合网络
        self.fusion_network = nn.Sequential(
            nn.Linear(total_feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.output_dim = hidden_dim

        # 最终输出投影层
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5)
        )

    def attention_layer(self, lstm_out: torch.Tensor) -> torch.Tensor:
        """应用注意力机制到LSTM输出"""
        batch_size = lstm_out.size(0)
        context_vector = self.context_vector.expand(batch_size, -1, -1)

        att_score = torch.bmm(self.tanh(lstm_out), context_vector)
        att_weight = F.softmax(att_score, dim=1)

        attended_output = torch.bmm(lstm_out.transpose(1, 2), att_weight).squeeze(dim=-1)
        attended_output = self.tanh(attended_output)

        return attended_output

    def extract_cnn_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        使用信号特定CNN提取器提取特征
        Args:
            x: 生理信号张量 (batch_size, time_steps, 4) - BVP, EDA, TEMP, ECG

        Returns:
            torch.Tensor: CNN特征 (batch_size, cnn_feature_dim)
        """
        batch_size, seq_len, num_channels = x.shape
        cnn_features = []

        # 为每个信号通道分别提取特征
        signal_names = ['bvp', 'eda', 'temp', 'ecg']
        for i, signal_name in enumerate(signal_names):
            # 提取单个信号通道
            signal_data = x[:, :, i].unsqueeze(1)

            # 通过对应的CNN提取器
            cnn_feat = self.signal_extractors[signal_name](signal_data)

            # 全局平均池化生成固定维度特征
            cnn_feat = F.adaptive_avg_pool1d(cnn_feat, 1).squeeze(-1)
            cnn_features.append(cnn_feat)

        # 连接所有信号的CNN特征
        combined_cnn_features = torch.cat(cnn_features, dim=1)  # [batch_size, 128]

        return combined_cnn_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        Args:
            x: 生理信号张量 (batch_size, time_steps, 4) - BVP, EDA, TEMP, ECG

        Returns:
            torch.Tensor: (batch_size, output_dim) 编码后的特征
        """
        batch_size, seq_len, num_channels = x.shape

        # 1. CNN特征提取 - 全局特征
        cnn_features = self.extract_cnn_features(x)  # [batch_size, 128]

        # 2. LSTM编码 + 注意力机制
        lstm_seq_len = 5
        cnn_features_seq = cnn_features.unsqueeze(1).repeat(1, lstm_seq_len, 1)

        # 通过LSTM处理
        lstm_out, (h_n, c_n) = self.lstm(cnn_features_seq)

        # 应用注意力机制
        lstm_features = self.attention_layer(lstm_out)  # [batch_size, 128]

        # 3. 双重特征融合：CNN + LSTM
        combined_features = torch.cat([cnn_features, lstm_features], dim=1)  # [batch_size, 256]

        # 通过融合网络
        fused_features = self.fusion_network(combined_features)  # [batch_size, hidden_dim]

        # 最终输出投影
        output = self.output_projection(fused_features)  # [batch_size, hidden_dim]

        return output


class FusionAttention(nn.Module):
    """
    增强型融合注意力模块

    结合跨模态注意力和门控机制，更有效地融合音频和生理特征。
    """

    def __init__(self, audio_dim: int, physio_dim: int, hidden_att_dim: int = 64, output_dim: Optional[int] = None,
                 cross_modal_heads: int = 4, gate_init: float = 0.5):
        super().__init__()
        self.audio_dim = audio_dim
        self.physio_dim = physio_dim

        # 确定投影后的音频维度和公共维度
        if audio_dim != physio_dim:
            self.audio_proj = nn.Linear(audio_dim, physio_dim)
            projected_audio_dim = physio_dim
            self.common_dim = physio_dim
        else:
            self.audio_proj = None
            projected_audio_dim = audio_dim
            self.common_dim = audio_dim

        # 特征投影层 - 用于跨模态注意力
        self.audio_attn_proj = nn.Linear(self.common_dim, hidden_att_dim)
        self.physio_attn_proj = nn.Linear(physio_dim, hidden_att_dim)

        # 跨模态注意力 - 音频增强生理特征
        self.cross_attn_a2p = nn.MultiheadAttention(
            embed_dim=hidden_att_dim,
            num_heads=cross_modal_heads,
            batch_first=True,
            dropout=0.1
        )

        # 跨模态注意力 - 生理增强音频特征
        self.cross_attn_p2a = nn.MultiheadAttention(
            embed_dim=hidden_att_dim,
            num_heads=cross_modal_heads,
            batch_first=True,
            dropout=0.1
        )

        # 特征增强后的投影
        self.enhanced_audio_proj = nn.Linear(hidden_att_dim, self.common_dim)
        self.enhanced_physio_proj = nn.Linear(hidden_att_dim, physio_dim)

        # 融合门控
        self.gate_audio = nn.Parameter(torch.tensor(gate_init))
        self.gate_physio = nn.Parameter(torch.tensor(gate_init))

        # 注意力分数计算网络 - 用于最终融合
        self.attention_network = nn.Sequential(
            nn.Linear(self.common_dim * 2, hidden_att_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_att_dim, 2)
        )

        # 层归一化
        self.norm_audio = nn.LayerNorm(self.common_dim)
        self.norm_physio = nn.LayerNorm(physio_dim)

        # 输出投影层（可选）
        self.output_projection = None
        if output_dim is not None and output_dim != self.common_dim:
            self.output_projection = nn.Linear(self.common_dim, output_dim)
        elif output_dim is None:
            output_dim = self.common_dim

        self.output_dim = output_dim

    def forward(self, audio_feat: torch.Tensor, physio_feat: torch.Tensor) -> Union[
        torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        前向传播

        Args:
            audio_feat: 音频特征 (batch_size, audio_dim)
            physio_feat: 生理特征 (batch_size, physio_dim)

        Returns:
            融合后的特征 (batch_size, output_dim) 和融合权重 (batch_size, 2)
        """
        batch_size = audio_feat.size(0)

        # 如果需要，将音频特征投影到与生理特征相同的维度
        if self.audio_proj is not None:
            audio_feat = self.audio_proj(audio_feat)

        # 1. 投影到注意力空间
        audio_attn = self.audio_attn_proj(audio_feat)
        physio_attn = self.physio_attn_proj(physio_feat)

        # 添加序列维度用于注意力机制
        audio_seq = audio_attn.unsqueeze(1)
        physio_seq = physio_attn.unsqueeze(1)

        # 2. 跨模态注意力：音频增强生理特征
        enhanced_physio, _ = self.cross_attn_a2p(
            query=physio_seq,
            key=audio_seq,
            value=audio_seq
        )

        # 3. 跨模态注意力：生理增强音频特征
        enhanced_audio, _ = self.cross_attn_p2a(
            query=audio_seq,
            key=physio_seq,
            value=physio_seq
        )

        # 压缩序列维度并投影回原始维度
        enhanced_audio = enhanced_audio.squeeze(1)
        enhanced_physio = enhanced_physio.squeeze(1)

        enhanced_audio = self.enhanced_audio_proj(enhanced_audio)
        enhanced_physio = self.enhanced_physio_proj(enhanced_physio)

        # 4. 残差连接和归一化
        enhanced_audio = audio_feat + enhanced_audio
        enhanced_physio = physio_feat + enhanced_physio

        enhanced_audio = self.norm_audio(enhanced_audio)
        enhanced_physio = self.norm_physio(enhanced_physio)

        # 5. 计算模态融合权重
        combined_feat = torch.cat((enhanced_audio, enhanced_physio), dim=1)
        scores = self.attention_network(combined_feat)
        weights = F.softmax(scores, dim=1)

        # 分别获取音频和生理信号的权重
        w_audio = weights[:, 0].unsqueeze(1)
        w_physio = weights[:, 1].unsqueeze(1)

        # 6. 加权求和
        fused_feat = w_audio * enhanced_audio + w_physio * enhanced_physio

        # 7. 可选的输出投影
        if self.output_projection is not None:
            fused_feat = self.output_projection(fused_feat)

        return fused_feat, weights


class FusionNetwork(nn.Module):
    """多模态特征融合网络"""

    def __init__(self, audio_dim: int, physio_dim: int, hidden_dims: List[int],
                 num_classes: int, dropout: float = 0.3,
                 use_attention: bool = True, attention_hidden_dim: int = 64,
                 cross_modal_heads: int = 2, gate_init: float = 0.5):
        super().__init__()

        self.use_attention = use_attention

        if use_attention:
            # 使用融合注意力模块
            self.fusion_attention = FusionAttention(
                audio_dim=audio_dim,
                physio_dim=physio_dim,
                hidden_att_dim=attention_hidden_dim,
                output_dim=None,  # 使用common_dim作为输出
                cross_modal_heads=cross_modal_heads,
                gate_init=gate_init
            )
            fusion_output_dim = self.fusion_attention.output_dim
        else:
            # 简单拼接
            fusion_output_dim = audio_dim + physio_dim

        self.feature_dim = fusion_output_dim

        # 分类头
        layers = []
        input_dim = fusion_output_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, num_classes))

        self.classifier = nn.Sequential(*layers)

    def forward(self, audio_feat: torch.Tensor, physio_feat: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            audio_feat: 音频特征 (batch_size, audio_dim)
            physio_feat: 生理特征 (batch_size, physio_dim)

        Returns:
            分类logits (batch_size, num_classes)
        """
        if self.use_attention:
            fused_feat, _ = self.fusion_attention(audio_feat, physio_feat)
        else:
            fused_feat = torch.cat([audio_feat, physio_feat], dim=1)

        logits = self.classifier(fused_feat)

        return logits


class KemoMultiTaskEmotionClassifier(nn.Module):
    """
    K-EmoCon多任务情感分类模型 - 精简版，对齐NNIME架构

    支持：
    1. 多模态分类（音频+生理信号）
    2. 单模态分类（仅生理信号）
    """

    def __init__(self, config: Dict):
        super().__init__()

        self.config = config
        model_params = config.get('model_params', {})

        # 提取配置参数
        audio_config = model_params.get('audio_encoder', {})
        physio_config = model_params.get('physio_encoder', {})
        fusion_config = model_params.get('fusion', {})
        physio_only_config = model_params.get('physio_only', {})

        self.num_classes = model_params.get('num_classes', 4)

        # 音频编码器 (Wav2Vec Transformer)
        self.audio_encoder = Wav2VecTransformerEncoder(
            input_dim=audio_config.get('input_dim', 768),
            hidden_dim=audio_config.get('hidden_dim', 256),
            num_layers=audio_config.get('num_layers', 2),
            num_heads=audio_config.get('num_heads', 8),
            dropout=audio_config.get('dropout', 0.3)
        )

        # 生理信号编码器 (4通道: BVP, EDA, TEMP, ECG)
        self.physio_encoder = PhysioEncoder(
            input_dim=physio_config.get('input_dim', 4),
            hidden_dim=physio_config.get('hidden_dim', 64),
            num_layers=physio_config.get('num_layers', 3),
            dropout=physio_config.get('dropout', 0.3),
            bidirectional=physio_config.get('bidirectional', True)
        )

        # 多模态融合网络
        self.fusion_network = FusionNetwork(
            audio_dim=self.audio_encoder.output_dim,
            physio_dim=self.physio_encoder.output_dim,
            hidden_dims=fusion_config.get('hidden_dims', [384, 192, 128]),
            num_classes=self.num_classes,
            dropout=fusion_config.get('dropout', 0.3),
            use_attention=fusion_config.get('use_attention', True),
            attention_hidden_dim=fusion_config.get('attention_hidden_dim', 64),
            cross_modal_heads=fusion_config.get('cross_modal_heads', 2),
            gate_init=fusion_config.get('gate_init', 0.5)
        )
        self.fusion_feature_dim = getattr(self.fusion_network, 'feature_dim',
                                          fusion_config.get('hidden_dims', [384, 192, 128])[-1])

        # 单模态分类头（仅生理信号）
        physio_only_hidden = physio_only_config.get('hidden_dims', [256, 128, 64])
        physio_only_dropout = physio_only_config.get('dropout', 0.3)

        layers = []
        input_dim = self.physio_encoder.output_dim

        for hidden_dim in physio_only_hidden:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(physio_only_dropout)
            ])
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, self.num_classes))

        self.physio_only_classifier = nn.Sequential(*layers)

    def forward(self, audio: Optional[torch.Tensor], physio: torch.Tensor,
                audio_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            audio: 音频特征 (batch_size, seq_len, 768) 或 None
            physio: 生理信号 (batch_size, time_steps, 4)
            audio_mask: 音频掩码 (batch_size, seq_len) 或 None

        Returns:
            Dict包含:
                - multimodal_logits: 多模态分类logits (如果有音频)
                - unimodal_physio_logits: 单模态生理信号分类logits
        """
        outputs = {}

        # 编码生理信号
        physio_features = self.physio_encoder(physio)

        # 单模态分类（仅生理信号）
        outputs['unimodal_physio_logits'] = self.physio_only_classifier(physio_features)

        # 如果有音频，进行多模态分类
        if audio is not None:
            # 编码音频
            audio_features = self.audio_encoder(audio, attention_mask=audio_mask)

            # 多模态融合和分类
            outputs['multimodal_logits'] = self.fusion_network(audio_features, physio_features)

        return outputs

    def extract_features(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Stage 2使用：提取融合后的表示而非分类logits"""
        physio = batch.get('physio')
        audio = batch.get('audio')
        audio_mask = batch.get('audio_mask')

        if physio is None:
            raise ValueError("batch 中缺少 physio 张量，无法提取特征")

        # 确保维度符合编码器要求
        if physio.dim() == 2:
            physio = physio.unsqueeze(0)

        physio_features = self.physio_encoder(physio)

        if audio is None:
            # 只有生理特征的情况
            return physio_features

        if audio.dim() == 2:
            audio = audio.unsqueeze(0)

        audio_features = self.audio_encoder(audio, attention_mask=audio_mask)

        if getattr(self.fusion_network, 'use_attention', False):
            fused_feat, _ = self.fusion_network.fusion_attention(audio_features, physio_features)
        else:
            fused_feat = torch.cat([audio_features, physio_features], dim=1)

        return fused_feat


class FocalLoss(nn.Module):
    """Focal Loss用于处理类别不平衡"""

    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def create_model(config: Dict) -> nn.Module:
    """根据配置创建Stage 1或Stage 2模型实例"""
    enable_gnn = config.get('enable_gnn', False)

    if enable_gnn:
        from models_gnn import create_gnn_model

        logger = logging.getLogger('kemo_model')
        node_encoder = KemoMultiTaskEmotionClassifier(config)

        pretrained_path = config.get('pretrained_node_encoder_path', '')
        if pretrained_path and os.path.exists(pretrained_path):
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            missing = node_encoder.load_state_dict(state_dict, strict=False)

            if logger:
                logger.info(f"成功加载预训练编码器: {pretrained_path}")
                if missing.missing_keys:
                    logger.debug(f"缺失权重: {missing.missing_keys}")
                if missing.unexpected_keys:
                    logger.debug(f"多余权重: {missing.unexpected_keys}")
        else:
            if logger:
                logger.warning(f"未找到预训练编码器权重: {pretrained_path}")

        return create_gnn_model(config, node_encoder)

    return KemoMultiTaskEmotionClassifier(config)


def create_loss_function(config: Dict) -> nn.Module:
    """创建损失函数"""
    use_focal_loss = config.get('use_focal_loss', False)

    if use_focal_loss:
        gamma = config.get('focal_loss_gamma', 2.0)
        return FocalLoss(gamma=gamma)
    else:
        # 使用标准交叉熵损失
        loss_config = config.get('training_params', {}).get('loss', {})
        class_weights = loss_config.get('params', {}).get('class_weights', None)

        if class_weights is not None:
            class_weights = torch.tensor(class_weights, dtype=torch.float32)

        return nn.CrossEntropyLoss(weight=class_weights)


if __name__ == "__main__":
    # 测试模型
    import yaml

    config = {
        'model_params': {
            'num_classes': 4,
            'audio_encoder': {
                'input_dim': 768,
                'hidden_dim': 256,
                'num_layers': 2,
                'num_heads': 8,
                'dropout': 0.3
            },
            'physio_encoder': {
                'input_dim': 4,
                'hidden_dim': 64,
                'num_layers': 3,
                'dropout': 0.3,
                'bidirectional': True
            },
            'fusion': {
                'audio_dim': 256,
                'physio_dim': 64,
                'hidden_dims': [384, 192, 128],
                'dropout': 0.3,
                'use_attention': True,
                'attention_hidden_dim': 64,
                'cross_modal_heads': 2,
                'gate_init': 0.5
            },
            'physio_only': {
                'hidden_dims': [256, 128, 64],
                'dropout': 0.3
            }
        }
    }

    model = create_model(config)

    # 测试前向传播
    batch_size = 4
    audio = torch.randn(batch_size, 250, 768)  # Wav2Vec特征
    physio = torch.randn(batch_size, 20, 4)  # 4通道生理信号
    audio_mask = torch.ones(batch_size, 250, dtype=torch.bool)

    outputs = model(audio, physio, audio_mask)

    print("模型输出:")
    print(f"多模态logits形状: {outputs['multimodal_logits'].shape}")
    print(f"单模态logits形状: {outputs['unimodal_physio_logits'].shape}")
    print("模型测试完成！")
