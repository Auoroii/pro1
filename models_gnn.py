"""
图神经网络模型 - 用于Stage 2交互建模
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import logging

try:
    from torch_geometric.nn import GATv2Conv
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    print("Warning: torch_geometric not installed. GNN models will not be available.")


class InteractionGNN(nn.Module):
    """
    交互图神经网络，用于对话情感动态建模
    
    结构:
    1. 节点编码器: 使用预训练的MultiTaskEmotionClassifier提取特征
    2. GNN层: GATv2建模时序和交互依赖
    3. 分类器: 预测每个节点的情感
    """
    
    def __init__(self, config: Dict, node_encoder: nn.Module):
        """
        初始化InteractionGNN
        
        Args:
            config: 配置字典
            node_encoder: 预训练的节点编码器（MultiTaskEmotionClassifier）
        """
        super().__init__()
        
        if not TORCH_GEOMETRIC_AVAILABLE:
            raise ImportError("torch_geometric is required for InteractionGNN")
        
        self.config = config
        self.logger = logging.getLogger('InteractionGNN')
        
        # Stage 1: 节点编码器（预训练模型）
        self.node_encoder = node_encoder
        
        # 获取融合后的特征维度（优先从节点编码器暴露的属性）
        fusion_config = config['model_params']['fusion']
        fusion_dim = getattr(node_encoder, 'fusion_feature_dim', fusion_config['hidden_dims'][-1])
        
        # Stage 2: GNN层
        gnn_config = config['gnn_params']
        self.gnn_layers = nn.ModuleList()
        
        in_dim = fusion_dim
        for layer_idx in range(gnn_config['num_layers']):
            self.gnn_layers.append(
                GATv2Conv(
                    in_channels=in_dim,
                    out_channels=gnn_config['hidden_dim'],
                    heads=gnn_config['num_heads'],
                    dropout=gnn_config['dropout'],
                    concat=True  # 拼接多头输出
                )
            )
            in_dim = gnn_config['hidden_dim'] * gnn_config['num_heads']
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.ReLU(),
            nn.Dropout(gnn_config['dropout']),
            nn.Linear(in_dim // 2, config['model_params']['num_classes'])
        )
        
        # 是否冻结编码器
        if gnn_config.get('freeze_encoder', True):
            self.logger.info("Freezing node encoder parameters")
            for param in self.node_encoder.parameters():
                param.requires_grad = False
        
        self.logger.info(f"InteractionGNN initialized with {gnn_config['num_layers']} GNN layers")
    
    def extract_node_features(self, batch_data) -> torch.Tensor:
        """
        使用节点编码器提取特征
        
        Args:
            batch_data: PyG Data对象
            
        Returns:
            torch.Tensor: 节点特征 [num_nodes, feature_dim]
        """
        # 准备输入数据
        audio_features = batch_data.x_audio
        physio_features = batch_data.x_physio
        
        # 构造batch字典（适配原始模型的输入格式）
        batch = {
            'audio': audio_features,
            'physio': physio_features
        }
        
        # 提取特征（不计算梯度如果冻结）
        freeze_encoder = self.config['gnn_params'].get('freeze_encoder', True)
        
        with torch.set_grad_enabled(not freeze_encoder):
            # 调用节点编码器的特征提取方法
            if hasattr(self.node_encoder, 'extract_features'):
                node_features = self.node_encoder.extract_features(batch)
            else:
                # 如果没有extract_features方法，需要修改原始模型添加该方法
                raise NotImplementedError(
                    "Node encoder must implement extract_features() method. "
                    "Please add this method to MultiTaskEmotionClassifier."
                )
        
        return node_features
    
    def forward(self, batch_data, return_attention: bool = False):
        """
        前向传播
        
        Args:
            batch_data: PyG Data对象
            return_attention: 是否返回注意力权重
            
        Returns:
            Dict: 包含logits和可选的attention_weights
        """
        # Stage 1: 提取节点特征
        node_features = self.extract_node_features(batch_data)
        
        # Stage 2: 图传播
        x = node_features
        attention_weights = []
        
        for gnn_layer in self.gnn_layers:
            if return_attention:
                x, (edge_index, attn) = gnn_layer(
                    x, batch_data.edge_index, return_attention_weights=True
                )
                # keep both the connectivity and corresponding attention tensor for downstream visualization
                attention_weights.append((edge_index, attn))
            else:
                x = gnn_layer(x, batch_data.edge_index)
            
            x = F.relu(x)
        
        # Stage 3: 分类
        logits = self.classifier(x)
        
        result = {'logits': logits}
        if return_attention:
            result['attention_weights'] = attention_weights
        
        return result
    
    def get_loss(self, outputs: Dict, targets: torch.Tensor, loss_fn: nn.Module) -> Dict:
        """
        计算损失
        
        Args:
            outputs: 模型输出
            targets: 目标标签
            loss_fn: 损失函数
            
        Returns:
            Dict: 损失字典
        """
        logits = outputs['logits']
        loss = loss_fn(logits, targets)
        
        return {
            'total_loss': loss,
            'gnn_loss': loss
        }


def create_gnn_model(config: Dict, node_encoder: nn.Module) -> InteractionGNN:
    """
    创建GNN模型实例
    
    Args:
        config: 配置字典
        node_encoder: 预训练的节点编码器
        
    Returns:
        InteractionGNN: GNN模型
    """
    return InteractionGNN(config, node_encoder)
