import os
import yaml
import json
import torch
import numpy as np
import pandas as pd
import traceback
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from torch.utils.data import DataLoader
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns
from tensorboardX import SummaryWriter
from datetime import datetime
import logging
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import KFold, StratifiedKFold
from models import KemoMultiTaskEmotionClassifier, FocalLoss, create_model, create_loss_function
from dataset import KemoDataset, KemoDatasetConfig, KemoDataTransform, create_data_loaders
import time
from collections import defaultdict
from tqdm import tqdm
import torch.nn.functional as F
import copy


def setup_logging(log_dir: str, experiment_name: str) -> logging.Logger:
    """设置日志"""
    os.makedirs(log_dir, exist_ok=True)

    log_file = os.path.join(log_dir, f'{experiment_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    logger = logging.getLogger('kemo_train')
    return logger


class Trainer:
    """K-EmoCon训练器 - 精简版，对齐NNIME架构"""

    def __init__(self, config: Dict, logger: logging.Logger):
        self.config = config
        self.logger = logger

        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger.info(f"使用设备: {self.device}")

        # 标记是否启用GNN流程
        self.enable_gnn = config.get('enable_gnn', False)

        # 创建模型
        self.model = create_model(config).to(self.device)
        self.logger.info(f"模型参数量: {sum(p.numel() for p in self.model.parameters()):,}")

        # 创建损失函数
        self.criterion = create_loss_function(config)
        if hasattr(self.criterion, 'weight') and self.criterion.weight is not None:
            self.criterion.weight = self.criterion.weight.to(self.device)

        # 创建优化器
        training_params = config.get('training_params', {})
        lr = training_params.get('learning_rate', 0.001)
        weight_decay = training_params.get('weight_decay', 0.01)

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

        # 学习率调度器
        scheduler_patience = training_params.get('scheduler_patience', 10)
        scheduler_factor = training_params.get('scheduler_factor', 0.5)
        min_lr = training_params.get('min_lr', 1e-6)

        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=scheduler_factor,
            patience=scheduler_patience,
            min_lr=min_lr,
            verbose=True
        )

        # 训练参数
        self.num_epochs = training_params.get('num_epochs', 150)
        self.early_stopping_patience = training_params.get('early_stopping_patience', 14)

        # 多任务权重
        task_weights = config.get('model_params', {}).get('fixed_task_weights', {})
        self.multimodal_weight = task_weights.get('multimodal', 0.5)
        self.unimodal_weight = task_weights.get('unimodal_physio', 0.3)

        # 最佳模型跟踪
        self.best_val_loss = float('inf')
        self.best_model_state = None
        self.patience_counter = 0

        # TensorBoard
        tensorboard_dir = config.get('paths', {}).get('tensorboard_dir', './runs')
        self.writer = SummaryWriter(tensorboard_dir)

    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Dict[str, float]:
        if self.enable_gnn:
            return self._train_epoch_gnn(train_loader, epoch)

        """训练一个epoch"""
        self.model.train()

        total_loss = 0.0
        multimodal_loss = 0.0
        unimodal_loss = 0.0

        multimodal_correct = 0
        multimodal_total = 0
        unimodal_correct = 0
        unimodal_total = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{self.num_epochs} [Train]')

        for batch in pbar:
            # 移动数据到设备
            physio = batch['physio'].to(self.device)
            audio = batch['audio'].to(self.device) if batch['audio'] is not None else None
            audio_mask = batch['audio_mask'].to(self.device) if batch.get('audio_mask') is not None else None
            labels = batch['quadrant_labels'].to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(audio, physio, audio_mask)

            # 计算损失
            loss = 0.0

            # 单模态损失（总是计算）
            unimodal_logits = outputs['unimodal_physio_logits']
            loss_unimodal = self.criterion(unimodal_logits, labels)
            loss += self.unimodal_weight * loss_unimodal
            unimodal_loss += loss_unimodal.item()

            # 单模态准确率
            _, unimodal_preds = torch.max(unimodal_logits, 1)
            unimodal_correct += (unimodal_preds == labels).sum().item()
            unimodal_total += labels.size(0)

            # 多模态损失（如果有音频）
            if 'multimodal_logits' in outputs:
                multimodal_logits = outputs['multimodal_logits']
                loss_multimodal = self.criterion(multimodal_logits, labels)
                loss += self.multimodal_weight * loss_multimodal
                multimodal_loss += loss_multimodal.item()

                # 多模态准确率
                _, multimodal_preds = torch.max(multimodal_logits, 1)
                multimodal_correct += (multimodal_preds == labels).sum().item()
                multimodal_total += labels.size(0)

            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()

            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'uni_acc': f'{100.0 * unimodal_correct / max(unimodal_total, 1):.2f}%'
            })

        # 计算平均指标
        num_batches = len(train_loader)
        metrics = {
            'loss': total_loss / num_batches,
            'multimodal_loss': multimodal_loss / num_batches if multimodal_total > 0 else 0.0,
            'unimodal_loss': unimodal_loss / num_batches,
            'multimodal_acc': 100.0 * multimodal_correct / max(multimodal_total, 1),
            'unimodal_acc': 100.0 * unimodal_correct / max(unimodal_total, 1)
        }

        return metrics

    def _train_epoch_gnn(self, train_loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.train()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{self.num_epochs} [Train]')

        for batch in pbar:
            batch = batch.to(self.device)
            targets = batch.y.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(batch)

            loss = self.criterion(outputs['logits'], targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()

            preds = outputs['logits'].argmax(dim=1)
            total_correct += (preds == targets).sum().item()
            total_samples += targets.size(0)

            pbar.set_postfix({'loss': f'{loss.item():.4f}',
                              'gnn_acc': f'{100.0 * total_correct / max(total_samples, 1):.2f}%'})

        num_batches = max(len(train_loader), 1)
        return {
            'loss': total_loss / num_batches,
            'gnn_acc': 100.0 * total_correct / max(total_samples, 1)
        }

    def _validate_epoch_gnn(self, val_loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Epoch {epoch}/{self.num_epochs} [Val]')

            for batch in pbar:
                batch = batch.to(self.device)
                targets = batch.y.to(self.device)

                outputs = self.model(batch)
                loss = self.criterion(outputs['logits'], targets)

                total_loss += loss.item()
                preds = outputs['logits'].argmax(dim=1)
                total_correct += (preds == targets).sum().item()
                total_samples += targets.size(0)

        num_batches = max(len(val_loader), 1)
        return {
            'loss': total_loss / num_batches,
            'gnn_acc': 100.0 * total_correct / max(total_samples, 1)
        }

    def validate(self, val_loader: DataLoader, epoch: int) -> Dict[str, float]:
        if self.enable_gnn:
            return self._validate_epoch_gnn(val_loader, epoch)

        """验证"""
        self.model.eval()

        total_loss = 0.0
        multimodal_loss = 0.0
        unimodal_loss = 0.0

        multimodal_preds_list = []
        multimodal_labels_list = []
        unimodal_preds_list = []
        unimodal_labels_list = []

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Epoch {epoch}/{self.num_epochs} [Val]')

            for batch in pbar:
                # 移动数据到设备
                physio = batch['physio'].to(self.device)
                audio = batch['audio'].to(self.device) if batch['audio'] is not None else None
                audio_mask = batch['audio_mask'].to(self.device) if batch.get('audio_mask') is not None else None
                labels = batch['quadrant_labels'].to(self.device)

                # 前向传播
                outputs = self.model(audio, physio, audio_mask)

                # 计算损失
                loss = 0.0

                # 单模态损失
                unimodal_logits = outputs['unimodal_physio_logits']
                loss_unimodal = self.criterion(unimodal_logits, labels)
                loss += self.unimodal_weight * loss_unimodal
                unimodal_loss += loss_unimodal.item()

                # 单模态预测
                _, unimodal_preds = torch.max(unimodal_logits, 1)
                unimodal_preds_list.extend(unimodal_preds.cpu().numpy())
                unimodal_labels_list.extend(labels.cpu().numpy())

                # 多模态损失
                if 'multimodal_logits' in outputs:
                    multimodal_logits = outputs['multimodal_logits']
                    loss_multimodal = self.criterion(multimodal_logits, labels)
                    loss += self.multimodal_weight * loss_multimodal
                    multimodal_loss += loss_multimodal.item()

                    # 多模态预测
                    _, multimodal_preds = torch.max(multimodal_logits, 1)
                    multimodal_preds_list.extend(multimodal_preds.cpu().numpy())
                    multimodal_labels_list.extend(labels.cpu().numpy())

                total_loss += loss.item()

        # 计算指标
        num_batches = len(val_loader)

        metrics = {
            'loss': total_loss / num_batches,
            'unimodal_loss': unimodal_loss / num_batches,
            'unimodal_acc': 100.0 * accuracy_score(unimodal_labels_list, unimodal_preds_list),
            'unimodal_f1': 100.0 * f1_score(unimodal_labels_list, unimodal_preds_list, average='weighted')
        }

        if len(multimodal_preds_list) > 0:
            metrics['multimodal_loss'] = multimodal_loss / num_batches
            metrics['multimodal_acc'] = 100.0 * accuracy_score(multimodal_labels_list, multimodal_preds_list)
            metrics['multimodal_f1'] = 100.0 * f1_score(multimodal_labels_list, multimodal_preds_list,
                                                         average='weighted')

        return metrics

    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict[str, Any]:
        """完整训练流程"""
        self.logger.info("开始训练...")

        for epoch in range(1, self.num_epochs + 1):
            # 训练
            train_metrics = self.train_epoch(train_loader, epoch)

            # 验证
            val_metrics = self.validate(val_loader, epoch)

            # 记录到TensorBoard
            self.writer.add_scalar('Loss/train', train_metrics['loss'], epoch)
            self.writer.add_scalar('Loss/val', val_metrics['loss'], epoch)

            if self.enable_gnn:
                self.writer.add_scalar('Accuracy/train_gnn', train_metrics['gnn_acc'], epoch)
                self.writer.add_scalar('Accuracy/val_gnn', val_metrics['gnn_acc'], epoch)

                self.logger.info(
                    f"Epoch {epoch}/{self.num_epochs} - "
                    f"训练损失:{train_metrics['loss']:.4f}，训练准确率:{train_metrics['gnn_acc']:.2f}%，"
                    f"验证损失:{val_metrics['loss']:.4f}，验证准确率:{val_metrics['gnn_acc']:.2f}%"
                )
            else:
                self.writer.add_scalar('Accuracy/train_unimodal', train_metrics['unimodal_acc'], epoch)
                self.writer.add_scalar('Accuracy/val_unimodal', val_metrics['unimodal_acc'], epoch)

                if 'multimodal_acc' in train_metrics:
                    self.writer.add_scalar('Accuracy/train_multimodal', train_metrics['multimodal_acc'], epoch)
                if 'multimodal_acc' in val_metrics:
                    self.writer.add_scalar('Accuracy/val_multimodal', val_metrics['multimodal_acc'], epoch)

                # 打印详细的epoch结果（对齐NNIME格式）
                self.logger.info(
                    f"Epoch {epoch}/{self.num_epochs} - "
                    f"训练损失:{train_metrics['loss']:.4f}，训练准确率:{train_metrics['unimodal_acc']:.2f}%，"
                    f"验证损失:{val_metrics['loss']:.4f}，验证准确率:{val_metrics['unimodal_acc']:.2f}%，"
                    f"验证F1:{val_metrics['unimodal_f1']:.2f}%"
                )

                # 打印配对任务(多模态)详细信息
                if 'multimodal_acc' in train_metrics and train_metrics['multimodal_acc'] > 0:
                    self.logger.info(
                        f"配对任务(多模态) - "
                        f"训练Acc:{train_metrics['multimodal_acc']:.2f}%，"
                        f"验证Acc:{val_metrics.get('multimodal_acc', 0):.2f}%，"
                        f"验证F1:{val_metrics.get('multimodal_f1', 0):.2f}%，"
                        f"验证Loss:{val_metrics.get('multimodal_loss', 0):.4f}"
                    )

                # 打印未配对任务(单模态)详细信息
                self.logger.info(
                    f"未配对任务(单模态) - "
                    f"训练Acc:{train_metrics['unimodal_acc']:.2f}%，"
                    f"验证Acc:{val_metrics['unimodal_acc']:.2f}%，"
                    f"验证F1:{val_metrics['unimodal_f1']:.2f}%，"
                    f"验证Loss:{val_metrics['unimodal_loss']:.4f}"
                )

            # 学习率调度
            self.scheduler.step(val_metrics['loss'])

            # Early stopping
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                self.patience_counter = 0
                self.logger.info(f"✓ 新的最佳模型 (val_loss: {self.best_val_loss:.4f})")
            else:
                self.patience_counter += 1
                self.logger.info(f"Early stopping: {self.patience_counter}/{self.early_stopping_patience}")

                if self.patience_counter >= self.early_stopping_patience:
                    self.logger.info("触发Early stopping，停止训练")
                    break

        # 加载最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            self.logger.info("已加载最佳模型")

        self.writer.close()

        return {
            'best_val_loss': self.best_val_loss,
            'final_epoch': epoch
        }

    def save_model(self, save_path: str):
        """保存模型"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'best_val_loss': self.best_val_loss
        }, save_path)

        self.logger.info(f"模型已保存到: {save_path}")


def main():
    """主函数"""
    # 加载配置
    # 使用相对路径，自动适配不同操作系统
    config_path = Path(__file__).parent / 'config.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 设置日志
    log_dir = config.get('paths', {}).get('log_dir', './logs')
    logger = setup_logging(log_dir, 'kemo_train')

    logger.info("=" * 80)
    logger.info("K-EmoCon 情感分类训练 - 精简版")
    logger.info("=" * 80)

    # 创建数据集配置
    paths = config.get('paths', {})
    data_params = config.get('data_params', {})

    dataset_config = KemoDatasetConfig(
        data_dir=paths.get('data_dir', ''),
        wav2vec_features_dir=paths.get('wav2vec_features_dir', ''),
        window_size=data_params.get('segment_duration', 5.0),
        hop_size=data_params.get('hop_duration', 5.0),
        wav2vec_dim=config.get('audio_params', {}).get('wav2vec_dim', 768),
        physio_dim=4,
        target_physio_length=20,  # 4Hz * 5秒
        graph_window_size=data_params.get('graph_window_size', 60),
        graph_window_overlap=data_params.get('graph_window_overlap', 30),
        use_augmentation=data_params.get('use_augmentation', False)
    )

    # 创建数据加载器
    batch_size = config.get('training_params', {}).get('batch_size', 80)
    train_loader, val_loader, test_loader = create_data_loaders(
        dataset_config,
        batch_size=batch_size,
        num_workers=4
    )

    logger.info(f"训练集: {len(train_loader.dataset)} 样本")
    logger.info(f"验证集: {len(val_loader.dataset)} 样本")
    logger.info(f"测试集: {len(test_loader.dataset)} 样本")

    # 创建训练器
    trainer = Trainer(config, logger)

    # 训练
    results = trainer.train(train_loader, val_loader)

    # 保存模型
    model_dir = paths.get('model_dir', './models')
    model_path = os.path.join(model_dir, 'kemo_best_model.pth')
    trainer.save_model(model_path)

    logger.info("=" * 80)
    logger.info("训练完成！")
    logger.info(f"最佳验证损失: {results['best_val_loss']:.4f}")
    logger.info(f"最终epoch: {results['final_epoch']}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
