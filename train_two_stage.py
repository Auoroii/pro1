import os
import copy
import yaml
import torch
import logging
import shutil
from pathlib import Path
from train import Trainer, setup_logging


def load_config(config_path='config.yaml'):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def main():
    """两阶段训练主函数"""
    # 设置日志
    # 使用相对路径，自动适配不同操作系统
    config_path = Path(__file__).parent / 'config.yaml'
    base_config = load_config(config_path)

    log_dir = base_config.get('paths', {}).get('log_dir', './logs')
    logger = setup_logging(log_dir, 'kemo_two_stage')

    logger.info("🚀 开始K-EmoCon两阶段训练流程")

    # 确保模型目录存在
    model_dir = Path(base_config['paths']['model_dir'])
    model_dir.mkdir(parents=True, exist_ok=True)

    # ==================== Stage 1: 片段级预训练 ====================
    logger.info("\n" + "=" * 80)
    logger.info("STAGE 1: 片段级预训练 (标准多任务学习)")
    logger.info("=" * 80)

    # 创建Stage 1配置
    stage1_config = copy.deepcopy(base_config)
    stage1_config['enable_gnn'] = False
    stage1_config['training_params']['batch_size'] = 80
    stage1_config['pretrained_node_encoder_path'] = ""

    # 模态dropout（防止模型只依赖单一模态）
    if 'training_params' not in stage1_config:
        stage1_config['training_params'] = {}
    stage1_config['training_params']['modality_dropout'] = 0.2

    pretrained_path = model_dir / "pretrained_node_encoder.pth"

    # 检查是否已有预训练模型
    if pretrained_path.exists():
        logger.info(f"发现已有预训练模型: {pretrained_path}，跳过Stage 1")
    else:
        logger.info(f"Stage 1 配置: Enable GNN={stage1_config['enable_gnn']}, "
                    f"Batch Size={stage1_config['training_params']['batch_size']}")

        # 运行Stage 1训练
        from dataset import KemoDatasetConfig, create_data_loaders

        # 创建数据集配置
        paths = stage1_config.get('paths', {})
        data_params = stage1_config.get('data_params', {})

        dataset_config = KemoDatasetConfig(
            data_dir=paths.get('data_dir', ''),
            wav2vec_features_dir=paths.get('wav2vec_features_dir', ''),
            window_size=data_params.get('segment_duration', 5.0),
            hop_size=data_params.get('hop_duration', 5.0),
            wav2vec_dim=stage1_config.get('audio_params', {}).get('wav2vec_dim', 768),
            physio_dim=4,
            target_physio_length=20,
            use_augmentation=data_params.get('use_augmentation', False)
        )

        # 创建数据加载器
        batch_size = stage1_config.get('training_params', {}).get('batch_size', 80)
        train_loader, val_loader, test_loader = create_data_loaders(
            dataset_config,
            batch_size=batch_size,
            num_workers=4
        )

        # 创建训练器
        trainer1 = Trainer(stage1_config, logger)

        # 训练
        stage1_results = trainer1.train(train_loader, val_loader)

        logger.info(f"Stage 1 完成. 最佳验证损失: {stage1_results['best_val_loss']:.4f}")

        # 保存预训练模型
        logger.info(f"保存预训练模型到 {pretrained_path}")
        trainer1.save_model(str(pretrained_path))

        # 清理资源
        del trainer1
        torch.cuda.empty_cache()

    # ==================== Stage 2: 图级微调 ====================
    logger.info("\n" + "=" * 80)
    logger.info("STAGE 2: 图级微调 (InteractionGNN)")
    logger.info("=" * 80)

    # 检查session_index.json
    data_dir = Path(base_config['paths']['data_dir'])
    session_index_path = data_dir / "session_index.json"
    if not session_index_path.exists():
        logger.warning(f"未找到session_index.json: {session_index_path}. 请先运行数据预处理")
        logger.warning("跳过Stage 2训练")
        return

    # 创建Stage 2配置
    stage2_config = copy.deepcopy(base_config)
    stage2_config['enable_gnn'] = True
    stage2_config['training_params']['batch_size'] = 32  # GNN训练使用较小batch size
    stage2_config['pretrained_node_encoder_path'] = str(pretrained_path)

    # 模态dropout
    stage2_config['training_params']['modality_dropout'] = 0.2

    # GNN参数：优先使用 config.yaml 中的配置，仅在缺失关键项时提供保守默认值
    gnn_params = stage2_config.setdefault('gnn_params', {})
    gnn_params.setdefault('freeze_encoder', True)

    # 学习率调整（微调使用更小的学习率）
    training_params = stage2_config.setdefault('training_params', {})
    optimizer_cfg = training_params.setdefault('optimizer', {'type': 'adamw'})
    optimizer_cfg['learning_rate'] = 5e-5
    optimizer_cfg['weight_decay'] = 0.05

    # 图窗口参数：仅在缺失时回退到默认值
    data_params = stage2_config.setdefault('data_params', {})
    data_params.setdefault('graph_window_size', 60)
    data_params.setdefault('graph_window_overlap', 30)

    logger.info(f"Stage 2 配置: Enable GNN={stage2_config['enable_gnn']}, "
                f"Batch Size={stage2_config['training_params']['batch_size']}")

    logger.info("正在创建图数据集 (可能需要几分钟)...")

    from dataset import KemoDatasetConfig, KemoGraphDataset
    from torch_geometric.loader import DataLoader as PyGDataLoader

    paths = stage2_config.get('paths', {})
    data_params = stage2_config.get('data_params', {})
    audio_params = stage2_config.get('audio_params', {})

    dataset_config = KemoDatasetConfig(
        data_dir=paths.get('data_dir', ''),
        wav2vec_features_dir=paths.get('wav2vec_features_dir', ''),
        window_size=data_params.get('segment_duration', 5.0),
        hop_size=data_params.get('hop_duration', 5.0),
        wav2vec_dim=audio_params.get('wav2vec_dim', 768),
        graph_window_size=data_params.get('graph_window_size', 60),
        graph_window_overlap=data_params.get('graph_window_overlap', 30),
        use_augmentation=False
    )

    train_graph_dataset = KemoGraphDataset(dataset_config, split='train')
    val_graph_dataset = KemoGraphDataset(dataset_config, split='val')

    batch_size = stage2_config['training_params']['batch_size']
    train_loader = PyGDataLoader(train_graph_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = PyGDataLoader(val_graph_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    logger.info(f"图数据集加载完成。训练集窗口数: {len(train_graph_dataset)}")

    trainer2 = Trainer(stage2_config, logger)

    logger.info("开始 GNN 训练循环...")
    stage2_results = trainer2.train(train_loader, val_loader)

    logger.info(f"Stage 2 完成. 最佳验证损失: {stage2_results.get('best_val_loss', 'N/A')}")

    gnn_model_path = model_dir / "best_gnn_model.pth"
    trainer2.save_model(str(gnn_model_path))
    logger.info(f"GNN 模型已保存到: {gnn_model_path}")

    logger.info("\n" + "=" * 80)
    logger.info("两阶段训练流程完成！")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
