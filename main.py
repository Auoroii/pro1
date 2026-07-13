"""
多模态情感识别系统主程序

本程序实现了多模态（音频+生理信号）情感识别系统，包括数据处理、特征提取、
模型训练和评估等功能。

使用方法:
    python main.py                 # 使用默认配置运行（简洁日志模式）
    python main.py -v              # 使用详细日志模式运行
    python main.py --verbose       # 使用详细日志模式运行

详细日志模式会显示数据集加载和处理的所有细节，适合调试使用。
简洁日志模式只显示必要的训练信息。
"""

import os
import soundfile as sf
import sys
import yaml
import logging
import argparse
import time
import datetime
import json
import numpy as np
import torch
import librosa
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import warnings
import traceback
from functools import partial
from concurrent.futures import ThreadPoolExecutor
from train import EmotionRecognitionTrainer, KFoldTrainer
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from dataset import KemoconDataset, DatasetConfig
from models import MultiTaskEmotionClassifier
from utils.logger import setup_logger
from utils.data_processor import DataProcessor, AudioSegment, PhysioSegment, SyncedData
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from torch.utils.data import WeightedRandomSampler, SubsetRandomSampler


def load_config(config_path):
    """加载配置文件。

    Args:
        config_path: 配置文件路径

    Returns:
        dict: 配置字典
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        logging.info(f"成功加载配置文件: {config_path}")

        # 创建必要的目录
        for path_key in ['synced_data_dir', 'model_dir', 'log_dir']:
            if path_key in config['paths']:
                os.makedirs(config['paths'][path_key], exist_ok=True)
                logging.debug(f"创建目录: {config['paths'][path_key]}")

        return config
    except Exception as e:
        logging.error(f"加载配置文件失败: {str(e)}")
        raise


def setup_logging(log_level=logging.INFO):
    """设置日志记录。

    Args:
        log_level: 日志级别
    """
    # 配置根日志记录器
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),  # 控制台输出
            logging.FileHandler('emotion_recognition.log', encoding='utf-8')  # 文件输出
        ]
    )

    # 设置dataset模块的日志级别为INFO
    dataset_logger = logging.getLogger('dataset')
    dataset_logger.setLevel(logging.INFO)

    # 设置第三方库的日志级别
    for logger_name in ['matplotlib', 'urllib3', 'PIL']:
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    logging.info("日志系统初始化完成")

    return logging.getLogger(__name__)


def create_directories(config: Dict) -> None:
    """创建必要的目录。

    Args:
        config: 配置字典
    """
    logging.info("创建必要的目录...")

    # 基本目录列表
    dirs = [
        config['paths']['output_dir'],
        config['paths']['synced_data_dir'],
        config['paths']['model_dir'],
        config['paths']['log_dir']
    ]

    # 如果配置了HuggingFace缓存目录，也创建它
    if 'huggingface' in config and 'cache_dir' in config['huggingface']:
        dirs.append(config['huggingface']['cache_dir'])

    # 如果有临时目录，创建它
    if 'temp_dir' in config:
        dirs.append(config['temp_dir'])

    # 创建所有目录
    for directory in dirs:
        try:
            os.makedirs(directory, exist_ok=True)
            logging.info(f"创建目录: {directory}")
        except Exception as e:
            logging.error(f"创建目录 {directory} 失败: {str(e)}")
            logging.error("程序可能无法正常工作，请确保有足够的权限")


def process_audio(config: Dict, force_reprocess: bool = False) -> bool:
    """处理音频文件。

    Args:
        config: 配置字典
        force_reprocess: 是否强制重新处理

    Returns:
        bool: 是否成功处理音频文件
    """
    logging.info("========== 开始音频处理阶段 ==========")

    try:
        # 获取音频文件目录
        audio_dir = config['paths']['pre_audio_dir']
        output_dir = config['paths']['processed_audio_dir']
        logging.info(f"音频目录: {audio_dir}")
        logging.info(f"输出目录: {output_dir}")

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        # 检查是否已经处理过，且不需要强制重处理
        flag_file = os.path.join(output_dir, 'audio_processed.flag')
        if os.path.exists(flag_file) and not force_reprocess:
            logging.info("发现音频处理标志文件，音频数据已处理，跳过处理阶段")
            return True

        # 检查音频目录是否存在
        if not os.path.exists(audio_dir):
            logging.error(f"音频目录不存在: {audio_dir}")
            return False

        # 获取所有音频文件
        audio_files = [f for f in os.listdir(audio_dir) if f.lower().endswith(".wav")]

        if not audio_files:
            logging.error(f"在目录 {audio_dir} 中没有找到WAV音频文件")
            return False

        logging.info(f"找到 {len(audio_files)} 个WAV文件: {audio_files}")

        # 创建数据处理器
        processor = DataProcessor(config)

        # 处理每个音频文件
        processed_count = 0
        failed_count = 0

        for audio_file in audio_files:
            try:
                audio_path = os.path.join(audio_dir, audio_file)
                logging.info(f"处理音频文件: {audio_file}")

                # 检查音频文件是否存在且可读
                if not os.path.exists(audio_path):
                    logging.error(f"音频文件不存在: {audio_path}")
                    failed_count += 1
                    continue

                # 读取音频文件
                try:
                    audio_data, sample_rate = sf.read(audio_path)

                    # 验证采样率
                    if sample_rate != config['audio_params']['sample_rate']:
                        logging.warning(
                            f"音频文件 {audio_file} 的采样率 ({sample_rate}Hz) 与配置的采样率 ({config['audio_params']['sample_rate']}Hz) 不匹配")
                        audio_data = librosa.resample(audio_data, orig_sr=sample_rate,
                                                      target_sr=config['audio_params']['sample_rate'])
                        sample_rate = config['audio_params']['sample_rate']

                    # 分段处理
                    segment_duration = config['data_params']['segment_duration']
                    segment_samples = int(segment_duration * sample_rate)

                    # 提取说话者ID并标准化为小写p格式
                    speaker_id = audio_file.split('.')[0]  # 假设文件名格式为 "P1.wav" 或 "p01.wav"
                    if speaker_id.startswith('P'):
                        # 将大写P1转换为p01格式
                        participant_num = int(speaker_id[1:])
                        speaker_id = f"p{participant_num:02d}"
                    elif speaker_id.startswith('p'):
                        # 确保数字部分是两位数
                        participant_num = int(speaker_id[1:])
                        speaker_id = f"p{participant_num:02d}"

                    # 处理音频片段
                    for i in range(0, len(audio_data) - segment_samples + 1, segment_samples):
                        segment = audio_data[i:i + segment_samples]

                        # 处理片段
                        features, speech_ratio = processor.process_audio_segment(segment, sample_rate)

                        if features is not None:  # 如果片段有效
                            segment_name = f"{speaker_id}_{i // segment_samples:04d}"
                            output_path = os.path.join(output_dir, f"{segment_name}.npz")

                            np.savez(
                                output_path,
                                features=features,
                                speech_ratio=speech_ratio,
                                start_sample=i,
                                end_sample=i + segment_samples,
                                sample_rate=sample_rate
                            )

                    processed_count += 1
                    logging.info(f"成功处理音频文件: {audio_file}")

                except Exception as e:
                    logging.error(f"处理音频文件失败: {str(e)}")
                    failed_count += 1
                    continue

            except Exception as e:
                logging.error(f"处理音频文件 {audio_file} 时出错: {str(e)}")
                logging.error(traceback.format_exc())
                failed_count += 1

        # 检查处理结果
        logging.info(f"音频处理完成。成功: {processed_count}, 失败: {failed_count}")

        # 如果处理成功，创建标志文件
        if processed_count > 0:
            try:
                # 创建标志文件并写入处理时间信息
                with open(flag_file, 'w') as f:
                    processing_info = {
                        'processed_time': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        'processed_files': processed_count,
                        'failed_files': failed_count
                    }
                    json.dump(processing_info, f, indent=2)
                logging.info(f"创建音频处理标志文件: {flag_file}")
            except Exception as e:
                logging.error(f"创建音频处理标志文件失败: {str(e)}")

        return processed_count > 0

    except Exception as e:
        logging.error(f"音频处理过程中发生错误: {str(e)}")
        logging.error(traceback.format_exc())
        return False
    finally:
        logging.info("========== 音频处理阶段结束 ==========")


def process_physio(config: Dict, force_reprocess: bool = False) -> bool:
    """处理生理信号数据。

    Args:
        config: 配置字典
        force_reprocess: 是否强制重新处理

    Returns:
        bool: 是否成功处理
    """
    logging.info("========== 开始生理信号处理阶段 ==========")

    try:
        # 获取生理信号数据目录
        physio_data_dir = config['paths']['physio_data_dir']
        output_dir = config['paths']['processed_physio_dir']
        logging.info(f"生理信号数据目录: {physio_data_dir}")
        logging.info(f"输出目录: {output_dir}")

        # 检查生理信号数据目录是否存在
        if not os.path.exists(physio_data_dir):
            logging.error(f"生理信号数据目录不存在: {physio_data_dir}")
            return False

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        # 检查是否存在处理标志文件，不存在则进行处理
        flag_file = os.path.join(output_dir, 'physio_processed.flag')
        if os.path.exists(flag_file) and not force_reprocess:
            logging.info("发现生理信号处理标志文件，生理信号数据已处理，跳过处理阶段")
            return True

        # 如果标志文件不存在或强制重新处理，则删除标志文件（如果存在）
        if os.path.exists(flag_file) and force_reprocess:
            try:
                os.remove(flag_file)
                logging.info(f"已删除标志文件 {flag_file} 以强制重新处理")
            except Exception as e:
                logging.warning(f"无法删除标志文件 {flag_file}: {str(e)}")

        logging.info("未发现生理信号处理标志文件或强制重新处理，开始处理生理信号数据...")

        # 初始化数据处理器
        processor = DataProcessor(config)

        # 调用处理方法
        success = processor.process_physio_data(
            data_dir=physio_data_dir,
            output_dir=output_dir,
            config=config['physio_params'],
            logger=logging.getLogger()
        )

        if success:
            logging.info("生理信号数据处理成功")
        else:
            logging.error("生理信号数据处理失败")

        return success

    except Exception as e:
        logging.error(f"生理信号处理过程中发生错误: {str(e)}")
        logging.error(traceback.format_exc())
        return False
    finally:
        logging.info("========== 生理信号处理阶段结束 ==========")


def sync_data(config: Dict, force_reprocess: bool = False) -> bool:
    """同步生理信号和音频数据。

    Args:
        config: 配置字典
        force_reprocess: 是否强制重新处理

    Returns:
        bool: 是否成功同步数据
    """
    logging.info("========== 开始数据同步阶段 ==========")

    try:
        # 获取输出目录
        synced_data_dir = config['paths']['synced_data_dir']
        metadata_path = os.path.join(synced_data_dir, 'metadata.json')
        logging.info(f"同步数据输出目录: {synced_data_dir}")

        # 检查是否已经存在同步数据，如果存在且不强制重新处理，则跳过
        if os.path.exists(metadata_path) and not force_reprocess:
            logging.info(f"同步数据文件已存在: {metadata_path}")
            logging.info("如需重新同步，请使用--force_preprocess参数")
            return True

        # 创建同步数据目录
        os.makedirs(synced_data_dir, exist_ok=True)

        # 初始化数据处理器
        try:
            processor = DataProcessor(config)
            logging.info("成功创建DataProcessor实例")

            # 设置语音活动比例阈值
            speech_threshold = config.get('sync_params', {}).get('speech_threshold', 0.05)
            logging.info(f"语音活动比例阈值设置为: {speech_threshold}，低于此阈值的片段将被丢弃")

            # 执行同步
            synced_data = processor.synchronize_data()

            if not synced_data:
                logging.error("数据同步失败或没有符合条件的数据")
                return False

            # 创建数据集进行片段拼接
            logging.info("开始生理信号片段拼接...")
            # 确保配置中包含必要的参数
            if 'segment_concat_params' not in config:
                config['segment_concat_params'] = {'num_segments': 5}
            elif 'num_segments' not in config['segment_concat_params']:
                config['segment_concat_params']['num_segments'] = 5

            # 创建临时数据集
            temp_dataset = KemoconDataset(
                synced_data_dir=synced_data_dir,
                config=config.get('data_params', {})
            )

            # 应用片段拼接
            concatenated_dataset = temp_dataset.apply_segment_concatenation(
                num_segments=config['segment_concat_params']['num_segments'],
                audio_feature_dir=config['paths']['processed_audio_dir']
            )

            if not concatenated_dataset:
                logging.error("片段拼接失败")
                return False

            logging.info(f"片段拼接完成，拼接后的数据集包含 {len(concatenated_dataset)} 个样本")

            # 输出类别分布信息
            class_distribution = concatenated_dataset.class_distribution
            logging.info("拼接后的数据集类别分布:")
            for cls, count in class_distribution.items():
                logging.info(f"  类别 {cls}: {count} 样本")

            # 输出多模态和单模态样本的比例
            multimodal_count = sum(1 for sample in concatenated_dataset.data if sample.get('is_paired', False))
            unimodal_count = len(concatenated_dataset.data) - multimodal_count
            logging.info(f"多模态样本: {multimodal_count} ({multimodal_count / len(concatenated_dataset) * 100:.1f}%)")
            logging.info(f"单模态样本: {unimodal_count} ({unimodal_count / len(concatenated_dataset) * 100:.1f}%)")

            # 保存拼接后的数据集
            synced_data_file = os.path.join(synced_data_dir, 'synced_data.pkl')
            with open(synced_data_file, 'wb') as f:
                pickle.dump(concatenated_dataset.data, f)
            logging.info(f"成功保存拼接后的数据集到: {synced_data_file}")

            # 生成元数据
            metadata = {}
            for i, data in enumerate(concatenated_dataset.data):
                participant_id = data.get('participant_id')
                segment_id = f"{i:04d}"

                metadata[f"{participant_id}_{segment_id}"] = {
                    'emotion_class': data['labels']['emotion_class'],
                    'mean_arousal': data['labels'].get('mean_arousal', 0.0),
                    'mean_valence': data['labels'].get('mean_valence', 0.0),
                    'raw_labels': data['labels'],
                    'speech_ratio': data.get('speech_ratio', 0.0)
                }

            # 保存元数据
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            logging.info(f"成功保存元数据到: {metadata_path}")

            # 检查同步数据数量是否太少
            min_segments = config.get('sync_params', {}).get('min_synced_segments', 10)
            if len(concatenated_dataset.data) < min_segments:
                logging.warning(
                    f"同步数据数量 ({len(concatenated_dataset.data)}) 少于最小阈值 ({min_segments})，可能导致训练效果不佳")
                logging.warning("请考虑调低语音活动比例阈值或检查原始数据质量")
            else:
                logging.info(f"成功同步 {len(concatenated_dataset.data)} 条数据")

            return True

        except Exception as e:
            logging.error(f"创建DataProcessor实例或同步数据时失败: {str(e)}")
            logging.error(traceback.format_exc())
            return False

    except Exception as e:
        logging.error(f"数据同步过程中出错: {str(e)}")
        logging.error(traceback.format_exc())
        return False
    finally:
        logging.info("========== 数据同步阶段完成 ==========")


def train_model(config: Dict, force_retrain: bool = False) -> bool:
    """训练模型。"""
    logger = logging.getLogger(__name__)  # 获取 logger
    try:
        # 创建数据集
        logger.info("创建 KemoconDataset...")
        dataset = KemoconDataset(
            synced_data_dir=config['paths']['synced_data_dir'],
            metadata_path=os.path.join(config['paths']['synced_data_dir'], 'metadata.json'),  # 确保metadata文件名正确
            config=config,
            # 注意：这里的增强和平衡参数可能与 dataset 内部逻辑重复，以 dataset 实现为准
            # apply_augmentation=config.get('data_params',{}).get('use_augmentation', False),
            # balance_classes=config.get('training_params',{}).get('class_balance', True)
        )
        logger.info(f"数据集创建完成，总样本数: {len(dataset)}")

        # --- 开始修改：划分数据集并创建带 WeightedRandomSampler 的 train_loader ---
        logger.info("划分训练集和验证集...")
        dataset_size = len(dataset)
        indices = list(range(dataset_size))
        val_split = 0.1  # 假设 10% 验证集，可以从config读取

        # 使用 StratifiedShuffleSplit 进行分层划分，确保各类别比例一致
        try:
            labels = [dataset[i]['labels']['emotion_class'] for i in indices]
            if isinstance(labels[0], torch.Tensor):
                labels = [l.item() for l in labels]  # 转为 python int

            # 如果标签数量与索引数量不匹配，打印警告
            if len(labels) != len(indices):
                logger.warning(
                    f"获取到的标签数量 ({len(labels)}) 与索引数量 ({len(indices)}) 不匹配！无法进行分层划分，将使用随机划分。")
                # 回退到随机划分
                np.random.shuffle(indices)
                split_point = int(np.floor((1 - val_split) * dataset_size))
                train_indices, val_indices = indices[:split_point], indices[split_point:]
            else:
                # 进行分层划分
                sss = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=config.get('seed', 42))
                train_indices, val_indices = next(sss.split(indices, labels))
                # sss.split 返回的是 numpy 数组索引，确保转为 list
                train_indices = train_indices.tolist()
                val_indices = val_indices.tolist()
                logger.info("使用 StratifiedShuffleSplit 进行数据集划分。")

        except Exception as e:
            logger.error(f"获取标签或执行分层划分时出错: {e}。将使用随机划分。")
            np.random.shuffle(indices)
            split_point = int(np.floor((1 - val_split) * dataset_size))
            train_indices, val_indices = indices[:split_point], indices[split_point:]

        logger.info(f"划分完成：训练集 {len(train_indices)} 样本，验证集 {len(val_indices)} 样本")

        # --- WeightedRandomSampler 逻辑 ---
        logger.info("为训练集创建带权重的随机采样器...")
        train_labels_for_sampler = []
        for idx in train_indices:
            try:
                label = dataset[idx]['labels']['emotion_class']
                if isinstance(label, torch.Tensor): label = label.item()
                train_labels_for_sampler.append(label)
            except Exception as e:
                logger.error(f"获取训练索引 {idx} 标签失败: {e}")
                continue

        if not train_labels_for_sampler:
            logger.error("无法获取训练标签，无法创建采样器！")
            return False

        train_labels_tensor = torch.tensor(train_labels_for_sampler)
        class_counts = torch.bincount(train_labels_tensor, minlength=config['model_params']['num_classes'])
        class_weights_inv = 1.0 / (class_counts.float() + 1e-6)
        class_0_extra_multiplier = 35.0  # !! 和 train.py 中保持一致 !!
        class_weights = class_weights_inv.clone()
        if len(class_weights) > 0:
            class_weights[0] *= class_0_extra_multiplier
        logger.info(f"计算出的类别采样权重: {class_weights.tolist()}")

        sample_weights = torch.zeros(len(train_indices), dtype=torch.float32)
        label_map = {idx: label for idx, label in zip(train_indices, train_labels_tensor.tolist())}
        valid_indices_count = 0
        temp_train_indices = []  # 创建临时的有效训练索引列表
        temp_sample_weights = []  # 创建临时的有效权重列表

        for i, idx in enumerate(train_indices):
            if idx in label_map:
                label = label_map[idx]
                if label < len(class_weights):
                    # 只将有效索引和权重加入临时列表
                    temp_train_indices.append(idx)
                    temp_sample_weights.append(class_weights[label])
                    valid_indices_count += 1
                else:
                    logger.warning(f"标签 {label} 超出范围")
            else:
                logger.warning(f"索引 {idx} 无标签")

        if valid_indices_count == 0:
            logger.error("无有效样本权重！")
            return False

        # 使用有效的权重和样本数创建采样器
        sampler = WeightedRandomSampler(weights=torch.tensor(temp_sample_weights), num_samples=valid_indices_count,
                                        replacement=True)
        logger.info(f"WeightedRandomSampler 创建成功，有效样本数: {valid_indices_count}")

        # 注意：采样器生成的索引是相对于传入 sampler 的 weights 列表的，
        # 但 DataLoader 需要的是原始 dataset 的索引。
        # 然而，WeightedRandomSampler 内部会处理好这个映射，
        # 我们只需要把 sampler 传给 DataLoader 即可。

        # 创建数据加载器
        train_loader = DataLoader(
            dataset,
            batch_size=config['training_params']['batch_size'],
            sampler=sampler,  # 使用 WeightedRandomSampler
            # 注意：指定 sampler 时，不能同时指定 shuffle=True
            # shuffle=True, # <--- 移除或注释掉这行
            collate_fn=KemoconDataset.collate_fn,  # 确保使用正确的 collate_fn
            num_workers=config.get('training_params', {}).get('num_workers', 0)
        )
        val_loader = DataLoader(
            dataset,
            batch_size=config['training_params']['batch_size'],
            sampler=SubsetRandomSampler(val_indices),  # 验证集使用原始索引
            collate_fn=KemoconDataset.collate_fn,
            num_workers=config.get('training_params', {}).get('num_workers', 0)
        )
        logger.info("训练和验证数据加载器创建完成。")
        # --- 结束修改 ---

        # 创建模型
        logger.info("创建 MultiTaskEmotionClassifier 模型...")
        model = MultiTaskEmotionClassifier(config=config)
        if torch.cuda.is_available():
            logger.info("将模型移动到 CUDA 设备...")
            model = model.cuda()
        else:
            logger.info("使用 CPU 设备。")

        # 创建训练器，并将加载器传递给它
        logger.info("创建 EmotionRecognitionTrainer...")
        trainer = EmotionRecognitionTrainer(
            model=model,
            config=config
            # 不再在构造函数中传递 train_loader
            # train_loader=train_loader
        )
        # 直接设置 trainer 的加载器属性
        trainer.train_loader = train_loader
        trainer.val_loader = val_loader
        trainer.dataset = dataset  # 确保 trainer 能访问 dataset

        # 开始训练
        logger.info("开始调用 trainer.train()...")
        trainer.train()

        # 使用集成模型进行测试评估
        # ... (后续评估代码保持不变) ...

        return True

    except Exception as e:
        logging.error(f"训练模型时出错: {str(e)}")
        logging.error(traceback.format_exc())
        return False


def create_mock_data(config: Dict) -> List:
    """创建模拟数据用于测试。

    Args:
        config: 配置字典

    Returns:
        List: 模拟数据列表
    """
    logging.info("创建模拟数据用于测试")

    # 获取配置参数
    sample_rate = config['audio_params']['sample_rate']
    n_mfcc = config['audio_params']['n_mfcc']

    logging.info(f"音频配置: 采样率={sample_rate}, MFCC特征数={n_mfcc}")

    # 创建同步数据目录
    synced_data_dir = config['paths']['synced_data_dir']
    os.makedirs(synced_data_dir, exist_ok=True)

    # 创建处理后音频目录(如果不存在)
    processed_audio_dir = config['paths']['processed_audio_dir']
    os.makedirs(processed_audio_dir, exist_ok=True)

    # 创建模拟音频目录
    mock_audio_dir = os.path.join(processed_audio_dir, "mock_audio")
    os.makedirs(mock_audio_dir, exist_ok=True)

    # 创建模拟数据
    mock_data = []
    num_samples = 100  # 生成100个样本

    for i in range(num_samples):
        try:
            # 生成5秒模拟音频数据
            audio_duration = 5.0  # 5秒
            audio_samples = int(audio_duration * sample_rate)

            # 生成一个有实际特征的音频信号，而不是纯随机噪声
            t = np.linspace(0, audio_duration, audio_samples, endpoint=False)

            # 创建一个有频率变化的信号，更接近真实语音
            freqs = [440, 550, 660, 880]  # A4, C#5, E5, A5音符
            audio_data = np.zeros_like(t)
            for freq in freqs:
                audio_data += 0.25 * np.sin(2 * np.pi * freq * t)

            # 添加一些随机变化
            audio_data += 0.1 * np.random.randn(len(t))

            # 确保音量正常
            audio_data = audio_data / np.max(np.abs(audio_data))

            # 提取MFCC特征，确保维度正确
            mfccs = librosa.feature.mfcc(
                y=audio_data,
                sr=sample_rate,
                n_mfcc=n_mfcc
            )

            logging.debug(f"样本 {i}: MFCC特征形状 {mfccs.shape}")

            # 保存音频数据到文件
            speaker_id = f"p{i % 16 + 1:02d}"
            audio_file = os.path.join(mock_audio_dir, f"mock_audio_{i}_{speaker_id}.wav")
            sf.write(audio_file, audio_data, sample_rate)

            # 创建音频片段
            audio_segment = AudioSegment(
                start=i * audio_duration,
                end=(i + 1) * audio_duration,
                speaker=speaker_id,
                audio_data=audio_data,
                sample_rate=sample_rate
            )

            # 创建生理信号片段
            physio_signals = {}
            for channel in config['physio_params']['channels']:
                # 生成5秒4Hz的信号
                signal_length = int(5.0 * config['physio_params']['sample_rate'])

                # 创建有一定模式的信号，而不是纯随机
                if channel == 'ecg':
                    # 模拟心跳信号
                    t_physio = np.linspace(0, 5.0, signal_length, endpoint=False)
                    heart_rate = 60 + (i % 40)  # 60-100 bpm
                    physio_signals[channel] = np.sin(2 * np.pi * heart_rate / 60 * t_physio) + 0.1 * np.random.randn(
                        len(t_physio))
                elif channel == 'bvp':
                    # 血容量脉搏信号
                    t_physio = np.linspace(0, 5.0, signal_length, endpoint=False)
                    pulse_rate = 65 + (i % 35)  # 65-100 bpm
                    physio_signals[channel] = 0.5 * np.sin(2 * np.pi * pulse_rate / 60 * t_physio) + 0.3 * np.sin(
                        4 * np.pi * pulse_rate / 60 * t_physio) + 0.1 * np.random.randn(len(t_physio))
                else:
                    # 其他生理信号
                    physio_signals[channel] = 0.5 * np.sin(
                        2 * np.pi * 0.1 * np.linspace(0, 5.0, signal_length)) + 0.1 * np.random.randn(signal_length)

            # 生成情感标签
            # 生成0-5范围内的唤醒度和效价值
            self_arousal = i % 6  # 0-5
            self_valence = (i // 6) % 6  # 0-5
            partner_arousal = (i + 2) % 6  # 0-5
            partner_valence = (i + 3) % 6  # 0-5
            external_arousal = (i + 4) % 6  # 0-5
            external_valence = (i + 5) % 6  # 0-5

            # 计算平均唤醒度和效价值
            mean_arousal = (self_arousal + partner_arousal + external_arousal) / 3.0
            mean_valence = (self_valence + partner_valence + external_valence) / 3.0

            # 根据平均唤醒度和效价值确定情感类别
            # 将0-5的范围映射到四个象限
            # 0: 低唤醒低效价（悲伤）
            # 1: 低唤醒高效价（放松）
            # 2: 高唤醒低效价（愤怒）
            # 3: 高唤醒高效价（快乐）
            emotion_class = 0
            if mean_arousal < 2.5:  # 低唤醒
                if mean_valence < 2.5:  # 低效价
                    emotion_class = 0  # 悲伤
                else:  # 高效价
                    emotion_class = 1  # 放松
            else:  # 高唤醒
                if mean_valence < 2.5:  # 低效价
                    emotion_class = 2  # 愤怒
                else:  # 高效价
                    emotion_class = 3  # 快乐

            physio_labels = {
                'emotion_class': emotion_class,
                'mean_arousal': mean_arousal,
                'mean_valence': mean_valence,
                'self_arousal': self_arousal,
                'self_valence': self_valence,
                'partner_arousal': partner_arousal,
                'partner_valence': partner_valence,
                'external_arousal': external_arousal,
                'external_valence': external_valence
            }

            physio_segment = PhysioSegment(
                start_time=i * audio_duration,
                end_time=(i + 1) * audio_duration,
                signals=physio_signals,
                labels=physio_labels,
                participant_id=speaker_id
            )

            # 创建同步数据
            synced_data = SyncedData(
                audio=audio_segment,
                physio=physio_segment,
                quality_score=0.9
            )

            mock_data.append(synced_data)

        except Exception as e:
            logging.error(f"为样本 {i} 创建模拟数据时出错: {str(e)}")

    # 保存模拟数据
    synced_data_path = os.path.join(synced_data_dir, "synced_data.pkl")

    with open(synced_data_path, 'wb') as f:
        pickle.dump(mock_data, f)
    logging.info(f"成功保存 {len(mock_data)} 条模拟数据到 {synced_data_path}")

    return mock_data


def plot_training_history(history, save_path, title=None):
    """
    绘制训练历史曲线（损失、准确率、F1分数）

    Args:
        history: 包含训练指标的字典，需要有train_loss、train_acc、train_f1等键
        save_path: 图表保存路径
        title: 图表标题（可选）
    """
    plt.figure(figsize=(15, 5))

    # 绘制损失曲线
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    if 'val_loss' in history:
        plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    # 绘制准确率曲线
    plt.subplot(1, 3, 2)
    plt.plot(history['train_acc'], label='Train Accuracy')
    if 'val_acc' in history:
        plt.plot(history['val_acc'], label='Val Accuracy')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    # 绘制F1分数曲线
    plt.subplot(1, 3, 3)
    plt.plot(history['train_f1'], label='Train F1')
    if 'val_f1' in history:
        plt.plot(history['val_f1'], label='Val F1')
    plt.title('F1 Score')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.legend()

    # 设置总标题（如果提供）
    if title:
        plt.suptitle(title, fontsize=16)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


class KemoconProcessor:
    """K-Emocon数据处理和训练主类"""

    def __init__(self, config_path: str, force_preprocess: bool = False):
        """
        初始化处理器
        Args:
            config_path: 配置文件路径
            force_preprocess: 是否强制重新预处理
        """
        self.config = self._load_config(config_path)
        self.force_preprocess = force_preprocess
        self._setup_paths()
        self.logger = setup_logger(self.config['logging']['level'])
        self.preprocessing_status = self._load_preprocessing_status()
        self.device = self._setup_device()

    def _setup_device(self) -> torch.device:
        """设置计算设备（CPU/GPU）"""
        if torch.cuda.is_available() and self.config.get('use_gpu', True):
            device = torch.device('cuda')
            self.logger.info(f"使用GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device('cpu')
            self.logger.info("使用CPU进行训练")
        return device

    def _load_config(self, config_path: str) -> dict:
        """加载配置文件"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config
        except Exception as e:
            raise RuntimeError(f"无法加载配置文件: {str(e)}")

    def _setup_paths(self):
        """设置并创建必要的目录"""
        for path_name, path in self.config['paths'].items():
            Path(path).mkdir(parents=True, exist_ok=True)
            setattr(self, f"{path_name}_path", path)

    def _load_preprocessing_status(self) -> dict:
        """加载预处理状态"""
        status_file = os.path.join(self.config['paths']['output_dir'], 'preprocessing_status.json')
        if os.path.exists(status_file) and not self.force_preprocess:
            try:
                with open(status_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                self.logger.warning(f"无法加载预处理状态文件: {str(e)}")
        return {
            'audio_processed': False,
            'physio_processed': False,
            'data_synced': False
        }

    def _save_preprocessing_status(self):
        """保存预处理状态"""
        status_file = os.path.join(self.config['paths']['output_dir'], 'preprocessing_status.json')
        try:
            with open(status_file, 'w') as f:
                json.dump(self.preprocessing_status, f, indent=2)
        except Exception as e:
            self.logger.error(f"无法保存预处理状态: {str(e)}")

    def process_audio(self) -> bool:
        """
        处理音频数据
        Returns:
            bool: 处理是否成功
        """
        # 检查预处理状态或标志文件
        if self.preprocessing_status['audio_processed'] and not self.force_preprocess:
            self.logger.info("音频数据已处理（根据预处理状态），跳过处理步骤")
            return True

        # 检查标志文件
        flag_file = os.path.join(self.config['paths']['processed_audio_dir'], 'audio_processed.flag')
        if os.path.exists(flag_file) and not self.force_preprocess:
            self.logger.info("发现音频处理标志文件，音频数据已处理，跳过处理步骤")
            # 更新预处理状态
            self.preprocessing_status['audio_processed'] = True
            self._save_preprocessing_status()
            return True

        self.logger.info("开始处理音频数据...")
        try:
            # 创建数据处理器实例
            processor = DataProcessor(self.config)

            # 处理音频数据
            success = processor.process_audio_data(
                data_dir=self.config['paths']['pre_audio_dir'],
                output_dir=self.config['paths']['processed_audio_dir'],
                config={**self.config['data_params'], **self.config['audio_params']},
                logger=self.logger
            )

            if success:
                self.preprocessing_status['audio_processed'] = True
                self._save_preprocessing_status()

                # 创建标志文件
                try:
                    with open(flag_file, 'w') as f:
                        processing_info = {
                            'processed_time': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                            'status': 'completed'
                        }
                        json.dump(processing_info, f, indent=2)
                    self.logger.info(f"创建音频处理标志文件: {flag_file}")
                except Exception as e:
                    self.logger.error(f"创建音频处理标志文件失败: {str(e)}")

                self.logger.info("音频数据处理完成")
                return True
            else:
                raise RuntimeError("音频处理失败")

        except Exception as e:
            self.logger.error(f"音频处理失败: {str(e)}")
            self.logger.error(traceback.format_exc())
            return False

    def process_physio(self) -> bool:
        """
        处理生理信号数据
        Returns:
            bool: 处理是否成功
        """
        if self.preprocessing_status['physio_processed'] and not self.force_preprocess:
            self.logger.info("生理信号数据已处理，跳过处理步骤")
            return True

        self.logger.info("开始处理生理信号数据...")
        try:
            # 创建数据处理器实例
            processor = DataProcessor(self.config)

            # 处理生理信号数据
            success = processor.process_physio_data(
                data_dir=self.config['paths']['physio_data_dir'],
                output_dir=os.path.join(self.config['paths']['output_dir'], 'processed_physio'),
                config=self.config['physio_params'],
                logger=self.logger
            )

            if success:
                self.preprocessing_status['physio_processed'] = True
                self._save_preprocessing_status()
                self.logger.info("生理信号数据处理完成")
                return True
            else:
                raise RuntimeError("生理信号处理失败")

        except Exception as e:
            self.logger.error(f"生理信号处理失败: {str(e)}")
            self.logger.error(traceback.format_exc())
            return False

    def sync_data(self) -> bool:
        """
        同步多模态数据，根据语音活动比例过滤低质量片段
        Returns:
            bool: 同步是否成功
        """
        if not (self.preprocessing_status['audio_processed'] and
                self.preprocessing_status['physio_processed']):
            self.logger.error("无法同步数据：音频或生理信号数据未完成处理")
            return False

        if self.preprocessing_status['data_synced'] and not self.force_preprocess:
            self.logger.info("数据已同步，跳过同步步骤")
            return True

        self.logger.info("开始同步多模态数据...")
        try:
            # 显示语音活动比例阈值
            speech_threshold = self.config.get('sync_params', {}).get('speech_threshold', 0.05)
            self.logger.info(f"语音活动比例阈值: {speech_threshold}，低于此阈值的片段将被丢弃")

            # 创建数据处理器实例
            processor = DataProcessor(self.config)

            # 执行同步
            synced_data = processor.synchronize_data()

            if synced_data:
                # 创建同步数据目录
                synced_data_dir = self.config['paths']['synced_data_dir']
                os.makedirs(synced_data_dir, exist_ok=True)

                # 保存同步数据
                synced_data_path = os.path.join(synced_data_dir, 'synced_data.pkl')
                with open(synced_data_path, 'wb') as f:
                    pickle.dump(synced_data, f)
                self.logger.info(f"成功保存同步数据到: {synced_data_path}")

                # 生成元数据
                metadata = {}
                for i, data in enumerate(synced_data):
                    participant_id = data.audio.participant_id
                    segment_id = f"{i:04d}"

                    metadata[f"{participant_id}_{segment_id}"] = {
                        'emotion_class': data.physio.labels.get('emotion_class', 0),
                        'mean_arousal': data.physio.labels.get('mean_arousal', 0.0),
                        'mean_valence': data.physio.labels.get('mean_valence', 0.0),
                        'raw_labels': data.physio.labels,
                        'speech_ratio': getattr(data.audio, 'speech_ratio', 0.0)
                    }

                # 保存元数据
                metadata_path = os.path.join(synced_data_dir, 'metadata.json')
                with open(metadata_path, 'w') as f:
                    json.dump(metadata, f, indent=2)
                self.logger.info(f"成功保存元数据到: {metadata_path}")

                self.preprocessing_status['data_synced'] = True
                self._save_preprocessing_status()
                self.logger.info(f"数据同步完成，共保留 {len(synced_data)} 个高质量片段")

                # 记录同步结果到日志
                min_segments = self.config.get('sync_params', {}).get('min_synced_segments', 10)
                if len(synced_data) < min_segments:
                    self.logger.warning(f"⚠️ 同步数据数量 ({len(synced_data)}) 少于最小阈值 ({min_segments})")
                    self.logger.warning("这可能会影响模型训练效果，请考虑调低语音活动比例阈值或检查数据质量")

                return True
            else:
                raise RuntimeError("数据同步失败或没有满足语音活动比例阈值的数据片段")

        except Exception as e:
            self.logger.error(f"数据同步失败: {str(e)}")
            self.logger.error(traceback.format_exc())
            return False

    def train(self):
        """训练模型"""
        try:
            logging.info("========== 开始模型训练阶段 ==========")

            # 获取配置
            config = self.config

            # 检查是否有同步数据
            synced_data_path = os.path.join(config['paths']['synced_data_dir'], 'synced_data.pkl')
            has_synced_data = os.path.exists(synced_data_path)

            if not has_synced_data:
                logging.error(f"未找到同步数据: {synced_data_path}")
                logging.error("请先运行预处理和数据同步步骤")
                return False

            # 加载同步数据的元数据
            metadata_path = os.path.join(config['paths']['synced_data_dir'], 'metadata.json')
            if not os.path.exists(metadata_path):
                logging.error(f"未找到元数据文件: {metadata_path}")
                return False

            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

            logging.info(f"成功加载元数据，数据集包含 {metadata.get('total_samples', 'unknown')} 个样本")

            # 加载一个样本以验证数据格式
            try:
                with open(synced_data_path, 'rb') as f:
                    synced_data = pickle.load(f)
                logging.info(f"成功加载同步数据，共 {len(synced_data)} 个样本")
            except Exception as e:
                logging.error(f"加载同步数据失败: {str(e)}")
                return False

            # 使用拼接后的数据集进行训练
            dataset = synced_data

            # 是否使用K折交叉验证
            use_kfold_training = config.get('use_kfold', False)
            k_folds_value = config.get('k_folds', 5)

            # 根据参数选择训练方式
            if use_kfold_training:
                logging.info(f"开始使用{k_folds_value}折交叉验证进行训练...")

                # 创建K折训练器
                kfold_trainer = KFoldTrainer(
                    config=config,
                    dataset=dataset,
                    k_folds=k_folds_value
                )

                # 创建保存目录
                save_dir = config['paths']['output_dir']
                os.makedirs(save_dir, exist_ok=True)

                # 执行K折交叉验证
                avg_metrics = kfold_trainer.train_k_fold(save_dir)

                logging.info("K折交叉验证训练完成")
                logging.info("平均评估结果:")
                for metric, value in avg_metrics.items():
                    if isinstance(value, (int, float)):
                        logging.info(f"{metric}: {value:.4f}")

                logging.info(f"详细结果已保存到: {save_dir}")
                logging.info(f"可视化图表已保存到: {os.path.join(save_dir, 'plots')}")
                logging.info(f"HTML报告已生成到: {os.path.join(save_dir, 'k_fold_report.html')}")
            else:
                # 常规训练
                logging.info("开始普通训练模式...")

                # 使用双层分层抽样进行训练集、验证集和测试集划分，同时考虑情感类别和模态类型
                dataset_size = len(dataset)
                # 获取所有样本的情感类别标签和是否为配对样本
                labels = []
                is_paired_flags = []
                for sample in dataset.data:
                    emotion_class = sample['labels']['emotion_class']
                    # 如果是张量，转换为Python整数
                    if isinstance(emotion_class, torch.Tensor):
                        emotion_class = emotion_class.item()
                    labels.append(emotion_class)
                    # 获取是否为配对样本
                    is_paired = 1 if sample.get('is_paired', False) else 0
                    is_paired_flags.append(is_paired)

                # 将情感类别和模态类型组合成一个新标签
                # 例如：类别0+未配对=0, 类别0+配对=1, 类别1+未配对=2, 类别1+配对=3, ...
                combined_labels = [emotion * 2 + is_paired for emotion, is_paired in zip(labels, is_paired_flags)]

                # 首先划分出训练集(80%)和临时集合(验证集+测试集，20%)
                first_split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                train_indices, temp_indices = next(first_split.split(np.zeros(dataset_size), combined_labels))

                # 然后将临时集合按1:1分为验证集(10%)和测试集(10%)
                temp_combined_labels = [combined_labels[i] for i in temp_indices]
                second_split = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
                temp_val_indices, temp_test_indices = next(
                    second_split.split(np.zeros(len(temp_indices)), temp_combined_labels))

                # 将临时索引转换回原始数据集的索引
                val_indices = [temp_indices[i] for i in temp_val_indices]
                test_indices = [temp_indices[i] for i in temp_test_indices]

                # 输出各类别在各数据集中的分布情况
                logging.info("使用双层分层抽样进行数据集划分，同时考虑情感类别和模态类型")
                train_class_counts = {}
                val_class_counts = {}
                test_class_counts = {}

                # 为单模态和多模态分别统计
                train_multimodal_counts = {}
                train_unimodal_counts = {}
                val_multimodal_counts = {}
                val_unimodal_counts = {}
                test_multimodal_counts = {}
                test_unimodal_counts = {}

                for idx in train_indices:
                    emotion_class = dataset.data[idx]['labels']['emotion_class']
                    is_paired = dataset.data[idx].get('is_paired', False)

                    train_class_counts[emotion_class] = train_class_counts.get(emotion_class, 0) + 1

                    if is_paired:
                        train_multimodal_counts[emotion_class] = train_multimodal_counts.get(emotion_class, 0) + 1
                    else:
                        train_unimodal_counts[emotion_class] = train_unimodal_counts.get(emotion_class, 0) + 1

                for idx in val_indices:
                    emotion_class = dataset.data[idx]['labels']['emotion_class']
                    is_paired = dataset.data[idx].get('is_paired', False)

                    val_class_counts[emotion_class] = val_class_counts.get(emotion_class, 0) + 1

                    if is_paired:
                        val_multimodal_counts[emotion_class] = val_multimodal_counts.get(emotion_class, 0) + 1
                    else:
                        val_unimodal_counts[emotion_class] = val_unimodal_counts.get(emotion_class, 0) + 1

                for idx in test_indices:
                    emotion_class = dataset.data[idx]['labels']['emotion_class']
                    is_paired = dataset.data[idx].get('is_paired', False)

                    test_class_counts[emotion_class] = test_class_counts.get(emotion_class, 0) + 1

                    if is_paired:
                        test_multimodal_counts[emotion_class] = test_multimodal_counts.get(emotion_class, 0) + 1
                    else:
                        test_unimodal_counts[emotion_class] = test_unimodal_counts.get(emotion_class, 0) + 1

                # 计算各数据集中的单模态和多模态总数
                train_multimodal_total = sum(train_multimodal_counts.values())
                train_unimodal_total = sum(train_unimodal_counts.values())
                val_multimodal_total = sum(val_multimodal_counts.values())
                val_unimodal_total = sum(val_unimodal_counts.values())
                test_multimodal_total = sum(test_multimodal_counts.values())
                test_unimodal_total = sum(test_unimodal_counts.values())

                # 输出各情感类别在各数据集中的总体分布
                logging.info("各情感类别在各数据集中的分布:")
                # ===== 添加 class_names 定义 =====
                class_names = {
                    0: "低唤醒低效价 (Low Arousal, Low Valence)",
                    1: "低唤醒高效价 (Low Arousal, High Valence)",
                    2: "高唤醒低效价 (High Arousal, Low Valence)",
                    3: "高唤醒高效价 (High Arousal, High Valence)"
                }
                # ===== 结束添加 =====
                for cls in sorted(set(labels)):
                    train_count = train_class_counts.get(cls, 0)
                    val_count = val_class_counts.get(cls, 0)
                    test_count = test_class_counts.get(cls, 0)
                    total_count = train_count + val_count + test_count

                    # 避免除以零错误
                    train_perc = train_count / total_count * 100 if total_count > 0 else 0
                    val_perc = val_count / total_count * 100 if total_count > 0 else 0
                    test_perc = test_count / total_count * 100 if total_count > 0 else 0

                    logging.info(
                        f"类别 {cls}: 总数={total_count}, 训练集={train_count}({train_perc:.1f}%), "
                        f"验证集={val_count}({val_perc:.1f}%), "
                        f"测试集={test_count}({test_perc:.1f}%)")

                # 输出各数据集中的单模态和多模态分布
                logging.info("\n多模态和单模态在各数据集中的分布:")
                logging.info(
                    f"训练集: 多模态={train_multimodal_total} ({train_multimodal_total / len(train_indices) * 100:.1f}%), "
                    f"单模态={train_unimodal_total} ({train_unimodal_total / len(train_indices) * 100:.1f}%)")
                logging.info(
                    f"验证集: 多模态={val_multimodal_total} ({val_multimodal_total / len(val_indices) * 100:.1f}%), "
                    f"单模态={val_unimodal_total} ({val_unimodal_total / len(val_indices) * 100:.1f}%)")
                logging.info(
                    f"测试集: 多模态={test_multimodal_total} ({test_multimodal_total / len(test_indices) * 100:.1f}%), "
                    f"单模态={test_unimodal_total} ({test_unimodal_total / len(test_indices) * 100:.1f}%)")

                # 输出各情感类别在各数据集中的单模态和多模态详细分布
                logging.info("\n各情感类别在各数据集中的单模态/多模态详细分布:")
                for cls in sorted(set(labels)):
                    class_name = class_names.get(cls, f"类别 {cls}")

                    # 训练集分布
                    train_mm = train_multimodal_counts.get(cls, 0)
                    train_um = train_unimodal_counts.get(cls, 0)
                    train_total = train_mm + train_um
                    train_mm_perc = train_mm / train_total * 100 if train_total > 0 else 0
                    train_um_perc = train_um / train_total * 100 if train_total > 0 else 0

                    # 验证集分布
                    val_mm = val_multimodal_counts.get(cls, 0)
                    val_um = val_unimodal_counts.get(cls, 0)
                    val_total = val_mm + val_um
                    val_mm_perc = val_mm / val_total * 100 if val_total > 0 else 0
                    val_um_perc = val_um / val_total * 100 if val_total > 0 else 0

                    # 测试集分布
                    test_mm = test_multimodal_counts.get(cls, 0)
                    test_um = test_unimodal_counts.get(cls, 0)
                    test_total = test_mm + test_um
                    test_mm_perc = test_mm / test_total * 100 if test_total > 0 else 0
                    test_um_perc = test_um / test_total * 100 if test_total > 0 else 0

                    logging.info(f"{class_name}:")
                    logging.info(
                        f"  训练集: 多模态={train_mm}({train_mm_perc:.1f}%), 单模态={train_um}({train_um_perc:.1f}%)")
                    logging.info(f"  验证集: 多模态={val_mm}({val_mm_perc:.1f}%), 单模态={val_um}({val_um_perc:.1f}%)")
                    logging.info(
                        f"  测试集: 多模态={test_mm}({test_mm_perc:.1f}%), 单模态={test_um}({test_um_perc:.1f}%)")

                # -- 开始修改DataLoader创建逻辑 --
                # 检查配置是否启用类别平衡
                use_class_balance = config.get('training_params', {}).get('class_balance', False)
                logging.info(f"普通训练模式 - 类别平衡设置: {'启用' if use_class_balance else '禁用'}")

                # 根据配置决定训练集的采样器
                if use_class_balance:
                    # 计算训练集样本权重以进行类别平衡
                    logging.info("计算训练集样本权重以进行类别平衡...")
                    train_labels = [labels[i] for i in train_indices]
                    # 确保标签是整数类型
                    train_labels_tensor = torch.tensor([int(l) if isinstance(l, (float, np.number)) else l for l in train_labels], dtype=torch.long)

                    class_counts = torch.bincount(train_labels_tensor, minlength=config['model_params']['num_classes'])
                    num_classes = len(class_counts) # 获取实际的类别数量

                    logging.info(f"训练集中原始类别计数: {class_counts.tolist()}")

                    # 避免除零错误，给计数为0的类别一个极小的权重（等效于1/large_number）
                    class_weights = 1.0 / (class_counts.float() + 1e-8) # 使用小值避免除零

                    # 只提升类别 0 的权重
                    lalv_boost_factor = 1.0 # !! 改回 1.0 !!
                    if len(class_weights) > 0:
                        original_weight_0 = class_weights[0].item()
                        class_weights[0] *= lalv_boost_factor
                        # 更新日志记录，如果 boost_factor 为 1.0 则不必特别强调提升
                        if lalv_boost_factor != 1.0:
                            logging.info(f"原始类别0权重: {original_weight_0:.4f}, 提升后: {class_weights[0].item():.4f} (因子: {lalv_boost_factor})")
                        else:
                            logging.info(f"类别0权重: {class_weights[0].item():.4f} (提升因子为 1.0)")

                    logging.info(f"调整后的类别权重 (用于采样器): {class_weights.tolist()}")

                    # 为训练集中的每个样本分配权重
                    sample_weights = [class_weights[label].item() for label in train_labels]

                    # 创建加权随机采样器
                    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
                    logging.info(f"为训练集创建了WeightedRandomSampler")
                    shuffle_flag = False # 使用 sampler 时 shuffle 必须为 False
                else:
                    # 不使用类别平衡，创建标准的子集随机采样器
                    sampler = SubsetRandomSampler(train_indices)
                    logging.info(f"为训练集创建了SubsetRandomSampler")
                    shuffle_flag = True # 不使用 sampler 时可以 shuffle

                # 创建数据加载器
                train_loader = DataLoader(
                    dataset,
                    batch_size=config['training_params']['batch_size'],
                    sampler=sampler,  # 使用上面条件创建的 sampler
                    collate_fn=dataset.collate_fn,
                    num_workers=config.get('training_params', {}).get('num_workers', 4),
                    shuffle=shuffle_flag
                )
                logging.info(f"训练集DataLoader已创建")

                # 验证集和测试集加载器保持不变
                val_loader = DataLoader(
                    dataset,
                    batch_size=config['training_params']['batch_size'],
                    sampler=SubsetRandomSampler(val_indices),
                    collate_fn=dataset.collate_fn,
                    num_workers=config.get('training_params', {}).get('num_workers', 4)
                )

                test_loader = DataLoader(
                    dataset,
                    batch_size=config['training_params']['batch_size'],
                    sampler=SubsetRandomSampler(test_indices),
                    collate_fn=dataset.collate_fn,
                    num_workers=config.get('training_params', {}).get('num_workers', 4)
                )
                # -- 结束修改DataLoader创建逻辑 --

                trainer = EmotionRecognitionTrainer(
                    config=config
                )

                # 设置训练和验证数据加载器
                trainer.train_loader = train_loader
                trainer.val_loader = val_loader
                trainer.test_loader = test_loader

                # 打印数据集信息
                logging.info(f"数据集划分情况:")
                logging.info(f"- 总样本数: {dataset_size}")
                logging.info(
                    f"- 训练集: {len(train_indices)}个样本 ({len(train_indices) / dataset_size * 100:.1f}%)")
                logging.info(f"- 验证集: {len(val_indices)}个样本 ({len(val_indices) / dataset_size * 100:.1f}%)")
                logging.info(f"- 测试集: {len(test_indices)}个样本 ({len(test_indices) / dataset_size * 100:.1f}%)")

                trainer.train()
                logging.info("模型训练完成")

                # 在训练完成后对测试集进行评估
                logging.info("开始对测试集进行评估...")
                test_results = trainer.test(use_ensemble=False)

                if test_results:
                    logging.info("=" * 80)
                    logging.info("测试集最终评估结果")
                    logging.info("=" * 80)

                    # 输出主要评估指标
                    if isinstance(test_results, dict):
                        # 总体性能指标
                        if 'accuracy' in test_results:
                            logging.info(f"总体准确率: {test_results['accuracy']:.4f}")
                        if 'f1_weighted' in test_results:
                            logging.info(f"加权F1分数: {test_results['f1_weighted']:.4f}")
                        if 'f1_macro' in test_results:
                            logging.info(f"宏平均F1分数: {test_results['f1_macro']:.4f}")

                        # 多模态和单模态性能
                        if 'multimodal' in test_results:
                            logging.info("-" * 50)
                            logging.info("多模态模型性能:")
                            logging.info(f"准确率: {test_results['multimodal'].get('accuracy', 0):.4f}")
                            logging.info(f"加权F1分数: {test_results['multimodal'].get('f1_weighted', 0):.4f}")

                        if 'physio_only' in test_results:
                            logging.info("-" * 50)
                            logging.info("单模态模型性能:")
                            logging.info(f"准确率: {test_results['physio_only'].get('accuracy', 0):.4f}")
                            logging.info(f"加权F1分数: {test_results['physio_only'].get('f1_weighted', 0):.4f}")

                    logging.info("=" * 80)

                    # 保存测试结果到文件
                    test_results_path = os.path.join(config['paths']['log_dir'], 'test_results.json')
                    try:
                        # 转换测试结果为可序列化的格式
                        serializable_results = {}
                        for k, v in test_results.items():
                            if isinstance(v, dict):
                                serializable_results[k] = {k2: float(v2) if isinstance(v2, (float, int)) else v2
                                                           for k2, v2 in v.items()}
                            elif isinstance(v, (float, int)):
                                serializable_results[k] = float(v)
                            else:
                                serializable_results[k] = v

                        with open(test_results_path, 'w') as f:
                            json.dump(serializable_results, f, indent=4)
                        logging.info(f"测试结果已保存至: {test_results_path}")
                    except Exception as e:
                        logging.error(f"保存测试结果时出错: {str(e)}")
                else:
                    logging.error("测试集评估失败")

                # 训练结束后直接显示训练指标图表和混淆矩阵
                try:
                    logging.info("正在显示训练指标图表和混淆矩阵...")
                    trainer._show_training_plots(trainer.history)
                except Exception as e:
                    logging.error(f"显示图表时出错: {str(e)}")
                    logging.error(traceback.format_exc())

                # 同时也保存训练历史图表到文件
                log_dir = config['paths']['log_dir']
                os.makedirs(log_dir, exist_ok=True)
                plot_training_history(
                    trainer.history,
                    os.path.join(log_dir, 'training_history.png'),
                    title='Standard Training Metrics'
                )
                logging.info(f"训练历史图表已保存到: {os.path.join(log_dir, 'training_history.png')}")

        except Exception as e:
            logging.error(f"训练过程中出错: {str(e)}")
            logging.error(traceback.format_exc())
            return False
        finally:
            logging.info("========== 模型训练阶段完成 ==========")


def concatenate_segments(config, logger=None):
    """
    使用SegmentConcatenator拼接生理信号片段并创建新的数据集

    Args:
        config: 配置字典，包含数据路径和拼接参数
        logger: 日志记录器

    Returns:
        拼接后的数据集
    """
    if logger is None:
        logger = logging.getLogger('segment_concatenation')

    logger.info("开始生理信号片段拼接处理...")

    # 读取配置参数
    synced_data_dir = config['paths']['synced_data_dir']
    processed_audio_dir = config['paths']['processed_audio_dir']
    num_segments = config.get('segment_concat_params', {}).get('num_segments', 5)

    logger.info(f"将使用 {num_segments} 个片段进行拼接")
    logger.info(f"从 {synced_data_dir} 加载原始数据")
    logger.info(f"音频特征目录: {processed_audio_dir}")

    # 加载原始数据集
    try:
        from dataset import KemoconDataset
        original_dataset = KemoconDataset(
            synced_data_dir=synced_data_dir,
            config=config.get('data_params', {})
        )
        logger.info(f"成功加载原始数据集，共 {len(original_dataset)} 个样本")
    except Exception as e:
        logger.error(f"加载原始数据集失败: {str(e)}")
        logger.error(traceback.format_exc())
        return None

    # 应用片段拼接
    try:
        concatenated_dataset = original_dataset.apply_segment_concatenation(
            num_segments=num_segments,
            audio_feature_dir=processed_audio_dir
        )
        logger.info(f"片段拼接完成，拼接后的数据集包含 {len(concatenated_dataset)} 个样本")

        # 输出类别分布信息
        class_distribution = concatenated_dataset.class_distribution
        logger.info("拼接后的数据集类别分布:")
        for cls, count in class_distribution.items():
            logger.info(f"  类别 {cls}: {count} 样本")

        # 输出多模态和单模态样本的比例
        multimodal_count = sum(1 for sample in concatenated_dataset.data if sample.get('is_paired', False))
        unimodal_count = len(concatenated_dataset.data) - multimodal_count
        logger.info(f"多模态样本: {multimodal_count} ({multimodal_count / len(concatenated_dataset) * 100:.1f}%)")
        logger.info(f"单模态样本: {unimodal_count} ({unimodal_count / len(concatenated_dataset) * 100:.1f}%)")

        return concatenated_dataset
    except Exception as e:
        logger.error(f"应用片段拼接失败: {str(e)}")
        logger.error(traceback.format_exc())
        return None


def main(config_path='config.yaml', verbose=False, use_kfold=False, k_folds=5):
    """
    主函数

    Args:
        config_path: 配置文件路径
        verbose: 是否显示详细日志
        use_kfold: 是否使用K折交叉验证
        k_folds: K折交叉验证的折数

    Returns:
        bool: 是否成功训练模型
    """
    try:
        # 设置日志记录
        log_level = logging.DEBUG if verbose else logging.INFO
        setup_logging(log_level)
        logging_module = logging  # 创建一个引用以避免混淆

        # 加载配置
        logging_module.info("开始运行...")
        config = load_config(config_path)
        logging_module.info("成功加载配置文件")

        # 设置设备
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logging_module.info(f"使用设备: {device}")

        if torch.cuda.is_available():
            device_properties = torch.cuda.get_device_properties(0)
            logging_module.info(f"使用GPU: {device_properties.name}")

        # 开始数据预处理
        logging_module.info("开始数据预处理...")

        # 创建数据处理器
        processor = DataProcessor(config)

        # 处理音频数据
        audio_flag_file = os.path.join(config['paths']['processed_audio_dir'], 'audio_processed.flag')
        if os.path.exists(audio_flag_file):
            logging_module.info("发现音频处理标志文件，跳过音频处理阶段")
        else:
            logging_module.info("开始处理音频数据...")
            if not processor.process_audio_data(
                    config['paths']['pre_audio_dir'],
                    config['paths']['processed_audio_dir'],
                    {**config['data_params'], **config['audio_params']},
                    logging_module
            ):
                logging_module.error("音频处理失败")
                return
            logging_module.info("音频处理完成")

        # 处理生理信号数据
        if os.path.exists(config['paths']['processed_physio_dir']) and \
                len(os.listdir(config['paths']['processed_physio_dir'])) > 0:
            logging_module.info("跳过生理信号处理（已存在处理后的文件）")
        else:
            logging_module.info("开始处理生理信号数据...")
            if not processor.process_physio_data(
                    config['paths']['physio_data_dir'],
                    config['paths']['processed_physio_dir'],
                    config['physio_params'],
                    logging_module
            ):
                logging_module.error("生理信号处理失败")
                return
            logging_module.info("生理信号处理完成")

        # 同步数据
        synced_data_file = os.path.join(config['paths']['synced_data_dir'], 'sync_metadata.json')
        if not os.path.exists(synced_data_file):
            logging_module.info("开始同步数据...")
            synced_data = processor.synchronize_data()
            if not synced_data:
                logging_module.error("数据同步失败")
                return
            logging_module.info("数据同步完成")
        else:
            logging_module.info("跳过数据同步（已存在同步数据文件）")

        # 创建数据集并进行片段拼接
        logging_module.info("创建数据集并进行片段拼接...")
        try:
            # !! 修改 !! 从 config 中读取增强和平衡设置
            augmentation_params = config.get('augmentation_params', {})
            apply_augmentation = augmentation_params.get('enabled', False)
            balance_classes = augmentation_params.get('balance_classes', False)

            # 创建原始数据集
            original_dataset = KemoconDataset(
                synced_data_dir=config['paths']['synced_data_dir'],  # 添加 synced_data_dir 参数
                metadata_path=os.path.join(config['paths']['synced_data_dir'], 'sync_metadata.json'),
                # 添加 metadata_path 参数
                config=config,
                apply_augmentation=apply_augmentation,  # 使用读取的设置
                balance_classes=balance_classes  # 使用读取的设置
            )
            logging_module.info(f"原始数据集创建成功，共有 {len(original_dataset)} 个样本")

            # 确保配置中包含必要的参数
            if 'segment_concat_params' not in config:
                config['segment_concat_params'] = {'num_segments': 5}
            elif 'num_segments' not in config['segment_concat_params']:
                config['segment_concat_params']['num_segments'] = 5

            # 应用片段拼接
            dataset = original_dataset.apply_segment_concatenation(
                num_segments=config['segment_concat_params']['num_segments']
            )

            if not dataset:
                logging_module.error("片段拼接失败")
                return

            logging_module.info(f"片段拼接完成，拼接后的数据集包含 {len(dataset)} 个样本")

            # 手动输出四种情感类别的分布情况
            class_counts = {i: 0 for i in range(4)}
            # 分别统计单模态和多模态的类别分布
            multimodal_class_counts = {i: 0 for i in range(4)}
            unimodal_class_counts = {i: 0 for i in range(4)}

            class_names = {
                0: "低唤醒低效价 (Low Arousal, Low Valence)",
                1: "低唤醒高效价 (Low Arousal, High Valence)",
                2: "高唤醒低效价 (High Arousal, Low Valence)",
                3: "高唤醒高效价 (High Arousal, High Valence)"
            }

            for sample in dataset.data:
                emotion_class = sample['labels']['emotion_class']
                is_paired = sample.get('is_paired', False)

                if emotion_class in class_counts:
                    class_counts[emotion_class] += 1
                    if is_paired:
                        multimodal_class_counts[emotion_class] += 1
                    else:
                        unimodal_class_counts[emotion_class] += 1

            total_samples = len(dataset)
            multimodal_count = sum(multimodal_class_counts.values())
            unimodal_count = sum(unimodal_class_counts.values())

            if total_samples > 0:
                print("\n" + "=" * 60)
                print("【情感类别分布统计】")
                print("-" * 60)
                print("总体情感类别分布:")
                for class_idx, count in sorted(class_counts.items()):
                    percentage = count / total_samples * 100
                    print(f"类别 {class_idx}: {class_names[class_idx]}")
                    print(f"  样本数: {count} ({percentage:.2f}%)")
                print("-" * 60)
                print(f"总样本数: {total_samples}")
                print("=" * 60)

                # 多模态情感类别分布
                print("\n" + "=" * 60)
                print("【多模态情感类别分布】")
                print("-" * 60)
                for class_idx, count in sorted(multimodal_class_counts.items()):
                    percentage = count / multimodal_count * 100 if multimodal_count > 0 else 0
                    print(f"类别 {class_idx}: {class_names[class_idx]}")
                    print(f"  样本数: {count} ({percentage:.2f}%)")
                print("-" * 60)
                print(f"多模态总样本数: {multimodal_count}")
                print("=" * 60)

                # 单模态情感类别分布
                print("\n" + "=" * 60)
                print("【单模态情感类别分布】")
                print("-" * 60)
                for class_idx, count in sorted(unimodal_class_counts.items()):
                    percentage = count / unimodal_count * 100 if unimodal_count > 0 else 0
                    print(f"类别 {class_idx}: {class_names[class_idx]}")
                    print(f"  样本数: {count} ({percentage:.2f}%)")
                print("-" * 60)
                print(f"单模态总样本数: {unimodal_count}")
                print("=" * 60 + "\n")

            # 输出多模态和单模态样本的比例
            logging_module.info(f"多模态样本: {multimodal_count} ({multimodal_count / total_samples * 100:.1f}%)")
            logging_module.info(f"单模态样本: {unimodal_count} ({unimodal_count / total_samples * 100:.1f}%)")

        except Exception as e:
            logging_module.error(f"创建数据集或片段拼接时出错: {str(e)}")
            logging_module.error(traceback.format_exc())
            return

        # 检查数据集是否为空
        if len(dataset) == 0:
            logging_module.error("数据集为空，无法开始训练")
            return

        # 根据参数选择训练方式
        if use_kfold:
            logging_module.info(f"开始使用{k_folds}折交叉验证进行训练...")

            # 创建K折训练器
            kfold_trainer = KFoldTrainer(
                config=config,
                dataset=dataset,
                k_folds=k_folds
            )

            # 创建保存目录
            save_dir = config['paths']['output_dir']
            os.makedirs(save_dir, exist_ok=True)

            # 执行K折交叉验证
            avg_metrics = kfold_trainer.train_k_fold(save_dir)

            logging_module.info("K折交叉验证训练完成")
            logging_module.info("平均评估结果:")
            for metric, value in avg_metrics.items():
                if isinstance(value, (int, float)):
                    logging_module.info(f"{metric}: {value:.4f}")

            logging_module.info(f"详细结果已保存到: {save_dir}")
            logging_module.info(f"可视化图表已保存到: {os.path.join(save_dir, 'plots')}")
            logging_module.info(f"HTML报告已生成到: {os.path.join(save_dir, 'k_fold_report.html')}")
        else:
            # 常规训练
            logging_module.info("开始普通训练模式...")

            # 使用双层分层抽样进行训练集、验证集和测试集划分，同时考虑情感类别和模态类型
            dataset_size = len(dataset)
            # 获取所有样本的情感类别标签和是否为配对样本
            labels = []
            is_paired_flags = []
            for sample in dataset.data:
                emotion_class = sample['labels']['emotion_class']
                # 如果是张量，转换为Python整数
                if isinstance(emotion_class, torch.Tensor):
                    emotion_class = emotion_class.item()
                labels.append(emotion_class)
                # 获取是否为配对样本
                is_paired = 1 if sample.get('is_paired', False) else 0
                is_paired_flags.append(is_paired)

            # 将情感类别和模态类型组合成一个新标签
            # 例如：类别0+未配对=0, 类别0+配对=1, 类别1+未配对=2, 类别1+配对=3, ...
            combined_labels = [emotion * 2 + is_paired for emotion, is_paired in zip(labels, is_paired_flags)]

            # 首先划分出训练集(80%)和临时集合(验证集+测试集，20%)
            first_split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            train_indices, temp_indices = next(first_split.split(np.zeros(dataset_size), combined_labels))

            # 然后将临时集合按1:1分为验证集(10%)和测试集(10%)
            temp_combined_labels = [combined_labels[i] for i in temp_indices]
            second_split = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
            temp_val_indices, temp_test_indices = next(
                second_split.split(np.zeros(len(temp_indices)), temp_combined_labels))

            # 将临时索引转换回原始数据集的索引
            val_indices = [temp_indices[i] for i in temp_val_indices]
            test_indices = [temp_indices[i] for i in temp_test_indices]

            # 输出各类别在各数据集中的分布情况
            logging.info("使用双层分层抽样进行数据集划分，同时考虑情感类别和模态类型")
            train_class_counts = {}
            val_class_counts = {}
            test_class_counts = {}

            # 为单模态和多模态分别统计
            train_multimodal_counts = {}
            train_unimodal_counts = {}
            val_multimodal_counts = {}
            val_unimodal_counts = {}
            test_multimodal_counts = {}
            test_unimodal_counts = {}

            for idx in train_indices:
                emotion_class = dataset.data[idx]['labels']['emotion_class']
                is_paired = dataset.data[idx].get('is_paired', False)

                train_class_counts[emotion_class] = train_class_counts.get(emotion_class, 0) + 1

                if is_paired:
                    train_multimodal_counts[emotion_class] = train_multimodal_counts.get(emotion_class, 0) + 1
                else:
                    train_unimodal_counts[emotion_class] = train_unimodal_counts.get(emotion_class, 0) + 1

            for idx in val_indices:
                emotion_class = dataset.data[idx]['labels']['emotion_class']
                is_paired = dataset.data[idx].get('is_paired', False)

                val_class_counts[emotion_class] = val_class_counts.get(emotion_class, 0) + 1

                if is_paired:
                    val_multimodal_counts[emotion_class] = val_multimodal_counts.get(emotion_class, 0) + 1
                else:
                    val_unimodal_counts[emotion_class] = val_unimodal_counts.get(emotion_class, 0) + 1

            for idx in test_indices:
                emotion_class = dataset.data[idx]['labels']['emotion_class']
                is_paired = dataset.data[idx].get('is_paired', False)

                test_class_counts[emotion_class] = test_class_counts.get(emotion_class, 0) + 1

                if is_paired:
                    test_multimodal_counts[emotion_class] = test_multimodal_counts.get(emotion_class, 0) + 1
                else:
                    test_unimodal_counts[emotion_class] = test_unimodal_counts.get(emotion_class, 0) + 1

            # 计算各数据集中的单模态和多模态总数
            train_multimodal_total = sum(train_multimodal_counts.values())
            train_unimodal_total = sum(train_unimodal_counts.values())
            val_multimodal_total = sum(val_multimodal_counts.values())
            val_unimodal_total = sum(val_unimodal_counts.values())
            test_multimodal_total = sum(test_multimodal_counts.values())
            test_unimodal_total = sum(test_unimodal_counts.values())

            # 输出各情感类别在各数据集中的总体分布
            logging.info("各情感类别在各数据集中的分布:")
            # ===== 添加 class_names 定义 =====
            class_names = {
                0: "低唤醒低效价 (Low Arousal, Low Valence)",
                1: "低唤醒高效价 (Low Arousal, High Valence)",
                2: "高唤醒低效价 (High Arousal, Low Valence)",
                3: "高唤醒高效价 (High Arousal, High Valence)"
            }
            # ===== 结束添加 =====
            for cls in sorted(set(labels)):
                train_count = train_class_counts.get(cls, 0)
                val_count = val_class_counts.get(cls, 0)
                test_count = test_class_counts.get(cls, 0)
                total_count = train_count + val_count + test_count

                # 避免除以零错误
                train_perc = train_count / total_count * 100 if total_count > 0 else 0
                val_perc = val_count / total_count * 100 if total_count > 0 else 0
                test_perc = test_count / total_count * 100 if total_count > 0 else 0

                logging.info(
                    f"类别 {cls}: 总数={total_count}, 训练集={train_count}({train_perc:.1f}%), "
                    f"验证集={val_count}({val_perc:.1f}%), "
                    f"测试集={test_count}({test_perc:.1f}%)")

            # 输出各数据集中的单模态和多模态分布
            logging.info("\n多模态和单模态在各数据集中的分布:")
            logging.info(
                f"训练集: 多模态={train_multimodal_total} ({train_multimodal_total / len(train_indices) * 100:.1f}%), "
                f"单模态={train_unimodal_total} ({train_unimodal_total / len(train_indices) * 100:.1f}%)")
            logging.info(
                f"验证集: 多模态={val_multimodal_total} ({val_multimodal_total / len(val_indices) * 100:.1f}%), "
                f"单模态={val_unimodal_total} ({val_unimodal_total / len(val_indices) * 100:.1f}%)")
            logging.info(
                f"测试集: 多模态={test_multimodal_total} ({test_multimodal_total / len(test_indices) * 100:.1f}%), "
                f"单模态={test_unimodal_total} ({test_unimodal_total / len(test_indices) * 100:.1f}%)")

            # 输出各情感类别在各数据集中的单模态和多模态详细分布
            logging.info("\n各情感类别在各数据集中的单模态/多模态详细分布:")
            for cls in sorted(set(labels)):
                class_name = class_names.get(cls, f"类别 {cls}")

                # 训练集分布
                train_mm = train_multimodal_counts.get(cls, 0)
                train_um = train_unimodal_counts.get(cls, 0)
                train_total = train_mm + train_um
                train_mm_perc = train_mm / train_total * 100 if train_total > 0 else 0
                train_um_perc = train_um / train_total * 100 if train_total > 0 else 0

                # 验证集分布
                val_mm = val_multimodal_counts.get(cls, 0)
                val_um = val_unimodal_counts.get(cls, 0)
                val_total = val_mm + val_um
                val_mm_perc = val_mm / val_total * 100 if val_total > 0 else 0
                val_um_perc = val_um / val_total * 100 if val_total > 0 else 0

                # 测试集分布
                test_mm = test_multimodal_counts.get(cls, 0)
                test_um = test_unimodal_counts.get(cls, 0)
                test_total = test_mm + test_um
                test_mm_perc = test_mm / test_total * 100 if test_total > 0 else 0
                test_um_perc = test_um / test_total * 100 if test_total > 0 else 0

                logging.info(f"{class_name}:")
                logging.info(
                    f"  训练集: 多模态={train_mm}({train_mm_perc:.1f}%), 单模态={train_um}({train_um_perc:.1f}%)")
                logging.info(f"  验证集: 多模态={val_mm}({val_mm_perc:.1f}%), 单模态={val_um}({val_um_perc:.1f}%)")
                logging.info(
                    f"  测试集: 多模态={test_mm}({test_mm_perc:.1f}%), 单模态={test_um}({test_um_perc:.1f}%)")

            # -- 开始修改DataLoader创建逻辑 --
            # 检查配置是否启用类别平衡
            use_class_balance = config.get('training_params', {}).get('class_balance', False)
            logging_module.info(f"普通训练模式 - 类别平衡设置: {'启用' if use_class_balance else '禁用'}")

            # 根据配置决定训练集的采样器
            if use_class_balance:
                # 计算训练集样本权重以进行类别平衡
                logging.info("计算训练集样本权重以进行类别平衡...")
                train_labels = [labels[i] for i in train_indices]
                # 确保标签是整数类型
                train_labels_tensor = torch.tensor([int(l) if isinstance(l, (float, np.number)) else l for l in train_labels], dtype=torch.long)

                class_counts = torch.bincount(train_labels_tensor, minlength=config['model_params']['num_classes'])
                num_classes = len(class_counts) # 获取实际的类别数量

                logging.info(f"训练集中原始类别计数: {class_counts.tolist()}")

                # 避免除零错误，给计数为0的类别一个极小的权重（等效于1/large_number）
                class_weights = 1.0 / (class_counts.float() + 1e-8) # 使用小值避免除零

                # 只提升类别 0 的权重
                lalv_boost_factor = 1.0 # !! 改回 1.0 !!
                if len(class_weights) > 0:
                    original_weight_0 = class_weights[0].item()
                    class_weights[0] *= lalv_boost_factor
                    # 更新日志记录，如果 boost_factor 为 1.0 则不必特别强调提升
                    if lalv_boost_factor != 1.0:
                        logging.info(f"原始类别0权重: {original_weight_0:.4f}, 提升后: {class_weights[0].item():.4f} (因子: {lalv_boost_factor})")
                    else:
                        logging.info(f"类别0权重: {class_weights[0].item():.4f} (提升因子为 1.0)")

                logging.info(f"调整后的类别权重 (用于采样器): {class_weights.tolist()}")

                # 为训练集中的每个样本分配权重
                sample_weights = [class_weights[label].item() for label in train_labels]

                # 创建加权随机采样器
                sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
                logging.info(f"为训练集创建了WeightedRandomSampler")
                shuffle_flag = False # 使用 sampler 时 shuffle 必须为 False
            else:
                # 不使用类别平衡，创建标准的子集随机采样器
                sampler = SubsetRandomSampler(train_indices)
                logging.info(f"为训练集创建了SubsetRandomSampler")
                shuffle_flag = True # 不使用 sampler 时可以 shuffle

            # 创建数据加载器
            train_loader = DataLoader(
                dataset,
                batch_size=config['training_params']['batch_size'],
                sampler=sampler,  # 使用上面条件创建的 sampler
                collate_fn=dataset.collate_fn,
                num_workers=config.get('training_params', {}).get('num_workers', 4),
                shuffle=shuffle_flag
            )
            logging.info(f"训练集DataLoader已创建")

            # 验证集和测试集加载器保持不变
            val_loader = DataLoader(
                dataset,
                batch_size=config['training_params']['batch_size'],
                sampler=SubsetRandomSampler(val_indices),
                collate_fn=dataset.collate_fn,
                num_workers=config.get('training_params', {}).get('num_workers', 4)
            )

            test_loader = DataLoader(
                dataset,
                batch_size=config['training_params']['batch_size'],
                sampler=SubsetRandomSampler(test_indices),
                collate_fn=dataset.collate_fn,
                num_workers=config.get('training_params', {}).get('num_workers', 4)
            )
            # -- 结束修改DataLoader创建逻辑 --

            trainer = EmotionRecognitionTrainer(
                config=config
            )

            # 设置训练和验证数据加载器
            trainer.train_loader = train_loader
            trainer.val_loader = val_loader
            trainer.test_loader = test_loader

            # 打印数据集信息
            logging_module.info(f"数据集划分情况:")
            logging_module.info(f"- 总样本数: {dataset_size}")
            logging_module.info(
                f"- 训练集: {len(train_indices)}个样本 ({len(train_indices) / dataset_size * 100:.1f}%)")
            logging_module.info(f"- 验证集: {len(val_indices)}个样本 ({len(val_indices) / dataset_size * 100:.1f}%)")
            logging_module.info(f"- 测试集: {len(test_indices)}个样本 ({len(test_indices) / dataset_size * 100:.1f}%)")

            trainer.train()
            logging_module.info("模型训练完成")

            # 在训练完成后对测试集进行评估
            logging_module.info("开始对测试集进行评估...")
            test_results = trainer.test(use_ensemble=False)

            if test_results:
                logging_module.info("=" * 80)
                logging_module.info("测试集最终评估结果")
                logging_module.info("=" * 80)

                # 输出主要评估指标
                if isinstance(test_results, dict):
                    # 总体性能指标
                    if 'accuracy' in test_results:
                        logging_module.info(f"总体准确率: {test_results['accuracy']:.4f}")
                    if 'f1_weighted' in test_results:
                        logging_module.info(f"加权F1分数: {test_results['f1_weighted']:.4f}")
                    if 'f1_macro' in test_results:
                        logging_module.info(f"宏平均F1分数: {test_results['f1_macro']:.4f}")

                    # 多模态和单模态性能
                    if 'multimodal' in test_results:
                        logging_module.info("-" * 50)
                        logging_module.info("多模态模型性能:")
                        logging_module.info(f"准确率: {test_results['multimodal'].get('accuracy', 0):.4f}")
                        logging_module.info(f"加权F1分数: {test_results['multimodal'].get('f1_weighted', 0):.4f}")

                    if 'physio_only' in test_results:
                        logging_module.info("-" * 50)
                        logging_module.info("单模态模型性能:")
                        logging_module.info(f"准确率: {test_results['physio_only'].get('accuracy', 0):.4f}")
                        logging_module.info(f"加权F1分数: {test_results['physio_only'].get('f1_weighted', 0):.4f}")

                logging_module.info("=" * 80)

                # 保存测试结果到文件
                test_results_path = os.path.join(config['paths']['log_dir'], 'test_results.json')
                try:
                    # 转换测试结果为可序列化的格式
                    serializable_results = {}
                    for k, v in test_results.items():
                        if isinstance(v, dict):
                            serializable_results[k] = {k2: float(v2) if isinstance(v2, (float, int)) else v2
                                                       for k2, v2 in v.items()}
                        elif isinstance(v, (float, int)):
                            serializable_results[k] = float(v)
                        else:
                            serializable_results[k] = v

                    with open(test_results_path, 'w') as f:
                        json.dump(serializable_results, f, indent=4)
                    logging_module.info(f"测试结果已保存至: {test_results_path}")
                except Exception as e:
                    logging_module.error(f"保存测试结果时出错: {str(e)}")
            else:
                logging_module.error("测试集评估失败")

            # 训练结束后直接显示训练指标图表和混淆矩阵
            try:
                logging_module.info("正在显示训练指标图表和混淆矩阵...")
                trainer._show_training_plots(trainer.history)
            except Exception as e:
                logging_module.error(f"显示图表时出错: {str(e)}")
                logging_module.error(traceback.format_exc())

            # 同时也保存训练历史图表到文件
            log_dir = config['paths']['log_dir']
            os.makedirs(log_dir, exist_ok=True)
            plot_training_history(
                trainer.history,
                os.path.join(log_dir, 'training_history.png'),
                title='Standard Training Metrics'
            )
            logging_module.info(f"训练历史图表已保存到: {os.path.join(log_dir, 'training_history.png')}")

    except Exception as e:
        # 如果在配置加载之前发生错误，使用基本的日志记录
        if 'logger' not in locals():
            logging.basicConfig(level=logging.ERROR)
            logging.error(f"初始化过程中发生错误: {str(e)}")
            logging.error(traceback.format_exc())
        else:
            logging_module.error(f"程序执行过程中发生错误: {str(e)}")
            logging_module.error(traceback.format_exc())


if __name__ == '__main__':
    import sys
    import argparse

    # 创建参数解析器
    parser = argparse.ArgumentParser(description='多模态情感识别系统')

    # 添加参数
    parser.add_argument('-v', '--verbose', action='store_true', help='显示详细日志')
    parser.add_argument('-c', '--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('-k', '--kfold', action='store_true', help='使用K折交叉验证')
    parser.add_argument('--folds', type=int, default=5, help='K折交叉验证的折数，默认为5')

    # 解析参数
    args = parser.parse_args()

    # 调用main函数
    main(
        config_path=args.config,
        verbose=args.verbose,
        use_kfold=args.kfold,
        k_folds=args.folds
    )