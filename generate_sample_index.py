#!/usr/bin/env python3
"""
生成样本索引文件 (sample_index.json)
用于 K-EmoCon Stage 1 标准训练

扫描数据目录，为每个样本生成索引，包含：
- 音频特征路径 (Wav2Vec .pt文件)
- 生理信号路径 (.npz文件)
- 标签信息 (arousal, valence)
"""

import json
import logging
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import Dict, List
import argparse
import yaml

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_kemo_filename(filename: str) -> Dict:
    """
    解析 K-EmoCon 文件名: p{pid}_{segment_id}.pt 或 p{pid}_{segment_id}.npz

    Args:
        filename: 文件名，如 "p01_0045.pt"

    Returns:
        Dict: {'participant_id': 'p01', 'segment_id': 45}
    """
    stem = Path(filename).stem
    parts = stem.split('_')

    if len(parts) == 2 and parts[0].startswith('p'):
        participant_id = parts[0]  # p01, p02, ...
        segment_id = int(parts[1])  # 0045 -> 45

        return {
            'participant_id': participant_id,
            'segment_id': segment_id
        }

    raise ValueError(f"无法解析文件名: {filename}")


def load_physio_labels(physio_file: Path) -> Dict:
    """
    从生理信号 .npz 文件中加载标签信息

    Args:
        physio_file: 生理信号文件路径

    Returns:
        Dict: {'arousal': float, 'valence': float}
    """
    try:
        data = np.load(physio_file, allow_pickle=True)

        # K-EmoCon 的标签可能存储在不同的键中
        # 尝试多种可能的键名
        arousal = 0.0
        valence = 0.0

        # 尝试直接读取（K-EmoCon使用mean_arousal和mean_valence）
        if 'mean_arousal' in data:
            arousal = float(data['mean_arousal'])
        elif 'arousal' in data:
            arousal = float(data['arousal'])
        elif 'arousal_mean' in data:
            arousal = float(data['arousal_mean'])

        if 'mean_valence' in data:
            valence = float(data['mean_valence'])
        elif 'valence' in data:
            valence = float(data['valence'])
        elif 'valence_mean' in data:
            valence = float(data['valence_mean'])

        # 如果都是0，尝试从metadata读取
        if arousal == 0.0 and valence == 0.0:
            if 'metadata' in data:
                metadata = data['metadata'].item() if isinstance(data['metadata'], np.ndarray) else data['metadata']
                if isinstance(metadata, dict):
                    arousal = float(metadata.get('arousal', metadata.get('arousal_mean', 0.0)))
                    valence = float(metadata.get('valence', metadata.get('valence_mean', 0.0)))

        # 调试信息 - 总是打印前几个文件的信息
        logger.debug(f"{physio_file.name} - arousal={arousal:.4f}, valence={valence:.4f}, 可用键: {list(data.keys())}")

        return {
            'arousal': arousal,
            'valence': valence
        }
    except Exception as e:
        logger.warning(f"无法从 {physio_file.name} 加载标签: {e}")
        return {
            'arousal': 0.0,
            'valence': 0.0
        }


def generate_sample_index(wav2vec_dir: str, physio_dir: str, output_path: str) -> Dict:
    """
    生成样本索引

    Args:
        wav2vec_dir: Wav2Vec特征目录
        physio_dir: 生理信号目录
        output_path: 输出JSON文件路径

    Returns:
        Dict: 样本索引
    """
    wav2vec_path = Path(wav2vec_dir)
    physio_path = Path(physio_dir)

    # 扫描 Wav2Vec 特征文件
    wav2vec_files = sorted(list(wav2vec_path.glob('**/*.pt')))
    logger.info(f"扫描 Wav2Vec 目录: {wav2vec_dir}")
    logger.info(f"找到 {len(wav2vec_files)} 个音频特征文件")

    # 扫描生理信号文件
    physio_files = sorted(list(physio_path.glob('**/*.npz')))
    logger.info(f"扫描生理信号目录: {physio_dir}")
    logger.info(f"找到 {len(physio_files)} 个生理信号文件")

    # 构建生理信号文件映射 (participant_id, segment_id) -> file_path
    physio_map = {}
    for physio_file in physio_files:
        try:
            info = parse_kemo_filename(physio_file.name)
            key = (info['participant_id'], info['segment_id'])
            physio_map[key] = physio_file
        except Exception as e:
            logger.warning(f"跳过生理信号文件 {physio_file.name}: {e}")

    # 生成样本索引
    sample_index = {
        'multimodal': [],  # 有音频+生理信号的样本
        'physio_only': []  # 只有生理信号的样本
    }

    multimodal_count = 0
    physio_only_count = 0

    # 处理音频特征文件
    for wav2vec_file in wav2vec_files:
        try:
            info = parse_kemo_filename(wav2vec_file.name)
            participant_id = info['participant_id']
            segment_id = info['segment_id']

            key = (participant_id, segment_id)

            # 检查是否有对应的生理信号
            if key in physio_map:
                physio_file = physio_map[key]

                # 加载标签
                labels = load_physio_labels(physio_file)

                # 生成样本ID
                sample_id = f"{participant_id}_{segment_id:04d}"

                # 添加到多模态样本
                sample_index['multimodal'].append({
                    'sample_id': sample_id,
                    'participant_id': participant_id,
                    'segment_id': segment_id,
                    'audio_path': str(wav2vec_file),
                    'physio_path': str(physio_file),
                    'arousal': labels['arousal'],
                    'valence': labels['valence'],
                    'has_audio': True
                })

                multimodal_count += 1
            else:
                logger.debug(f"音频文件 {wav2vec_file.name} 没有对应的生理信号")

        except Exception as e:
            logger.warning(f"处理音频文件失败 {wav2vec_file.name}: {e}")

    # 处理只有生理信号的样本
    for key, physio_file in physio_map.items():
        participant_id, segment_id = key

        # 检查是否已经在多模态样本中
        sample_id = f"{participant_id}_{segment_id:04d}"
        if any(s['sample_id'] == sample_id for s in sample_index['multimodal']):
            continue

        try:
            # 加载标签
            labels = load_physio_labels(physio_file)

            # 添加到单模态样本
            sample_index['physio_only'].append({
                'sample_id': sample_id,
                'participant_id': participant_id,
                'segment_id': segment_id,
                'audio_path': None,
                'physio_path': str(physio_file),
                'arousal': labels['arousal'],
                'valence': labels['valence'],
                'has_audio': False
            })

            physio_only_count += 1

        except Exception as e:
            logger.warning(f"处理生理信号文件失败 {physio_file.name}: {e}")

    # 统计信息
    total_samples = multimodal_count + physio_only_count
    logger.info("\n=== 样本索引统计 ===")
    logger.info(f"总样本数: {total_samples}")
    logger.info(f"  多模态样本 (音频+生理): {multimodal_count}")
    logger.info(f"  单模态样本 (仅生理): {physio_only_count}")

    # 统计参与者分布
    participants = defaultdict(int)
    for sample in sample_index['multimodal'] + sample_index['physio_only']:
        participants[sample['participant_id']] += 1

    logger.info(f"\n参与者分布:")
    for pid in sorted(participants.keys()):
        logger.info(f"  {pid}: {participants[pid]} 样本")

    # 保存索引文件
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(sample_index, f, indent=2, ensure_ascii=False)

    logger.info(f"\n样本索引已保存到: {output_path}")

    return sample_index


def main():
    parser = argparse.ArgumentParser(description='生成K-EmoCon样本索引文件')
    parser.add_argument('--wav2vec_dir', type=str, required=True,
                        help='Wav2Vec特征目录')
    parser.add_argument('--physio_dir', type=str, required=True,
                        help='生理信号目录')
    parser.add_argument('--output', type=str, default='sample_index.json',
                        help='输出JSON文件路径')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='配置文件路径（可选，用于自动读取路径）')

    args = parser.parse_args()

    # 如果提供了配置文件，从中读取路径
    if args.config and Path(args.config).exists():
        with open(args.config, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        wav2vec_dir = args.wav2vec_dir or config['paths']['wav2vec_features_dir']
        physio_dir = args.physio_dir or config['paths']['processed_physio_dir']
        output = args.output or str(Path(config['paths']['data_dir']) / 'sample_index.json')
    else:
        wav2vec_dir = args.wav2vec_dir
        physio_dir = args.physio_dir
        output = args.output

    generate_sample_index(wav2vec_dir, physio_dir, output)


if __name__ == '__main__':
    main()
