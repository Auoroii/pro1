import os
import json
import logging
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
from dataclasses import dataclass
import traceback
import torch.nn.functional as F
from collections import Counter, defaultdict
import random

try:
    from torch_geometric.data import Data
except ImportError:
    print("Warning: torch_geometric not installed. KemoGraphDataset will fail.")


@dataclass
class KemoDatasetConfig:
    """K-EmoCon数据集配置类"""
    # 数据路径
    data_dir: str  # 多模态数据集根目录
    wav2vec_features_dir: str  # Wav2Vec特征目录

    # 数据处理参数
    window_size: float = 5.0
    hop_size: float = 5.0
    sample_rate: int = 16000

    # 特征参数
    wav2vec_dim: int = 768
    physio_dim: int = 4  # BVP, EDA, TEMP, ECG
    target_physio_length: int = 20  # 4Hz * 5秒
    target_audio_length: int = 250  # 50Hz * 5秒 (Wav2Vec2 default)

    # GNN Graph Parameters
    graph_window_size: int = 60  # Number of nodes per graph window
    graph_window_overlap: int = 30  # Overlap between windows

    # 数据集划分
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # 数据增强参数
    use_augmentation: bool = False
    noise_level: float = 0.005

    def __post_init__(self):
        """验证配置参数"""
        assert abs(self.train_ratio + self.val_ratio + self.test_ratio - 1.0) < 1e-6, "数据集划分比例之和必须为1"
        assert 0 < self.window_size <= 10.0, "窗口大小必须在0-10秒之间"
        assert 0 < self.hop_size <= self.window_size, "hop size必须小于等于窗口大小"


class KemoDataTransform:
    """K-EmoCon数据转换和增强类"""

    def __init__(self, config: KemoDatasetConfig):
        self.config = config
        self.logger = logging.getLogger('kemo_transform')

    def audio_transform(self, audio_features: np.ndarray) -> torch.Tensor:
        """
        转换音频特征为张量

        Args:
            audio_features: Wav2Vec音频特征 (time_steps, 768)

        Returns:
            torch.Tensor: 处理后的音频特征张量
        """
        try:
            # 确保是2D数组
            if audio_features.ndim == 1:
                audio_features = audio_features.reshape(1, -1)

            # 转换为tensor
            audio_tensor = torch.from_numpy(audio_features).float()

            # 数据增强（如果启用）
            if self.config.use_augmentation:
                audio_tensor = self._augment_audio(audio_tensor)

            return audio_tensor

        except Exception as e:
            self.logger.error(f"音频特征转换失败: {str(e)}")
            # 返回零张量作为后备
            return torch.zeros((1, self.config.wav2vec_dim))

    def physio_transform(self, physio_data: Dict[str, np.ndarray]) -> torch.Tensor:
        """
        转换生理信号为张量

        Args:
            physio_data: 包含BVP, EDA, TEMP, ECG信号的字典

        Returns:
            torch.Tensor: 处理后的生理信号张量 (time_steps, 4)
        """
        try:
            # 提取4种生理信号
            bvp = physio_data.get('bvp', np.array([]))
            eda = physio_data.get('eda', np.array([]))
            temp = physio_data.get('temp', np.array([]))
            ecg = physio_data.get('ecg', np.array([]))

            # 确保信号长度一致
            lengths = [len(sig) for sig in [bvp, eda, temp, ecg] if len(sig) > 0]
            min_length = min(lengths) if lengths else 0

            if min_length == 0:
                self.logger.warning("生理信号为空，返回零张量")
                return torch.zeros((self.config.target_physio_length, 4))

            # 截取或填充到目标长度
            target_length = self.config.target_physio_length

            signals = []
            for sig in [bvp, eda, temp, ecg]:
                if len(sig) >= target_length:
                    # 截取
                    sig = sig[:target_length]
                else:
                    # 填充（使用最后一个值）
                    sig = np.pad(sig, (0, target_length - len(sig)), mode='edge')
                signals.append(sig)

            # 合并信号
            physio_combined = np.stack(signals, axis=1)  # (time_steps, 4)

            # 转换为tensor
            physio_tensor = torch.from_numpy(physio_combined).float()

            # 数据增强（如果启用）
            if self.config.use_augmentation:
                physio_tensor = self._augment_physio(physio_tensor)

            return physio_tensor

        except Exception as e:
            self.logger.error(f"生理信号转换失败: {str(e)}")
            # 返回零张量作为后备
            return torch.zeros((self.config.target_physio_length, 4))

    def _augment_audio(self, audio_tensor: torch.Tensor) -> torch.Tensor:
        """音频数据增强"""
        if random.random() < 0.5:  # 50%概率应用增强
            # 添加高斯噪声
            noise = torch.normal(0, self.config.noise_level, audio_tensor.shape)
            audio_tensor = audio_tensor + noise

        return audio_tensor

    def _augment_physio(self, physio_tensor: torch.Tensor) -> torch.Tensor:
        """生理信号数据增强"""
        if random.random() < 0.5:  # 50%概率应用增强
            # 添加高斯噪声
            noise = torch.normal(0, self.config.noise_level, physio_tensor.shape)
            physio_tensor = physio_tensor + noise

        return physio_tensor


class KemoDataset(Dataset):
    """K-EmoCon多模态情感数据集 - 精简版，对齐NNIME架构"""

    def __init__(self, config: KemoDatasetConfig, split: str = 'train',
                 transform: Optional[KemoDataTransform] = None):
        """
        初始化K-EmoCon数据集

        Args:
            config: 数据集配置
            split: 数据集划分 ('train', 'val', 'test')
            transform: 数据变换器
        """
        self.config = config
        self.split = split
        self.transform = transform or KemoDataTransform(config)
        self.logger = logging.getLogger(f'kemo_dataset_{split}')

        # 加载数据索引
        self.sample_index = self._load_sample_index()

        # 划分数据集
        self.samples = self._split_dataset()

        # 统计信息
        self.stats = self._compute_statistics()

        self.logger.info(f"加载{split}数据集完成: {len(self.samples)}个样本")

    def _load_sample_index(self) -> Dict:
        """加载样本索引文件"""
        try:
            index_path = Path(self.config.data_dir) / 'sample_index.json'

            if not index_path.exists():
                raise FileNotFoundError(f"样本索引文件不存在: {index_path}")

            with open(index_path, 'r', encoding='utf-8') as f:
                raw_index = json.load(f)

            # 转换数据结构：从分组列表转换为以sample_id为键的字典
            sample_index = {}

            # 处理多模态样本
            if 'multimodal' in raw_index:
                for sample in raw_index['multimodal']:
                    sample_id = sample['sample_id']
                    sample['has_audio'] = True
                    sample['modality'] = 'multimodal'
                    sample_index[sample_id] = sample

            # 处理单模态样本（仅生理信号）
            if 'physio_only' in raw_index:
                for sample in raw_index['physio_only']:
                    sample_id = sample['sample_id']
                    sample['has_audio'] = False
                    sample['modality'] = 'physio_only'
                    sample_index[sample_id] = sample

            self.logger.info(f"成功加载样本索引: {len(sample_index)}个样本")
            self.logger.info(f"  多模态样本: {len([s for s in sample_index.values() if s.get('has_audio', False)])}个")
            self.logger.info(
                f"  单模态样本: {len([s for s in sample_index.values() if not s.get('has_audio', False)])}个")

            return sample_index

        except Exception as e:
            self.logger.error(f"加载样本索引失败: {str(e)}")
            raise

    def _split_dataset(self) -> List[Dict]:
        """按四象限标签进行分层划分数据集"""
        try:
            # 按四个象限的标准顺序获取计数
            quadrant_samples = defaultdict(list)

            for sample_id, sample_info in self.sample_index.items():
                # 获取象限标签
                quadrant = self._get_quadrant_label(sample_info)

                quadrant_samples[quadrant].append({
                    'sample_id': sample_id,
                    'sample_info': sample_info
                })

            # 对每个象限内的样本进行随机划分
            random.seed(42)  # 确保结果可复现

            selected_samples = []
            quadrant_stats = {}

            for quadrant, samples in quadrant_samples.items():
                # 打乱样本顺序
                random.shuffle(samples)

                total_samples = len(samples)
                train_end = int(total_samples * self.config.train_ratio)
                val_end = train_end + int(total_samples * self.config.val_ratio)

                # 根据split选择样本
                if self.split == 'train':
                    selected = samples[:train_end]
                elif self.split == 'val':
                    selected = samples[train_end:val_end]
                else:  # test
                    selected = samples[val_end:]

                selected_samples.extend(selected)
                quadrant_stats[quadrant] = len(selected)

                self.logger.info(f"{self.split}集 {quadrant}: {len(selected)}个样本 (总{total_samples}个)")

            # 打乱最终样本顺序
            random.shuffle(selected_samples)

            self.logger.info(f"{self.split}集包含{len(selected_samples)}个样本，四象限分布: {quadrant_stats}")
            return selected_samples

        except Exception as e:
            self.logger.error(f"数据集划分失败: {str(e)}")
            raise

    def _get_quadrant_label(self, sample_info: Dict) -> str:
        """根据arousal和valence获取象限标签"""
        arousal = sample_info.get('arousal', 0.0)
        valence = sample_info.get('valence', 0.0)

        # K-EmoCon使用3.0作为阈值
        threshold = 3.0

        if arousal >= threshold and valence >= threshold:
            return 'HAHV'  # 高唤醒高效价
        elif arousal >= threshold and valence < threshold:
            return 'HALV'  # 高唤醒低效价
        elif arousal < threshold and valence >= threshold:
            return 'LAHV'  # 低唤醒高效价
        else:
            return 'LALV'  # 低唤醒低效价

    def _compute_statistics(self) -> Dict:
        """计算数据集统计信息"""
        stats = {
            'total_samples': len(self.samples),
            'multimodal_samples': 0,
            'physio_only_samples': 0,
            'quadrant_distribution': Counter(),
            'participant_distribution': Counter()
        }

        for sample in self.samples:
            sample_info = sample['sample_info']

            # 模态统计
            if sample_info.get('has_audio', False):
                stats['multimodal_samples'] += 1
            else:
                stats['physio_only_samples'] += 1

            # 象限分布
            quadrant = self._get_quadrant_label(sample_info)
            stats['quadrant_distribution'][quadrant] += 1

            # 参与者分布
            participant = sample_info.get('participant_id', 'unknown')
            stats['participant_distribution'][participant] += 1

        return stats

    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str, int]]:
        """
        获取单个样本

        Args:
            idx: 样本索引

        Returns:
            Dict: 包含音频特征、生理信号、标签等的字典
        """
        try:
            sample = self.samples[idx]
            sample_id = sample['sample_id']
            sample_info = sample['sample_info']

            # 加载多模态数据（生理信号和音频特征）
            physio_data, audio_data = self._load_multimodal_data(sample_info)

            # 转换生理信号
            physio_tensor = self.transform.physio_transform(physio_data)

            # 获取参与者ID
            participant_id = sample_info.get('participant_id', 'unknown')

            # 准备返回的数据
            item = {
                'physio': physio_tensor,
                'sample_id': sample_id,
                'speaker': participant_id
            }

            # 转换音频特征（如果存在）
            if audio_data is not None and sample_info.get('has_audio', False):
                try:
                    audio_tensor = self.transform.audio_transform(audio_data)
                    item['audio'] = audio_tensor
                except Exception as e:
                    self.logger.warning(f"转换音频特征失败 {sample_id}: {str(e)}")
                    item['audio'] = None
            else:
                item['audio'] = None

            # 添加标签
            item.update(self._get_labels(sample_info))

            # 添加模态信息
            has_audio = item['audio'] is not None
            item['modality'] = 'multimodal' if has_audio else 'physio_only'

            return item

        except Exception as e:
            self.logger.error(f"获取样本 {idx} 失败: {str(e)}")
            # 返回默认数据
            return self._get_default_item()

    def _load_multimodal_data(self, sample_info: Dict) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:
        """加载多模态数据"""
        try:
            # 加载生理信号
            physio_data = self._load_physio_data(sample_info)

            # 加载音频特征
            audio_data = None
            if sample_info.get('has_audio', False):
                audio_data = self._load_audio_features(sample_info)

            return physio_data, audio_data

        except Exception as e:
            self.logger.error(f"加载多模态数据失败 {sample_info.get('sample_id', 'unknown')}: {str(e)}")
            return {'bvp': np.array([]), 'eda': np.array([]), 'temp': np.array([]), 'ecg': np.array([])}, None

    def _load_physio_data(self, sample_info: Dict) -> Dict[str, np.ndarray]:
        """加载生理信号数据"""
        try:
            physio_path = sample_info.get('physio_path', '')

            if not physio_path or not os.path.exists(physio_path):
                self.logger.warning(f"生理信号文件不存在: {physio_path}")
                return {'bvp': np.array([]), 'eda': np.array([]), 'temp': np.array([]), 'ecg': np.array([])}

            # 加载.npz文件
            data = np.load(physio_path)

            # 提取4种生理信号
            physio_data = {
                'bvp': data.get('bvp', np.array([])),
                'eda': data.get('eda', np.array([])),
                'temp': data.get('temp', np.array([])),
                'ecg': data.get('ecg', np.array([]))
            }

            return physio_data

        except Exception as e:
            self.logger.error(f"加载生理信号失败: {str(e)}")
            return {'bvp': np.array([]), 'eda': np.array([]), 'temp': np.array([]), 'ecg': np.array([])}

    def _load_audio_features(self, sample_info: Dict) -> Optional[np.ndarray]:
        """加载Wav2Vec音频特征"""
        try:
            audio_path = sample_info.get('audio_path', '')

            if not audio_path or not os.path.exists(audio_path):
                self.logger.warning(f"音频特征文件不存在: {audio_path}")
                return None

            # 加载.pt或.npz文件
            if audio_path.endswith('.pt'):
                audio_features = torch.load(audio_path, map_location='cpu').numpy()
            elif audio_path.endswith('.npz'):
                data = np.load(audio_path)
                audio_features = data.get('features', data.get('audio_features', None))
            else:
                self.logger.warning(f"不支持的音频特征格式: {audio_path}")
                return None

            return audio_features

        except Exception as e:
            self.logger.error(f"加载音频特征失败: {str(e)}")
            return None

    def _get_labels(self, sample_info: Dict) -> Dict[str, Union[int, float]]:
        """获取样本标签"""
        labels = {}

        # 唤醒效价四象限标签
        quadrant_mapping = {
            'LALV': 0,  # 低唤醒低效价
            'LAHV': 1,  # 低唤醒高效价
            'HALV': 2,  # 高唤醒低效价
            'HAHV': 3  # 高唤醒高效价
        }

        quadrant = self._get_quadrant_label(sample_info)
        labels['quadrant_label'] = quadrant_mapping.get(quadrant, 0)

        # 连续值的唤醒度和效价
        labels['arousal'] = sample_info.get('arousal', 0.0)
        labels['valence'] = sample_info.get('valence', 0.0)

        return labels

    def _get_default_item(self) -> Dict[str, Union[torch.Tensor, str, int]]:
        """获取默认样本（用于错误处理）"""
        return {
            'physio': torch.zeros((self.config.target_physio_length, 4)),
            'audio': None,
            'sample_id': 'default',
            'speaker': 'unknown',
            'quadrant_label': 0,
            'arousal': 0.0,
            'valence': 0.0,
            'modality': 'physio_only'
        }

    def get_class_weights(self) -> torch.Tensor:
        """计算类别权重（用于不平衡数据集）"""
        # 按四个象限的标准顺序获取计数
        quadrant_order = ['LALV', 'LAHV', 'HALV', 'HAHV']  # 对应标签 0, 1, 2, 3
        quadrant_counts = []

        for quadrant in quadrant_order:
            count = self.stats['quadrant_distribution'].get(quadrant, 0)
            quadrant_counts.append(max(count, 1))  # 避免除零错误

        total_samples = sum(quadrant_counts)

        # 计算逆频率权重
        weights = []
        for count in quadrant_counts:
            weights.append(total_samples / (4 * count))  # 4是类别数

        self.logger.info(f"象限计数: {dict(zip(quadrant_order, quadrant_counts))}")
        self.logger.info(f"类别权重: {weights}")

        return torch.tensor(weights, dtype=torch.float32)

    def print_statistics(self):
        """打印数据集统计信息"""
        print(f"\n=== {self.split.upper()} 数据集统计 ===")
        print(f"总样本数: {self.stats['total_samples']}")
        print(f"多模态样本: {self.stats['multimodal_samples']}")
        print(f"单模态样本: {self.stats['physio_only_samples']}")

        print("\n象限分布:")
        quadrant_names = {'LALV': '低唤醒低效价', 'LAHV': '低唤醒高效价',
                          'HALV': '高唤醒低效价', 'HAHV': '高唤醒高效价'}
        for quadrant, count in self.stats['quadrant_distribution'].items():
            percentage = count / self.stats['total_samples'] * 100
            name = quadrant_names.get(quadrant, quadrant)
            print(f"  {name}: {count} ({percentage:.1f}%)")


def create_data_loaders(config: KemoDatasetConfig, batch_size: int = 32,
                        num_workers: int = 4) -> Tuple[torch.utils.data.DataLoader, ...]:
    """
    创建数据加载器

    Args:
        config: 数据集配置
        batch_size: 批量大小
        num_workers: 工作进程数

    Returns:
        Tuple: (train_loader, val_loader, test_loader)
    """
    # 创建变换器
    transform = KemoDataTransform(config)

    # 创建数据集
    train_dataset = KemoDataset(config, 'train', transform)
    val_dataset = KemoDataset(config, 'val', transform)
    test_dataset = KemoDataset(config, 'test', transform)

    # 自定义collate函数处理None值
    def collate_fn(batch):
        """处理批次数据，支持多模态和单模态样本混合，并生成正确的2D Padding Mask"""
        # 分离有音频和无音频的样本
        audio_samples = [item for item in batch if item['audio'] is not None]

        # 准备批次数据
        batch_data = {
            'physio': torch.stack([item['physio'] for item in batch]),
            'quadrant_labels': torch.tensor([item['quadrant_label'] for item in batch], dtype=torch.long),
            'arousal': torch.tensor([item['arousal'] for item in batch], dtype=torch.float),
            'valence': torch.tensor([item['valence'] for item in batch], dtype=torch.float),
            'sample_ids': [item['sample_id'] for item in batch],
            'speakers': [item['speaker'] for item in batch]
        }

        # 处理音频特征与2D Padding Mask
        if audio_samples:
            # 收集所有音频张量
            audio_tensors = [item['audio'] for item in audio_samples]

            # 确定最大序列长度和特征维度
            max_seq_len = max(t.shape[0] for t in audio_tensors)
            feat_dim = audio_tensors[0].shape[1]

            # 初始化全零的批次张量和2D Mask
            # Mask: True (1) = 有效数据, False (0) = Padding/无数据
            full_audio_batch = torch.zeros(len(batch), max_seq_len, feat_dim)
            audio_mask = torch.zeros(len(batch), max_seq_len, dtype=torch.bool)

            # 填充数据和Mask
            audio_idx = 0
            for i, item in enumerate(batch):
                if item['audio'] is not None:
                    tensor = item['audio']  # [Seq_Len, Dim]
                    seq_len = tensor.shape[0]

                    # 填入真实音频数据
                    full_audio_batch[i, :seq_len, :] = tensor

                    # 设置Mask：前seq_len位为True（有效）
                    audio_mask[i, :seq_len] = True
                    audio_idx += 1
                # 单模态样本：保持全0，Mask全False

            batch_data['audio'] = full_audio_batch
            batch_data['audio_mask'] = audio_mask
        else:
            # 如果整个批次都没有音频
            batch_data['audio'] = None
            batch_data['audio_mask'] = None

        return batch_data

    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=collate_fn, pin_memory=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn, pin_memory=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn, pin_memory=True
    )

    return train_loader, val_loader, test_loader


class KemoGraphDataset(KemoDataset):
    """
    K-EmoCon Graph Dataset for Stage 2 Interaction Modeling.
    Groups samples by participant/session and constructs a graph where:
    - Nodes: Audio/Physio segments
    - Edges: Temporal and interaction connections (rails / rungs / cross)

    CRITICAL: Uses session-level splitting instead of segment-level splitting
    to ensure complete conversations are preserved for graph construction.
    """

    def _split_dataset(self) -> List[Dict]:
        """Session-level split for Stage 2 graph dataset.

        覆盖父类按象限标签分层的划分逻辑，改为按 Session 划分，
        确保同一会话的所有切片（包括双方参与者）不会被打散到不同 split。
        """
        from collections import defaultdict
        import random

        try:
            # 1. 将所有样本按 Session 归类
            session_map: Dict[str, List[Dict]] = defaultdict(list)
            for sample_id, sample_info in self.sample_index.items():
                participant_id = sample_info.get('participant_id', 'unknown')
                session_id = self._infer_session_id(participant_id)

                session_map[session_id].append({
                    'sample_id': sample_id,
                    'sample_info': sample_info
                })

            # 2. 获取所有 Session ID 并排序（保证确定性）
            all_sessions = sorted(list(session_map.keys()))

            # 3. 使用固定种子打乱 Session 顺序
            random.seed(42)
            random.shuffle(all_sessions)

            # 4. 计算划分索引
            total = len(all_sessions)
            train_end = int(total * self.config.train_ratio)
            val_end = train_end + int(total * self.config.val_ratio)

            if self.split == 'train':
                target_sessions = all_sessions[:train_end]
            elif self.split == 'val':
                target_sessions = all_sessions[train_end:val_end]
            else:  # 'test'
                target_sessions = all_sessions[val_end:]

            # 5. 收集目标 Session 的所有样本
            selected_samples: List[Dict] = []
            for sid in target_sessions:
                selected_samples.extend(session_map[sid])

            self.logger.info(
                f"Session-level Split ({self.split}): Assigned {len(target_sessions)} sessions, "
                f"total segments in split: {len(selected_samples)}"
            )

            return selected_samples

        except Exception as e:
            self.logger.error(f"Session-level split failed: {str(e)}")
            raise

    def __init__(self, config: KemoDatasetConfig, split: str = 'train',
                 transform: Optional[KemoDataTransform] = None):
        # Initialize parent to setup logging, transforms, and perform split
        super().__init__(config, split, transform)

        # Optionally load session index (not strictly required for graphs)
        self.session_index = self._load_session_index_for_graph()
        # Build timelines only from samples belonging to this split
        self.session_timelines = self._build_session_timelines()

        # Generate windows for all valid sessions in this split
        # self.windows is a list of tuples: (session_id, start_idx, end_idx)
        self.windows = self._generate_windows()

        self.logger.info(
            f"Graph Dataset ({split}): {len(self.session_timelines)} valid sessions after overlap filtering.")
        self.logger.info(
            f"Generated {len(self.windows)} graph windows (size={config.graph_window_size}, overlap={config.graph_window_overlap}).")

    def _load_session_index_for_graph(self) -> Dict:
        """Load participant-based index for graph construction (optional).

        对于当前图构建流程，我们主要依赖 sample_index 和 _infer_session_id，
        因此 session_index.json 缺失时不再抛出致命错误，只给出警告。
        """
        try:
            index_path = Path(self.config.data_dir) / 'session_index.json'
            if not index_path.exists():
                self.logger.warning(f"Session index file not found: {index_path}")
                return {}

            with open(index_path, 'r', encoding='utf-8') as f:
                session_index = json.load(f)
            return session_index

        except Exception as e:
            self.logger.error(f"Failed to load session index: {str(e)}")
            return {}

    def _build_session_timelines(self) -> Dict[str, List[Dict]]:
        """
        构建每个会话的时间线，并过滤掉非双人交互的会话。
        策略：只有当 Session 中两个说话人（A和B）都有数据，且重叠的 segment 数量满足阈值时，才保留该 Session。
        """
        from collections import defaultdict

        # 1. 将所有样本按 Session -> Segment -> Speaker 归桶
        session_buckets: Dict[str, Dict[int, Dict[int, Optional[Dict]]]] = defaultdict(
            lambda: defaultdict(lambda: {0: None, 1: None})
        )

        for sample in self.samples:
            sample_info = sample['sample_info']
            participant_id = sample_info.get('participant_id', 'unknown')
            # 推断 Session ID (例如 p09/p10 -> Session05)
            session_id = self._infer_session_id(participant_id)
            segment_id = sample_info.get('segment_id', 0)
            # 推断 Speaker Index (0 或 1)
            speaker_idx = self._infer_speaker_index(participant_id)

            seg_data = {
                'sample_id': sample['sample_id'],
                'sample_info': sample_info,
                'segment_id': segment_id,
                'speaker_idx': speaker_idx,
                'speaker_label': participant_id
            }

            # 存入桶中。如果同一位置已有数据，优先保留多模态（有音频）的数据
            current = session_buckets[session_id][segment_id][speaker_idx]
            has_audio = sample_info.get('has_audio', False)
            # 如果当前为空，或者当前是单模态而新数据是多模态，则更新
            if current is None or (not current['sample_info'].get('has_audio', False) and has_audio):
                session_buckets[session_id][segment_id][speaker_idx] = seg_data

        # 2. 过滤并构建时间线
        timelines = {}
        valid_session_count = 0
        dropped_session_count = 0

        # 严格对齐的阈值：至少有多少个时间步是两人都在的
        # K-EmoCon 的 segment 通常很多，设为 10 是一个很安全的下限，足以排除那些单人 Session
        OVERLAP_THRESHOLD = 10

        for session_id, seg_buckets in session_buckets.items():
            if not seg_buckets:
                continue

            # 统计该 Session 中双人同时存在的片段数
            overlap_count = 0
            for seg_id, speakers in seg_buckets.items():
                if speakers.get(0) is not None and speakers.get(1) is not None:
                    overlap_count += 1

            # --- 核心过滤逻辑 ---
            if overlap_count < OVERLAP_THRESHOLD:
                self.logger.info(
                    f"🚫 丢弃 Session {session_id}: 双人重叠片段不足 ({overlap_count} < {OVERLAP_THRESHOLD})，视为单人/无效会话。"
                )
                dropped_session_count += 1
                continue

            # 如果通过过滤，构建有序时间线
            sorted_seg_ids = sorted(seg_buckets.keys())
            if not sorted_seg_ids:
                continue

            min_seg = sorted_seg_ids[0]
            max_seg = sorted_seg_ids[-1]

            ordered_timesteps: List[Dict] = []
            # 填充时间线，保留真实的空缺（会在 __getitem__ 里变成占位符）
            # 但因为是高质量 Session，这里的空缺通常是短暂的 VAD 静音或缺失，而不是整个人消失
            for seg_id in range(min_seg, max_seg + 1):
                bucket = seg_buckets.get(seg_id, {0: None, 1: None})
                ordered_timesteps.append({
                    'segment_id': seg_id,
                    'speakers': {0: bucket.get(0), 1: bucket.get(1)}
                })

            timelines[session_id] = ordered_timesteps
            valid_session_count += 1
            self.logger.info(
                f"✅ 保留 Session {session_id}: 包含 {len(ordered_timesteps)} 个时间步 (双人重叠 {overlap_count} 个)"
            )

        self.logger.info(f"📊 会话过滤结果: 保留 {valid_session_count} 个, 丢弃 {dropped_session_count} 个")
        return timelines

    def _generate_windows(self) -> List[Tuple[str, int, int]]:
        """Generate sliding windows for all participants"""
        windows = []

        for session_id, timeline in self.session_timelines.items():
            num_nodes = len(timeline)

            if num_nodes < self.config.graph_window_size:
                # If timeline is shorter than window size, use entire timeline
                windows.append((session_id, 0, num_nodes))
            else:
                # Generate sliding windows
                step = self.config.graph_window_size - self.config.graph_window_overlap
                for start_idx in range(0, num_nodes - self.config.graph_window_size + 1, step):
                    end_idx = start_idx + self.config.graph_window_size
                    windows.append((session_id, start_idx, end_idx))

        return windows

    def __len__(self) -> int:
        """Return number of graph windows"""
        return len(self.windows)

    def __getitem__(self, idx: int) -> Data:
        """构建PyG Data对象，包含未压缩的序列特征"""
        try:
            session_id, start_idx, end_idx = self.windows[idx]
            timesteps = self.session_timelines[session_id][start_idx:end_idx]

            if len(timesteps) == 0:
                return Data(num_nodes=0, edge_index=torch.zeros((2, 0), dtype=torch.long))

            audio_list = []
            physio_list = []
            labels = []
            segment_ids: List[int] = []
            speaker_ids: List[int] = []
            speaker_label_map: Dict[int, str] = {}

            # Process each timestep, extracting both speakers
            segments = []
            for entry in timesteps:
                seg_id = entry['segment_id']
                speaker_map = entry.get('speakers', {})

                for speaker_idx in (0, 1):
                    seg = speaker_map.get(speaker_idx)
                    if seg is None:
                        # Create placeholder for missing speaker
                        seg = self._create_placeholder_segment(session_id, seg_id, speaker_idx)
                    segments.append(seg)
                    segment_ids.append(seg_id)
                    speaker_ids.append(speaker_idx)
                    speaker_label_map[speaker_idx] = seg.get('speaker_label', f'p{speaker_idx}')

            # Load features for each segment
            for seg in segments:
                sample_info = seg.get('sample_info', {})
                is_placeholder = seg.get('placeholder', False)

                if is_placeholder:
                    # Create zero features for placeholder
                    physio_tensor = torch.zeros((self.config.target_physio_length, 4))
                    audio_tensor = torch.zeros((self.config.target_audio_length, self.config.wav2vec_dim))
                    label = 0  # Default label
                else:
                    physio_data, audio_data = self._load_multimodal_data(sample_info)
                    physio_tensor = self.transform.physio_transform(physio_data)

                    if audio_data is not None and sample_info.get('has_audio', False):
                        audio_tensor = self.transform.audio_transform(audio_data)
                    else:
                        audio_tensor = torch.zeros((self.config.target_audio_length, self.config.wav2vec_dim))

                    audio_tensor = self._pad_audio_tensor(audio_tensor)
                    label_dict = self._get_labels(sample_info)
                    label = label_dict['quadrant_label']

                audio_list.append(audio_tensor)
                physio_list.append(physio_tensor)
                labels.append(label)

            x_audio = torch.stack(audio_list)  # [num_nodes, seq_len, dim]
            x_physio = torch.stack(physio_list)  # [num_nodes, physio_seq, channels]
            y = torch.tensor(labels, dtype=torch.long)

            def add_edge(edge_set, u, v):
                if u == v:
                    return
                edge_set.add((u, v))

            edge_set = set()

            # 1) 同说话人时序边 (Rails)
            speaker_tracks: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
            for node_idx, (seg_id, speaker_id) in enumerate(zip(segment_ids, speaker_ids)):
                speaker_tracks[speaker_id].append((seg_id, node_idx))

            for track in speaker_tracks.values():
                track.sort(key=lambda x: x[0])
                for i in range(len(track) - 1):
                    u = track[i][1]
                    v = track[i + 1][1]
                    add_edge(edge_set, u, v)
                    add_edge(edge_set, v, u)

            # 2) 同步交互边 (Rungs)
            segment_groups: Dict[int, List[int]] = defaultdict(list)
            for node_idx, seg_id in enumerate(segment_ids):
                segment_groups[seg_id].append(node_idx)

            for seg_nodes in segment_groups.values():
                if len(seg_nodes) < 2:
                    continue
                for i in range(len(seg_nodes)):
                    for j in range(i + 1, len(seg_nodes)):
                        u = seg_nodes[i]
                        v = seg_nodes[j]
                        if speaker_ids[u] == speaker_ids[v]:
                            continue
                        add_edge(edge_set, u, v)
                        add_edge(edge_set, v, u)

            # 3) 跨人时序边 (Cross) - 当前说话人影响下一时间步的另一说话人
            sorted_segments = sorted(segment_groups.keys())
            for idx_seg in range(len(sorted_segments) - 1):
                curr_seg = sorted_segments[idx_seg]
                next_seg = sorted_segments[idx_seg + 1]
                for u in segment_groups[curr_seg]:
                    for v in segment_groups[next_seg]:
                        if speaker_ids[u] != speaker_ids[v]:
                            add_edge(edge_set, u, v)

            if edge_set:
                edge_index_pairs = list(edge_set)
                edge_index = torch.tensor(edge_index_pairs, dtype=torch.long).t().contiguous()
            else:
                edge_index = torch.zeros((2, 0), dtype=torch.long)

            graph_data = Data(
                edge_index=edge_index,
                y=y,
                x_audio=x_audio,
                x_physio=x_physio,
                num_nodes=len(labels)
            )

            graph_data.segment_ids = torch.tensor(segment_ids, dtype=torch.long)
            graph_data.speakers = torch.tensor(speaker_ids, dtype=torch.long)

            max_speaker_idx = max(speaker_ids) if speaker_ids else -1
            speaker_id_to_name = [''] * (max_speaker_idx + 1)
            for idx_val, name in speaker_label_map.items():
                if idx_val < len(speaker_id_to_name):
                    speaker_id_to_name[idx_val] = name
            graph_data.speaker_id_to_name = speaker_id_to_name

            return graph_data

        except Exception as e:
            self.logger.error(f"Failed to get graph window {idx}: {str(e)}")
            return Data(num_nodes=0, edge_index=torch.zeros((2, 0), dtype=torch.long))

    @staticmethod
    def _safe_segment_id(raw_value, fallback_idx: int) -> int:
        """将任意格式的segment标识转换为整数，便于可视化排序"""
        if isinstance(raw_value, (int, np.integer)):
            return int(raw_value)
        if isinstance(raw_value, str):
            digits = ''.join(ch for ch in raw_value if ch.isdigit())
            if digits:
                try:
                    return int(digits)
                except ValueError:
                    pass
        return int(fallback_idx)

    @staticmethod
    def _infer_session_id(participant_id: str) -> str:
        """根据参与者编号推断会话ID (p01/p02 -> Session01 等)"""
        digits = ''.join(ch for ch in participant_id if ch.isdigit())
        if digits:
            try:
                pid = int(digits)
                session_num = (pid + 1) // 2
                return f"Session{session_num:02d}"
            except ValueError:
                pass
        return participant_id

    @staticmethod
    def _infer_speaker_index(participant_id: str) -> int:
        """根据参与者编号推断说话人序号 (奇数=0, 偶数=1)"""
        digits = ''.join(ch for ch in participant_id if ch.isdigit())
        if digits:
            try:
                pid = int(digits)
                return 0 if pid % 2 == 1 else 1
            except ValueError:
                pass
        return 0

    def _create_placeholder_segment(self, session_id: str, segment_id: int, speaker_idx: int) -> Dict:
        """为缺失的说话人创建占位符"""
        speaker_label = f'p{(int(session_id.replace("Session", "")) - 1) * 2 + speaker_idx + 1:02d}' if 'Session' in session_id else f'speaker_{speaker_idx}'
        return {
            'sample_id': f'placeholder_{session_id}_{speaker_idx}_{segment_id:04d}',
            'sample_info': {},
            'segment_id': segment_id,
            'speaker_idx': speaker_idx,
            'speaker_label': speaker_label,
            'placeholder': True
        }

    def _pad_audio_tensor(self, audio_tensor: torch.Tensor) -> torch.Tensor:
        """Pad/trim audio tensor to统一长度以便stack"""
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)

        target_len = getattr(self.config, 'target_audio_length', audio_tensor.shape[0])
        feat_dim = audio_tensor.shape[1]

        if audio_tensor.shape[0] > target_len:
            return audio_tensor[:target_len]

        if audio_tensor.shape[0] < target_len:
            pad_len = target_len - audio_tensor.shape[0]
            padding = torch.zeros((pad_len, feat_dim), dtype=audio_tensor.dtype)
            audio_tensor = torch.cat([audio_tensor, padding], dim=0)

        return audio_tensor


if __name__ == "__main__":
    # 测试数据集
    logging.basicConfig(level=logging.INFO)

    config = KemoDatasetConfig(
        data_dir="/root/autodl-tmp/projectkemo/output/data",
        wav2vec_features_dir="/root/autodl-tmp/projectkemo/output/wav2vec_features/"
    )

    # 创建数据集
    train_dataset = KemoDataset(config, 'train')
    train_dataset.print_statistics()

    # 测试单个样本
    sample = train_dataset[0]
    print(f"\n样本测试:")
    print(f"生理信号形状: {sample['physio'].shape}")
    if sample['audio'] is not None:
        print(f"音频特征形状: {sample['audio'].shape}")
    else:
        print("无音频特征")
    print(f"象限标签: {sample['quadrant_label']}")

    print("数据集测试完成！")
