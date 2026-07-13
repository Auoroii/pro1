import os
import json
import logging
import numpy as np
import pandas as pd
from scipy import signal
from datetime import datetime, timezone, timedelta
import librosa
import soundfile as sf
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import torch
import torchaudio
from torch import Tensor
from dataclasses import dataclass
from scipy.io import wavfile
import pickle
import traceback
import re
import fnmatch
from tqdm import tqdm  # 添加tqdm用于显示进度条
import glob
from collections import defaultdict


@dataclass
class AudioSegment:
    """音频片段数据类"""
    start_time: float
    end_time: float
    audio_data: np.ndarray
    sample_rate: int
    features: Optional[np.ndarray] = None
    participant_id: Optional[str] = None
    segment_id: Optional[int] = None


@dataclass
class PhysioSegment:
    """生理信号片段数据类"""
    start_time: float
    end_time: float
    signals: Dict[str, np.ndarray]
    labels: Dict[str, float]
    features: Optional[Dict[str, np.ndarray]] = None


@dataclass
class SyncedData:
    """同步后的数据类"""
    audio: AudioSegment
    physio: PhysioSegment
    emotion_label: int  # 情感类别（0-3，对应四个象限）
    arousal: float  # 唤醒度平均值
    valence: float  # 效价平均值

    def __post_init__(self):
        """验证数据有效性"""
        if not isinstance(self.audio, AudioSegment):
            raise ValueError("audio 必须是 AudioSegment 类型")
        if not isinstance(self.physio, PhysioSegment):
            raise ValueError("physio 必须是 PhysioSegment 类型")
        if not 0 <= self.emotion_label <= 3:
            raise ValueError("emotion_label 必须在 0 到 3 之间")
        if not 0 <= self.arousal <= 5:
            raise ValueError("arousal 必须在 0 到 5 之间")
        if not 0 <= self.valence <= 5:
            raise ValueError("valence 必须在 0 到 5 之间")


class DataProcessor:
    """数据预处理和同步工具类"""

    def __init__(self, config: dict):
        """
        初始化数据处理器
        Args:
            config: 配置字典
        """
        self.config = config
        self.logger = logging.getLogger(__name__)

        self.logger.info("开始初始化数据处理器...")

        # 定义无效的参与者ID列表
        self.invalid_participants = [2, 3, 6, 7, 12, 17, 18, 20, 21, 29, 30]

        # 加载元数据
        self.logger.info("正在加载元数据...")
        self.subjects_df = pd.read_csv(os.path.join(config['paths']['metadata_dir'], 'subjects.csv'))
        # 过滤掉无效的参与者
        self.subjects_df = self.subjects_df[~self.subjects_df['pid'].isin(self.invalid_participants)]
        self.logger.info(f"有效参与者数量: {len(self.subjects_df)}")

        # 时间转换（UTC+9 -> UTC+0）
        self.utc_offset = timedelta(hours=config['data_params']['utc_offset'])
        self._convert_timestamps()

        # 加载可用性数据
        self.availability_df = pd.read_csv(os.path.join(config['paths']['metadata_dir'], 'data_availability.csv'))

        self.logger.info("数据处理器初始化完成")

    def _convert_timestamps(self):
        """将时间戳从UTC+9转换为UTC+0"""
        for col in ['initTime', 'startTime', 'endTime']:
            self.subjects_df[col] = pd.to_datetime(self.subjects_df[col]) - self.utc_offset

    def process_physio_signal(self, signal_data: np.ndarray, signal_type: str, participant_id: str = None,
                              participant_stats: Dict = None) -> np.ndarray:
        """
        处理生理信号，包含数据清理（滤波和异常值处理）
        Args:
            signal_data: 原始信号数据
            signal_type: 信号类型 ('bvp', 'eda', 'temp', 'ecg')
            participant_id: 参与者ID，用于参与者级别的标准化
            participant_stats: 参与者的统计数据，包含均值和标准差

        Returns:
            np.ndarray: 处理后的信号
        """
        try:
            # 获取采样率
            orig_sr = self.config['physio_params']['sample_rates'][signal_type]
            target_sr = self.config['physio_params']['target_sample_rate']

            # 1. 数据清理 - 异常值处理
            # 使用中位数绝对偏差(MAD)方法检测并替换异常值
            median = np.median(signal_data)
            mad = np.median(np.abs(signal_data - median))
            mad_threshold = 3.5  # 阈值，通常取3-5

            # 检测异常值
            outlier_indices = np.where(np.abs(signal_data - median) > mad_threshold * mad)[0]
            if len(outlier_indices) > 0:
                self.logger.debug(f"检测到{len(outlier_indices)}个异常值在{signal_type}信号中")

                # 替换异常值（使用线性插值）
                clean_signal = signal_data.copy()

                # 对于每个异常值，使用其邻近的非异常值进行线性插值替换
                if len(outlier_indices) < len(signal_data) * 0.5:  # 如果异常值少于50%
                    for idx in outlier_indices:
                        # 寻找前后的非异常值索引
                        left_indices = [i for i in range(idx - 1, -1, -1) if i not in outlier_indices]
                        right_indices = [i for i in range(idx + 1, len(signal_data)) if i not in outlier_indices]

                        left_idx = left_indices[0] if left_indices else None
                        right_idx = right_indices[0] if right_indices else None

                        # 插值替换
                        if left_idx is not None and right_idx is not None:
                            # 线性插值
                            clean_signal[idx] = signal_data[left_idx] + (
                                    signal_data[right_idx] - signal_data[left_idx]) * \
                                                (idx - left_idx) / (right_idx - left_idx)
                        elif left_idx is not None:
                            # 使用左侧值
                            clean_signal[idx] = signal_data[left_idx]
                        elif right_idx is not None:
                            # 使用右侧值
                            clean_signal[idx] = signal_data[right_idx]
                        else:
                            # 保持原值
                            pass

                    signal_data = clean_signal
                else:
                    self.logger.warning(f"{signal_type}信号中异常值过多(>50%)，跳过异常值处理")

            # 2. 数据清理 - 滤波处理
            # 根据信号类型应用不同的滤波器
            nyquist = orig_sr / 2  # 奈奎斯特频率

            try:
                if signal_type == 'bvp':
                    # 带通滤波器 (0.5-5Hz)
                    low = 0.5 / nyquist
                    high = 5.0 / nyquist

                    # 确保频率在有效范围内 (0 < Wn < 1)
                    low = min(max(low, 0.001), 0.999)
                    high = min(max(high, low + 0.001), 0.999)

                    if high > low + 0.01:  # 确保带通有足够宽度
                        b, a = signal.butter(4, [low, high], btype='band')
                        signal_data = signal.filtfilt(b, a, signal_data)
                    else:
                        # 如果带宽过窄，只应用低通滤波
                        cutoff = min(0.999, high)
                        b, a = signal.butter(4, cutoff, btype='low')
                        signal_data = signal.filtfilt(b, a, signal_data)

                elif signal_type == 'eda':
                    # 低通滤波器 (<1Hz)
                    cutoff = min(0.999, 1.0 / nyquist)  # 确保不超过1
                    if cutoff > 0.001:  # 确保足够大
                        b, a = signal.butter(3, cutoff, btype='low')
                        signal_data = signal.filtfilt(b, a, signal_data)

                elif signal_type == 'temp':
                    # 低通滤波器 (<0.1Hz)
                    cutoff = min(0.999, 0.1 / nyquist)  # 确保不超过1
                    if cutoff > 0.001:  # 确保足够大
                        b, a = signal.butter(2, cutoff, btype='low')
                        signal_data = signal.filtfilt(b, a, signal_data)

                elif signal_type == 'ecg':
                    # 带通滤波器 (0.5-40Hz)
                    low = min(0.999, 0.5 / nyquist)  # 确保不超过1
                    high = min(0.999, 40.0 / nyquist)

                    # 确保频率在有效范围内
                    low = max(0.001, low)  # 确保大于0
                    high = max(low + 0.001, high)  # 确保高于低频截止

                    if high > low + 0.01:  # 确保带通有足够宽度
                        b, a = signal.butter(4, [low, high], btype='band')
                        signal_data = signal.filtfilt(b, a, signal_data)
                    elif low < 0.99:  # 如果带宽过窄但低频截止有效，使用高通
                        b, a = signal.butter(4, low, btype='high')
                        signal_data = signal.filtfilt(b, a, signal_data)
                    # 如果都不满足，则保持原始信号

                self.logger.debug(f"成功应用滤波器处理 {signal_type} 信号")

            except Exception as e:
                # 如果滤波失败，记录错误但继续处理
                self.logger.warning(f"应用滤波器处理 {signal_type} 信号时出错: {str(e)}，保持原始信号")
                # 不终止处理，继续下一步

            # 3. 重采样
            if orig_sr != target_sr:
                # 计算重采样后的长度，保持时间长度不变
                new_length = int(len(signal_data) * target_sr / orig_sr)
                signal_data = signal.resample(signal_data, new_length)

            # 4. 调整信号长度
            target_length = int(5.0 * target_sr)
            current_length = len(signal_data)

            if current_length > target_length:
                # 如果信号太长，截断到目标长度
                self.logger.debug(f"{signal_type} 信号长度 ({current_length}) 超过目标长度 ({target_length})，进行截断")
                signal_data = signal_data[:target_length]
            elif current_length < target_length:
                # 如果信号太短，使用边缘填充
                self.logger.debug(f"{signal_type} 信号长度 ({current_length}) 小于目标长度 ({target_length})，进行填充")
                pad_width = target_length - current_length
                signal_data = np.pad(signal_data, (0, pad_width), mode='edge')

            # 5. 归一化 - 添加参与者级别的标准化
            if self.config['physio_params']['normalize']:
                if participant_id and participant_stats and signal_type in participant_stats:
                    # 应用参与者级别的标准化
                    mean = participant_stats[signal_type]['mean']
                    std = participant_stats[signal_type]['std']
                    self.logger.debug(
                        f"对参与者 {participant_id} 的 {signal_type} 信号应用参与者级别标准化: mean={mean:.4f}, std={std:.4f}")
                    signal_data = (signal_data - mean) / (std + 1e-8)
                else:
                    # 应用传统的独立样本标准化
                    signal_data = (signal_data - np.mean(signal_data)) / (np.std(signal_data) + 1e-8)

            return signal_data

        except Exception as e:
            self.logger.error(f"处理 {signal_type} 信号时出错: {str(e)}")
            self.logger.error(traceback.format_exc())
            raise

    def _voice_activity_detection(self, audio_segment: np.ndarray, sample_rate: int) -> float:
        """
        使用基于能量的方法进行语音活动检测
        Args:
            audio_segment: 音频片段数据
            sample_rate: 采样率

        Returns:
            float: 语音活动比例 (0-1)，1表示全部是语音，0表示全部是静音
        """
        # 确保音频数据在[-1, 1]范围内
        if np.abs(audio_segment).max() > 1.0:
            audio_segment = audio_segment / np.abs(audio_segment).max()

        # 检查是否为纯静音（最大振幅很小）
        max_amplitude = np.abs(audio_segment).max()
        self.logger.debug(f"音频片段最大振幅: {max_amplitude:.6f}")

        if max_amplitude < 0.005:  # 降低静音检测的绝对阈值
            self.logger.debug(f"检测到纯静音片段，最大振幅: {max_amplitude:.6f}")
            return 0.0

        # 获取VAD参数
        vad_params = self.config.get('audio_params', {}).get('vad', {})
        frame_duration = vad_params.get('frame_duration', 0.025)  # 默认25ms
        hop_duration = vad_params.get('hop_duration', 0.010)  # 默认10ms

        self.logger.debug(
            f"VAD参数: frame_duration={frame_duration}s, hop_duration={hop_duration}s")

        # 基于能量的VAD方法
        frame_length = int(frame_duration * sample_rate)
        hop_length = int(hop_duration * sample_rate)

        frames = []
        for i in range(0, len(audio_segment) - frame_length + 1, hop_length):
            frame = audio_segment[i:i + frame_length]
            frames.append(frame)

        if not frames:
            self.logger.debug("未能提取到有效帧")
            return 0.0

        # 计算每个帧的能量
        energies = np.array([np.sum(frame ** 2) for frame in frames])

        # 记录能量统计信息
        min_energy = np.min(energies)
        max_energy = np.max(energies)
        mean_energy = np.mean(energies)
        std_energy = np.std(energies)
        self.logger.debug(
            f"能量统计: 最小={min_energy:.8f}, 最大={max_energy:.8f}, 平均={mean_energy:.8f}, 标准差={std_energy:.8f}")

        # 检查是否所有帧都是低能量
        if np.max(energies) < 1e-6:  # 降低极低能量阈值
            self.logger.debug("所有帧的能量都极低，判定为纯静音")
            return 0.0

        # 修改为能量大于0即认为是语音帧
        speech_frames = np.sum(energies > 0)

        # 计算语音活动比例
        speech_ratio = speech_frames / len(frames) if len(frames) > 0 else 0.0
        self.logger.debug(f"检测到{speech_frames}/{len(frames)}帧为语音，语音活动比例: {speech_ratio:.4f}")

        # 限制范围在[0, 1]之间
        speech_ratio = min(max(speech_ratio, 0.0), 1.0)

        return speech_ratio

    def process_audio_segment(self, audio_segment: np.ndarray, sr: int) -> Tuple[np.ndarray, float]:
        """
        处理音频片段: VAD、提取特征
        Args:
            audio_segment: 音频片段
            sr: 采样率

        Returns:
            Tuple[np.ndarray, float]: (音频特征, 语音活动比例)
        """
        try:
            # 应用VAD（语音活动检测）
            speech_ratio = self._voice_activity_detection(audio_segment, sr)
            if speech_ratio < self.config['sync_params']['speech_threshold']:
                self.logger.debug(
                    f"语音活动比例过低: {speech_ratio:.2f}, 阈值: {self.config['sync_params']['speech_threshold']}")
                return None, speech_ratio

            # 根据配置选择特征提取方法
            feature_type = self.config['audio_params'].get('feature_type', 'mel')
            self.logger.info(f"使用特征类型: {feature_type}")

            if feature_type == 'egemaps':
                # 尝试提取eGeMAPS特征
                try:
                    # 先检查opensmile是否可用
                    try:
                        import opensmile
                        self.logger.info("成功导入opensmile库")
                    except ImportError as ie:
                        self.logger.error(f"导入opensmile库失败: {str(ie)}")
                        raise ImportError("未安装opensmile库，无法提取eGeMAPS特征")

                    self.logger.info(f"开始提取eGeMAPS特征，音频长度: {len(audio_segment)}样本, 采样率: {sr}Hz")

                    # 检查音频数据是否有效
                    if len(audio_segment) < sr * 0.1:  # 至少需要100ms的音频
                        self.logger.warning(f"音频太短 ({len(audio_segment) / sr:.3f}秒)，将进行重复延长")
                        # 如果音频太短，通过重复来延长
                        repeats = int(np.ceil(sr * 0.1 / len(audio_segment)))
                        audio_segment = np.tile(audio_segment, repeats)[:int(sr * 0.1)]
                        self.logger.info(f"延长后音频长度: {len(audio_segment)}样本 ({len(audio_segment) / sr:.3f}秒)")

                    # 检查音频是否包含NaN或Inf
                    if np.isnan(audio_segment).any() or np.isinf(audio_segment).any():
                        self.logger.warning("音频数据包含NaN或Inf值，已替换为0")
                        audio_segment = np.nan_to_num(audio_segment, nan=0.0, posinf=0.0, neginf=0.0)

                    # 创建eGeMAPS特征提取器
                    smile = opensmile.Smile(
                        feature_set=opensmile.FeatureSet.eGeMAPSv02,
                        feature_level=opensmile.FeatureLevel.Functionals,
                        sampling_rate=sr,
                        num_channels=1
                    )

                    # 提取eGeMAPS特征
                    features = smile.process_signal(audio_segment, sr)

                    # 将DataFrame转换为numpy数组
                    feature_vector = features.values.flatten()

                    # 检查eGeMAPS特征是否有效
                    if feature_vector.size == 0:
                        self.logger.error("提取的eGeMAPS特征为空")
                        raise ValueError("提取的eGeMAPS特征为空")

                    if np.isnan(feature_vector).any() or np.isinf(feature_vector).any():
                        self.logger.warning("eGeMAPS特征中存在NaN或Inf值，已替换为0")
                        feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)

                    # 检查eGeMAPS特征维度
                    expected_dim = self.config['audio_params'].get('egemaps_dim', 88)
                    if feature_vector.shape[0] != expected_dim:
                        self.logger.warning(f"eGeMAPS特征维度 ({feature_vector.shape[0]}) 与预期 ({expected_dim}) 不符")
                        if feature_vector.shape[0] < expected_dim:
                            # 如果维度太小，填充零
                            padding = np.zeros(expected_dim - feature_vector.shape[0])
                            feature_vector = np.concatenate([feature_vector, padding])
                            self.logger.info(f"已填充eGeMAPS特征到预期维度: {expected_dim}")
                        else:
                            # 如果维度太大，截断
                            feature_vector = feature_vector[:expected_dim]
                            self.logger.info(f"已截断eGeMAPS特征到预期维度: {expected_dim}")

                    self.logger.info(f"成功提取eGeMAPS特征，形状: {feature_vector.shape}")

                    # 保存原始音频数据和提取的特征
                    return {
                        'egemaps_features': feature_vector,
                        'feature_type': 'egemaps'  # 显式标记feature_type
                    }, speech_ratio

                except Exception as e:
                    self.logger.error(f"提取eGeMAPS特征失败: {str(e)}")
                    self.logger.error(traceback.format_exc())
                    self.logger.warning("回退到梅尔频谱特征提取")
                    # 回退到梅尔频谱特征
                    feature_type = 'mel'

            # 默认提取梅尔频谱特征
            if feature_type == 'mel':
                self.logger.info("提取梅尔频谱特征")
                features = self.extract_audio_features(audio_segment, sr)
                return features, speech_ratio

            # 如果代码执行到这里，说明没有正确提取特征
            self.logger.error(f"无法识别的特征类型: {feature_type}")
            return None, speech_ratio

        except Exception as e:
            self.logger.error(f"处理音频片段失败: {str(e)}")
            return None, 0.0

    def _convert_to_quadrant(self, arousal: float, valence: float) -> int:
        """
        将唤醒度和效价的平均值转换为四象限分类
        Args:
            arousal: 唤醒度平均值
            valence: 效价平均值

        Returns:
            int: 情感类别 (0: 低唤醒低效价, 1: 低唤醒高效价, 2: 高唤醒低效价, 3: 高唤醒高效价)
        """
        threshold = 2.5
        high_arousal = arousal > threshold
        high_valence = valence > threshold

        if high_arousal and high_valence:
            return 3  # 高唤醒高效价
        elif high_arousal and not high_valence:
            return 2  # 高唤醒低效价
        elif not high_arousal and high_valence:
            return 1  # 低唤醒高效价
        else:
            return 0  # 低唤醒低效价

    def _process_emotion_labels(self, raw_labels: Dict[str, int]) -> Dict[str, Union[float, int]]:
        """
        处理原始情感标签，使用三者(自我、伙伴、外部)评分的平均值并进行四分类
        Args:
            raw_labels: 原始情感标签字典

        Returns:
            Dict: 处理后的标签字典，包含三者评分平均值和分类结果
        """
        # 获取三种评分
        self_arousal = float(raw_labels['self_arousal'])
        self_valence = float(raw_labels['self_valence'])
        partner_arousal = float(raw_labels['partner_arousal'])
        partner_valence = float(raw_labels['partner_valence'])
        external_arousal = float(raw_labels['external_arousal'])
        external_valence = float(raw_labels['external_valence'])

        # 计算三者的平均值
        mean_arousal = (self_arousal + partner_arousal + external_arousal) / 3.0
        mean_valence = (self_valence + partner_valence + external_valence) / 3.0

        # 进行四分类
        quadrant = self._convert_to_quadrant(mean_arousal, mean_valence)

        return {
            'mean_arousal': mean_arousal,  # 三者唤醒度的平均值
            'mean_valence': mean_valence,  # 三者效价的平均值
            'self_arousal': self_arousal,
            'self_valence': self_valence,
            'partner_arousal': partner_arousal,
            'partner_valence': partner_valence,
            'external_arousal': external_arousal,
            'external_valence': external_valence,
            'emotion_class': quadrant,
            'raw_labels': raw_labels  # 保留原始标签以供参考
        }

    def load_physio_data(self, participant_id: int) -> Dict[str, List[Tuple[np.ndarray, Dict]]]:
        """
        加载参与者的生理信号数据
        Args:
            participant_id: 参与者ID

        Returns:
            Dict: 包含各类型信号数据和标签的字典，格式为：
                {
                    'signal_type': [(signal_data, labels), ...]
                }
        """
        # 构建参与者数据目录路径
        physio_dir = os.path.join(self.config['paths']['physio_data_dir'], f'p{participant_id:02d}')
        if not os.path.exists(physio_dir):
            raise FileNotFoundError(f"找不到参与者 {participant_id} 的生理信号数据目录: {physio_dir}")

        # 获取所有JSON文件并按序号排序
        json_files = []
        for file in os.listdir(physio_dir):
            if file.endswith('.json'):
                # 解析文件名，例如：p01-017-24333.json
                parts = file[:-5].split('-')  # 去掉.json后缀并分割
                if len(parts) == 3:
                    segment_num = int(parts[1])  # 提取片段序号
                    json_files.append((segment_num, file))

        # 按片段序号排序
        json_files.sort(key=lambda x: x[0])

        # 初始化数据字典
        data_dict = {signal_type: [] for signal_type in self.config['physio_params']['channels']}

        for _, json_file in json_files:
            try:
                with open(os.path.join(physio_dir, json_file), 'r') as f:
                    data = json.load(f)

                # 从文件名获取情感标签
                labels_str = json_file.split('-')[-1][:6]  # 获取最后6位数字
                if len(labels_str) != 6:
                    self.logger.warning(f"文件 {json_file} 的情感标签格式不正确，跳过该文件")
                    continue

                # 解析情感标签（确保范围在0-5之间）
                try:
                    raw_labels = {
                        'self_arousal': min(5, int(labels_str[0])),
                        'self_valence': min(5, int(labels_str[1])),
                        'partner_arousal': min(5, int(labels_str[2])),
                        'partner_valence': min(5, int(labels_str[3])),
                        'external_arousal': min(5, int(labels_str[4])),
                        'external_valence': min(5, int(labels_str[5]))
                    }

                    # 验证所有标签是否在有效范围内
                    if any(not (0 <= v <= 5) for v in raw_labels.values()):
                        self.logger.warning(f"文件 {json_file} 的情感标签超出范围(0-5)，跳过该文件")
                        continue

                    # 处理情感标签，计算平均值并进行分类
                    processed_labels = self._process_emotion_labels(raw_labels)

                except ValueError:
                    self.logger.warning(f"文件 {json_file} 的情感标签无法解析为整数，跳过该文件")
                    continue

                # 处理每种信号
                for signal_type in self.config['physio_params']['channels']:
                    if signal_type in data:
                        signal_data = np.array(data[signal_type])
                        # 处理信号数据
                        processed_signal = self.process_physio_signal(signal_data, signal_type)
                        data_dict[signal_type].append((processed_signal, processed_labels))
                    else:
                        self.logger.warning(f"文件 {json_file} 中缺少 {signal_type} 信号数据")

            except Exception as e:
                self.logger.error(f"处理文件 {json_file} 时出错: {str(e)}")
                continue

        # 检查数据完整性
        signal_lengths = [len(data_dict[signal_type]) for signal_type in self.config['physio_params']['channels']]
        if len(set(signal_lengths)) > 1:
            self.logger.warning(
                f"参与者 {participant_id} 的不同信号类型样本数量不一致: {dict(zip(self.config['physio_params']['channels'], signal_lengths))}")

        return data_dict

    def load_audio_data(self, participant_id: str) -> Tuple[np.ndarray, int]:
        """
        加载参与者的音频数据（已经是16kHz单声道格式）
        Args:
            participant_id: 参与者ID

        Returns:
            Tuple[np.ndarray, int]: 音频数据和采样率
        """
        # 构建音频文件路径，使用'P{id}.wav'格式
        audio_path = os.path.join(self.config['paths']['pre_audio_dir'], f'P{participant_id}.wav')

        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"找不到参与者 {participant_id} 的音频文件: {audio_path}")

        try:
            # 直接加载音频文件（已经是16kHz单声道）
            audio_data, sample_rate = sf.read(audio_path)

            # 验证采样率
            if sample_rate != self.config['audio_params']['sample_rate']:
                raise ValueError(f"音频文件 {audio_path} 的采样率 ({sample_rate}Hz) "
                                 f"与预期的采样率 ({self.config['audio_params']['sample_rate']}Hz) 不匹配")

            return audio_data, sample_rate

        except Exception as e:
            raise RuntimeError(f"加载音频文件 {audio_path} 时出错: {str(e)}")

    def segment_audio(self, audio_data: np.ndarray, sample_rate: int) -> List[np.ndarray]:
        """
        将音频数据分割成固定长度的片段
        Args:
            audio_data: 音频数据
            sample_rate: 采样率

        Returns:
            List[np.ndarray]: 音频片段列表
        """
        window_samples = int(self.config['data_params']['window_size'] * sample_rate)
        hop_samples = int(self.config['data_params']['hop_size'] * sample_rate)

        segments = []
        for start in range(0, len(audio_data) - window_samples + 1, hop_samples):
            segment = audio_data[start:start + window_samples]
            segments.append(segment)

        return segments

    def create_dataset(self) -> Tuple[List[Dict], List[Dict]]:
        """
        创建数据集
        Returns:
            Tuple[List[Dict], List[Dict]]: 训练集和验证集
        """
        dataset = []
        total_segments = 0
        valid_segments = 0

        for _, row in self.subjects_df.iterrows():
            participant_id = row['pid']
            start_time = row['startTime']

            try:
                # 1. 首先处理生理信号数据
                physio_data = self.load_physio_data(participant_id)
                self.logger.info(f"参与者 {participant_id} 的生理信号数据加载完成")

                # 2. 加载并分段处理音频数据
                audio_data, sample_rate = self.load_audio_data(participant_id)
                window_samples = int(self.config['data_params']['window_size'] * sample_rate)
                hop_samples = int(self.config['data_params']['hop_size'] * sample_rate)

                # 分割音频
                audio_segments = []
                timestamps = []
                for start in range(0, len(audio_data) - window_samples + 1, hop_samples):
                    segment = audio_data[start:start + window_samples]
                    # 计算片段时间戳
                    segment_time = start_time + timedelta(seconds=start / sample_rate)
                    audio_segments.append(segment)
                    timestamps.append(segment_time)

                total_segments += len(audio_segments)

                # 3. 处理每个时间窗口的数据
                for i, (audio_segment, timestamp) in enumerate(zip(audio_segments, timestamps)):
                    # 使用VAD检测语音活动
                    speech_ratio = self._voice_activity_detection(audio_segment, sample_rate)

                    # 如果静音比例过高，跳过该片段
                    if speech_ratio < 0.8:  # 语音活动比例小于80%（即静音超过20%）
                        self.logger.debug(f"跳过静音片段 {i}，语音活动比例: {speech_ratio:.2%}")
                        continue

                    # 获取对应时间戳的生理信号数据
                    physio_features = {}
                    labels = None
                    valid_segment = True

                    for signal_type in self.config['physio_params']['channels']:
                        if i < len(physio_data[signal_type]):
                            signal, current_labels = physio_data[signal_type][i]
                            physio_features[signal_type] = signal
                            if labels is None:
                                labels = current_labels
                        else:
                            valid_segment = False
                            break

                    if valid_segment and labels is not None:
                        # 处理音频特征
                        audio_features, speech_ratio = self.process_audio_segment(audio_segment, sample_rate)

                        dataset.append({
                            'participant_id': participant_id,
                            'segment_id': i,
                            'timestamp': timestamp,
                            'audio_features': audio_features,
                            'physio_features': physio_features,
                            'labels': labels,
                            'speech_ratio': speech_ratio
                        })
                        valid_segments += 1

            except Exception as e:
                self.logger.error(f"处理参与者 {participant_id} 的数据时出错: {str(e)}")
                continue

        # 记录数据集统计信息
        self.logger.info(f"总片段数: {total_segments}, 有效片段数: {valid_segments}, "
                         f"丢弃比例: {(total_segments - valid_segments) / total_segments:.2%}")
        self.logger.info(f"成功创建数据集，共包含 {len(dataset)} 个样本")

        # 随机划分训练集和验证集
        np.random.shuffle(dataset)
        split_idx = int(len(dataset) * 0.8)
        train_dataset = dataset[:split_idx]
        val_dataset = dataset[split_idx:]

        self.logger.info(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}")

        return train_dataset, val_dataset

    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int]:
        """
        加载音频文件
        Args:
            file_path: 音频文件路径

        Returns:
            Tuple[np.ndarray, int]: (音频数据, 采样率)
        """
        try:
            audio_data, sr = librosa.load(
                file_path,
                sr=self.config['audio_params']['sample_rate'],
                mono=True
            )
            return audio_data, sr
        except Exception as e:
            logging.error(f"加载音频文件失败: {str(e)}")
            return None, None

    def extract_audio_features(self, audio_data: np.ndarray,
                               sr: int) -> np.ndarray:
        """
        提取音频特征 - 使用eGeMAPS特征集
        Args:
            audio_data: 音频数据
            sr: 采样率

        Returns:
            np.ndarray: eGeMAPS特征向量
        """
        try:
            import opensmile

            # 创建eGeMAPS特征提取器
            smile = opensmile.Smile(
                feature_set=opensmile.FeatureSet.eGeMAPSv02,
                feature_level=opensmile.FeatureLevel.Functionals,
                sampling_rate=sr,
                num_channels=1
            )

            # 提取eGeMAPS特征
            features = smile.process_signal(audio_data, sr)

            # 将DataFrame转换为numpy数组
            feature_vector = features.values.flatten()

            # 检查是否有NaN值并替换
            if np.isnan(feature_vector).any():
                feature_vector = np.nan_to_num(feature_vector, nan=0.0)

            # 返回特征向量
            return feature_vector
        except Exception as e:
            logging.error(f"提取eGeMAPS音频特征失败: {str(e)}")
            logging.error(traceback.format_exc())
            return None

    def load_physio_data(self, file_path: str,
                         signal_type: str) -> np.ndarray:
        """
        加载生理信号数据
        Args:
            file_path: 数据文件路径
            signal_type: 信号类型 ('bvp', 'eda', 'temp', 'ecg')

        Returns:
            np.ndarray: 生理信号数据
        """
        try:
            data = pd.read_csv(file_path)
            signal_data = data[signal_type].values
            return signal_data
        except Exception as e:
            logging.error(f"加载生理信号数据失败: {str(e)}")
            return None

    def extract_physio_features(self, signal_data: np.ndarray,
                                signal_type: str) -> np.ndarray:
        """
        提取生理信号特征
        Args:
            signal_data: 处理后的信号数据
            signal_type: 信号类型

        Returns:
            np.ndarray: 特征向量
        """
        try:
            # 计算统计特征
            features = []

            # 时域特征
            features.extend([
                np.mean(signal_data),  # 均值
                np.std(signal_data),  # 标准差
                np.max(signal_data),  # 最大值
                np.min(signal_data),  # 最小值
                np.ptp(signal_data)  # 峰峰值
            ])

            # 频域特征
            if len(signal_data) > 1:
                fft_data = np.abs(np.fft.fft(signal_data))
                freq = np.fft.fftfreq(len(signal_data),
                                      1 / self.config['physio_params']['sample_rates'][signal_type])

                # 只取正频率部分
                pos_mask = freq > 0
                fft_data = fft_data[pos_mask]
                freq = freq[pos_mask]

                features.extend([
                    np.mean(fft_data),  # 频域均值
                    np.std(fft_data),  # 频域标准差
                    freq[np.argmax(fft_data)]  # 主频率
                ])

            return np.array(features)
        except Exception as e:
            logging.error(f"提取生理信号特征失败: {str(e)}")
            return None

    def segment_data(self, audio_data: np.ndarray, physio_data: Dict[str, np.ndarray],
                     labels: Dict[str, float], window_size: float = 5.0) -> List[SyncedData]:
        """
        将数据分割成固定长度的片段，并过滤掉静音片段（静音超过20%的片段将被过滤）
        Args:
            audio_data: 音频数据
            physio_data: 生理信号数据字典
            labels: 标签字典
            window_size: 窗口大小（秒）

        Returns:
            List[SyncedData]: 有效的同步数据片段列表
        """
        segments = []
        audio_sr = self.config['audio_params']['sample_rate']
        physio_sr = self.config['physio_params']['sample_rates']

        # 计算窗口长度（采样点数）
        audio_window = int(window_size * audio_sr)
        physio_windows = {
            signal_type: int(window_size * physio_sr[signal_type])
            for signal_type in physio_data.keys()
        }

        # 计算可以分割的片段数
        num_segments = min(
            len(audio_data) // audio_window,
            min(len(physio_data[signal_type]) // physio_windows[signal_type]
                for signal_type in physio_data.keys())
        )

        total_segments = 0
        valid_segments = 0

        for i in range(num_segments):
            # 提取音频片段
            audio_start = i * audio_window
            audio_end = (i + 1) * audio_window
            audio_segment = audio_data[audio_start:audio_end]

            total_segments += 1

            # 处理音频片段（包括VAD检测）
            audio_features, speech_ratio = self.process_audio_segment(audio_segment, audio_sr)

            # 如果音频片段无效（静音过多），跳过该片段
            if audio_features is None:
                self.logger.debug(f"片段 {i + 1}/{num_segments} 静音比例过高 ({(1 - speech_ratio) * 100:.1f}%)，已跳过")
                continue

            # 提取生理信号片段
            physio_segments = {}
            for signal_type in physio_data.keys():
                window = physio_windows[signal_type]
                start = i * window
                end = (i + 1) * window
                physio_segments[signal_type] = physio_data[signal_type][start:end]

            # 创建音频片段对象
            audio_seg = AudioSegment(
                start_time=audio_start / audio_sr,
                end_time=audio_end / audio_sr,
                audio_data=audio_segment,
                sample_rate=audio_sr,
                features=audio_features,
                participant_id=None,
                segment_id=i
            )

            # 创建生理信号片段对象
            physio_seg = PhysioSegment(
                start_time=audio_start / audio_sr,
                end_time=audio_end / audio_sr,
                signals=physio_segments,
                labels=labels
            )

            # 计算情感标签
            arousal = float(labels['arousal'])
            valence = float(labels['valence'])
            emotion_label = self._convert_to_quadrant(arousal, valence)

            # 创建同步数据对象
            synced_data = SyncedData(
                audio=audio_seg,
                physio=physio_seg,
                emotion_label=emotion_label,
                arousal=arousal,
                valence=valence
            )

            segments.append(synced_data)
            valid_segments += 1

        # 记录处理统计信息
        self.logger.info(f"总片段数: {total_segments}, 有效片段数: {valid_segments}, "
                         f"丢弃比例: {(total_segments - valid_segments) / total_segments:.2%}")

        return segments

    def process_participant_data(self, participant_id: str, participant_stats: Dict = None) -> List[SyncedData]:
        """
        处理单个参与者的数据
        Args:
            participant_id: 参与者ID
            participant_stats: 该参与者的信号统计信息，用于参与者级别标准化

        Returns:
            List[SyncedData]: 处理后的数据列表
        """
        try:
            # 加载音频数据
            audio_path = os.path.join(
                self.config['paths']['audio_dir'],
                f'{participant_id}_audio.wav'
            )
            audio_data, sr = self.load_audio(audio_path)
            if audio_data is None:
                return None

            # 加载生理信号数据
            physio_data = {}
            for signal_type in self.config['physio_params']['channels']:
                file_path = os.path.join(
                    self.config['paths']['physio_dir'],
                    f'{participant_id}_{signal_type}.csv'
                )
                signal_data = self.load_physio_data(file_path, signal_type)
                if signal_data is None:
                    return None

                # 处理信号，传入参与者ID和统计信息
                processed_signal = self.process_physio_signal(
                    signal_data,
                    signal_type,
                    participant_id,
                    participant_stats
                )
                if processed_signal is None:
                    return None

                physio_data[signal_type] = processed_signal

            # 加载标签
            labels_path = os.path.join(
                self.config['paths']['metadata_dir'],
                f'{participant_id}_labels.csv'
            )
            try:
                labels_df = pd.read_csv(labels_path)
                labels = {
                    'arousal': labels_df['arousal'].mean(),
                    'valence': labels_df['valence'].mean()
                }
            except Exception as e:
                logging.error(f"加载标签失败: {str(e)}")
                return None

            # 分割数据
            segments = self.segment_data(
                audio_data,
                physio_data,
                labels,
                window_size=self.config['data_params']['segment_duration']
            )

            return segments
        except Exception as e:
            logging.error(f"处理参与者数据失败: {str(e)}")
            return None

    def process_all_data(self) -> List[SyncedData]:
        """
        处理所有参与者的数据
        Returns:
            List[SyncedData]: 所有处理后的数据
        """
        all_data = []

        # 获取所有参与者ID
        participant_ids = [
            f.split('_')[0] for f in os.listdir(self.config['paths']['audio_dir'])
            if f.endswith('_audio.wav')
        ]

        # 如果启用参与者级别标准化，先收集所有参与者的信号统计信息
        participant_stats = {}
        if self.config['physio_params'].get('participant_level_normalization', False):
            self.logger.info("启用参与者级别标准化，收集所有参与者的信号统计信息")
            for participant_id in participant_ids:
                participant_stats[participant_id] = {}

                # 收集每种信号类型的原始数据
                for signal_type in self.config['physio_params']['channels']:
                    file_path = os.path.join(
                        self.config['paths']['physio_dir'],
                        f'{participant_id}_{signal_type}.csv'
                    )
                    try:
                        signal_data = self.load_physio_data(file_path, signal_type)
                        if signal_data is not None and len(signal_data) > 0:
                            # 计算均值和标准差
                            mean = np.mean(signal_data)
                            std = np.std(signal_data)
                            if std == 0:  # 避免除零
                                std = 1e-8

                            participant_stats[participant_id][signal_type] = {
                                'mean': mean,
                                'std': std
                            }
                            self.logger.info(
                                f"参与者 {participant_id} 的 {signal_type} 信号统计: mean={mean:.4f}, std={std:.4f}")
                    except Exception as e:
                        self.logger.error(f"计算参与者 {participant_id} 的 {signal_type} 信号统计信息时出错: {str(e)}")

        # 处理每个参与者的数据
        for participant_id in participant_ids:
            logging.info(f"处理参与者 {participant_id} 的数据")
            # 将参与者统计信息传递给process_participant_data
            stats = participant_stats.get(participant_id) if participant_id in participant_stats else None
            segments = self.process_participant_data(participant_id, stats)
            if segments:
                all_data.extend(segments)

        logging.info(f"共处理 {len(all_data)} 个数据片段")
        return all_data

    def process_physio_data(self, data_dir: str, output_dir: str, config: dict, logger: logging.Logger = None) -> bool:
        """
        处理生理信号数据，实现参与者级别标准化
        Args:
            data_dir: 生理信号数据目录
            output_dir: 输出目录
            config: 生理信号处理配置
            logger: 日志记录器

        Returns:
            bool: 处理是否成功
        """
        # 导入json模块，确保在整个函数中可用
        import json

        if logger is None:
            logger = self.logger

        logger.info(f"开始处理生理信号数据（参与者级别标准化），源目录: {data_dir}，输出目录: {output_dir}")

        try:
            # 检查数据目录是否存在
            if not os.path.exists(data_dir):
                logger.error(f"生理信号数据目录不存在: {data_dir}")
                return False

            # 创建输出目录
            os.makedirs(output_dir, exist_ok=True)

            # 检查是否存在处理标志文件，不存在则进行处理
            flag_file = os.path.join(output_dir, 'physio_processed.flag')
            if os.path.exists(flag_file):
                logger.info("发现生理信号处理标志文件，生理信号数据已处理，跳过处理阶段")
                return True
            logger.info("未发现生理信号处理标志文件，开始处理生理信号数据...")

            # --- 第一步: 收集所有文件路径并按参与者分组 ---
            logger.info("第一步：收集并按参与者分组文件...")
            participant_files = defaultdict(list)
            all_json_files = []
            segment_dirs = [d for d in os.listdir(data_dir)
                            if os.path.isdir(os.path.join(data_dir, d)) and d.isdigit()]

            if not segment_dirs:
                logger.error(f"在目录 {data_dir} 中没有找到段落目录")
                return False

            for segment_dir in segment_dirs:
                segment_path = os.path.join(data_dir, segment_dir)
                for json_file in os.listdir(segment_path):
                    if json_file.endswith('.json'):
                        try:
                            parts = json_file[:-5].split('-')
                            if len(parts) == 3:
                                participant_id = parts[0]
                                file_path = os.path.join(segment_path, json_file)
                                participant_files[participant_id].append(file_path)
                                all_json_files.append(file_path)  # 也保留一个总列表用于第二步
                            else:
                                logger.warning(f"跳过格式不正确的文件名: {json_file}")
                        except Exception as e:
                            logger.warning(f"解析文件名 {json_file} 时出错: {e}")

            if not participant_files:
                logger.error("未能从文件名中解析出任何参与者文件")
                return False
            logger.info(f"已按 {len(participant_files)} 个参与者对 {len(all_json_files)} 个文件进行分组")

            # --- 第二步: 计算每个参与者的统计数据 ---
            logger.info("第二步：计算每个参与者的生理信号统计数据...")
            participant_stats = defaultdict(
                lambda: defaultdict(lambda: {'data': []}))  # 结构: p_id -> signal -> {'data': [...]}

            for participant_id, file_list in tqdm(participant_files.items(), desc="计算参与者统计数据"):
                for file_path in file_list:
                    try:
                        with open(file_path, 'r') as f:
                            data = json.load(f)
                        for signal_type in config['channels']:
                            if signal_type in data:
                                # 仅附加数据，不在此处处理
                                participant_stats[participant_id][signal_type]['data'].append(
                                    np.array(data[signal_type]))
                    except Exception as e:
                        logger.warning(f"加载文件 {file_path} 以计算统计数据时出错: {e}")

            # 计算均值和标准差
            final_participant_stats = defaultdict(dict)
            for participant_id, signals in participant_stats.items():
                for signal_type, stats_data in signals.items():
                    if stats_data['data']:
                        try:
                            # 拼接该参与者该信号的所有片段
                            all_signal_data = np.concatenate(stats_data['data'])
                            mean = np.mean(all_signal_data)
                            std = np.std(all_signal_data)
                            # 存储最终统计数据
                            final_participant_stats[participant_id][signal_type] = {'mean': mean, 'std': std}
                            logger.debug(f"参与者 {participant_id}, 信号 {signal_type}: Mean={mean:.4f}, Std={std:.4f}")
                        except Exception as e:
                            logger.error(f"计算参与者 {participant_id} 信号 {signal_type} 的统计数据时出错: {e}")
                    else:
                        logger.warning(f"参与者 {participant_id} 信号 {signal_type} 没有数据，无法计算统计量")

            logger.info("参与者统计数据计算完成")

            # --- 第三步: 处理并保存每个文件，应用参与者级别标准化 ---
            logger.info("第三步：处理并保存每个文件，应用参与者级别标准化...")
            processed_count = 0
            participant_output_created = set()  # 跟踪已创建目录的参与者

            for file_path in tqdm(all_json_files, desc="处理生理信号文件"):
                try:
                    json_file = os.path.basename(file_path)
                    parts = json_file[:-5].split('-')
                    if len(parts) != 3:
                        continue  # 跳过格式错误的文件 (前面已警告)

                    participant_id = parts[0]
                    segment_num = int(parts[1])
                    labels_str = parts[2]

                    # 获取该参与者的统计数据
                    stats_for_participant = final_participant_stats.get(participant_id)

                    with open(file_path, 'r') as f:
                        data = json.load(f)

                    processed_signals = {}
                    process_success = True
                    for signal_type in config['channels']:
                        if signal_type in data:
                            signal_data = np.array(data[signal_type])
                            # 调用处理函数，传入参与者ID和统计数据
                            try:
                                processed_signal = self.process_physio_signal(
                                    signal_data,
                                    signal_type,
                                    participant_id=participant_id,
                                    participant_stats=stats_for_participant  # 传递计算好的统计数据
                                )
                                if processed_signal is not None:
                                    processed_signals[signal_type] = processed_signal
                                else:
                                    logger.warning(f"处理信号 {signal_type} (文件: {json_file}) 返回 None")
                                    process_success = False
                                    break  # 一个信号处理失败则跳过此文件
                            except Exception as sig_e:
                                logger.error(
                                    f"调用 process_physio_signal 处理 {signal_type} (文件: {json_file}) 时出错: {sig_e}")
                                process_success = False
                                break  # 一个信号处理失败则跳过此文件
                        else:
                            logger.warning(f"文件 {json_file} 中缺少 {signal_type} 信号")
                            process_success = False
                            break  # 缺少信号则跳过此文件

                    # 如果所有信号都成功处理，则保存
                    if process_success and all(signal_type in processed_signals for signal_type in config['channels']):
                        # 提取情感标签等 - 使用文件名中的6位数字作为标签
                        # 解析情感标签（确保范围在0-5之间）
                        if len(labels_str) >= 6:  # 确保有足够的字符
                            try:
                                raw_labels = {
                                    'self_arousal': min(5, int(labels_str[0])),
                                    'self_valence': min(5, int(labels_str[1])),
                                    'partner_arousal': min(5, int(labels_str[2])),
                                    'partner_valence': min(5, int(labels_str[3])),
                                    'external_arousal': min(5, int(labels_str[4])),
                                    'external_valence': min(5, int(labels_str[5]))
                                }

                                # 使用_process_emotion_labels方法处理标签，这样会使用三者评分平均值
                                processed_labels = self._process_emotion_labels(raw_labels)
                                arousal = processed_labels['mean_arousal']
                                valence = processed_labels['mean_valence']
                                emotion_class = processed_labels['emotion_class']
                                logger.info(
                                    f"使用三者评分平均值处理标签: 唤醒={arousal:.2f}, 效价={valence:.2f}, 情感类别={emotion_class}")

                            except (ValueError, IndexError) as e:
                                # 如果解析失败，使用原始方法
                                logger.warning(f"解析标签失败: {e}，使用原始方法")
                                raw_emotion_class = int(labels_str[0])
                                arousal = float(labels_str[1])
                                valence = float(labels_str[2])
                                emotion_class = self._convert_to_quadrant(arousal, valence)
                        else:
                            # 如果标签字符串长度不足，使用原始方法
                            logger.warning(f"标签字符串长度不足: {labels_str}，使用原始方法")
                            raw_emotion_class = int(labels_str[0])
                            arousal = float(labels_str[1])
                            valence = float(labels_str[2])
                            emotion_class = self._convert_to_quadrant(arousal, valence)

                        # 创建参与者输出目录（如果需要）
                        if participant_id not in participant_output_created:
                            participant_output_dir = os.path.join(output_dir, participant_id)
                            os.makedirs(participant_output_dir, exist_ok=True)
                            participant_output_created.add(participant_id)

                        # 保存处理后的数据
                        output_path = os.path.join(output_dir, participant_id,
                                                   f"{participant_id}_{segment_num:04d}.npz")
                        np.savez(
                            output_path,
                            **processed_signals,
                            emotion_class=emotion_class,
                            mean_arousal=arousal,
                            mean_valence=valence
                        )
                        processed_count += 1
                        # logger.debug(f"成功处理文件: {json_file}") # Debug日志可能过多
                    # else: # 失败或缺少信号的日志已在循环内记录
                    #     logger.warning(f"跳过文件 {json_file}，因处理失败或缺少信号")

                except Exception as e:
                    logger.error(f"处理文件 {json_file} (路径: {file_path}) 时出错: {str(e)}")
                    logger.error(traceback.format_exc())
                    continue

            # ... (后续检查和保存 flag 文件的逻辑保持不变) ...
            if processed_count == 0:
                logger.error("没有成功处理任何生理信号数据")
                return False

            logger.info(f"成功处理 {processed_count} 个生理信号数据文件")

            # 创建处理完成标志文件
            flag_file = os.path.join(output_dir, 'physio_processed.flag')
            try:
                # 创建标志文件并写入处理时间信息
                with open(flag_file, 'w') as f:
                    processing_info = {
                        'processed_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        'processed_files': processed_count,
                        'total_files': len(all_json_files)
                    }
                    json.dump(processing_info, f, indent=2)
                logger.info(f"创建生理信号处理标志文件: {flag_file}")
            except Exception as e:
                logger.error(f"创建生理信号处理标志文件失败: {str(e)}")

            return True

        except Exception as e:
            logger.error(f"处理生理信号数据时出错: {str(e)}")
            logger.error(traceback.format_exc())
            return False

    def process_audio_data(self, data_dir: str, output_dir: str, config: dict, logger: logging.Logger) -> bool:
        """处理音频数据"""
        try:
            logger.info("开始处理音频数据...")

            # 创建输出目录
            os.makedirs(output_dir, exist_ok=True)

            # 检查是否已经处理过，且不需要强制重处理
            flag_file = os.path.join(output_dir, 'audio_processed.flag')
            if os.path.exists(flag_file):
                logger.info("发现音频处理标志文件，音频数据已处理，跳过处理阶段")
                return True

            # 获取所有WAV文件
            audio_files = [f for f in os.listdir(data_dir) if f.lower().endswith('.wav')]

            if not audio_files:
                logger.error(f"在目录 {data_dir} 中没有找到WAV文件")
                return False

            logger.info(f"找到 {len(audio_files)} 个WAV文件")

            # 处理每个音频文件
            processed_count = 0
            for audio_file in audio_files:
                try:
                    # 从文件名中提取参与者ID
                    # 支持两种格式：P1.wav 和 p01.wav
                    participant_id = None
                    if audio_file.startswith('P'):
                        # 处理大写P格式
                        try:
                            pid_num = int(audio_file[1:].split('.')[0])
                            participant_id = f"{pid_num:02d}"  # 转换为标准格式 01
                        except ValueError:
                            logger.warning(f"无法从文件名 {audio_file} 解析参与者ID")
                            continue
                    else:
                        # 处理小写p格式
                        try:
                            participant_id = audio_file[1:].split('.')[0]
                            if len(participant_id) == 1:
                                participant_id = f"0{participant_id}"
                        except Exception:
                            logger.warning(f"无法从文件名 {audio_file} 解析参与者ID")
                            continue

                    if participant_id is None:
                        logger.warning(f"跳过无效的文件名格式: {audio_file}")
                        continue

                    logger.info(f"处理音频文件: {audio_file} (参与者ID: {participant_id})")

                    # 读取音频文件
                    audio_path = os.path.join(data_dir, audio_file)
                    audio_data, sr = sf.read(audio_path)

                    # 记录音频文件的基本信息
                    logger.info(
                        f"音频文件 {audio_file} 信息: 采样率={sr}Hz, 时长={len(audio_data) / sr:.2f}秒, 形状={audio_data.shape}")

                    # 检查音频数据是否为空或异常值
                    if len(audio_data) == 0:
                        logger.warning(f"音频文件 {audio_file} 为空，跳过")
                        continue

                    # 检查音频数据的振幅
                    max_amplitude = np.abs(audio_data).max()
                    mean_amplitude = np.abs(audio_data).mean()
                    logger.info(f"音频文件 {audio_file} 振幅: 最大={max_amplitude:.6f}, 平均={mean_amplitude:.6f}")

                    # 重采样到目标采样率
                    target_sr = config['sample_rate']
                    if sr != target_sr:
                        audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=target_sr)
                        logger.info(f"将采样率从 {sr}Hz 重采样到 {target_sr}Hz")

                    # 分段处理
                    segment_duration = config['segment_duration']
                    segment_samples = int(segment_duration * target_sr)
                    hop_duration = config['hop_duration']
                    hop_samples = int(hop_duration * target_sr)

                    logger.info(
                        f"分段参数: 段长={segment_duration}秒, 步长={hop_duration}秒, 段样本数={segment_samples}, 步长样本数={hop_samples}")

                    # 计算可能的片段数
                    possible_segments = max(0, (len(audio_data) - segment_samples)) // hop_samples + 1
                    if possible_segments <= 0:
                        logger.warning(f"音频文件 {audio_file} 长度不足一个片段，跳过")
                        continue

                    logger.info(f"音频文件 {audio_file} 预计可生成 {possible_segments} 个片段")

                    valid_segments = 0
                    discarded_segments = 0

                    # 使用正确的循环计算片段位置
                    for i in range(possible_segments):
                        start_sample = i * hop_samples
                        end_sample = min(start_sample + segment_samples, len(audio_data))
                        segment = audio_data[start_sample:end_sample]

                        if len(segment) < segment_samples:
                            segment = np.pad(segment, (0, segment_samples - len(segment)), mode='constant')

                        # 处理片段并记录是否有语音
                        logger.debug(f"处理片段 {i}, 样本索引: {start_sample}-{end_sample}")
                        features, speech_ratio = self.process_audio_segment(segment, target_sr)

                        if features is not None:
                            # 使用标准格式保存文件：p01_0023.npz
                            output_path = os.path.join(
                                output_dir,
                                f"p{participant_id}_" + f"{i:04d}.npz"
                            )

                            # 检查features是否是字典类型(eGeMAPS特征)
                            if isinstance(features, dict):
                                # 如果是eGeMAPS特征字典，将所有键值对保存到npz文件
                                save_dict = {
                                    'speech_ratio': speech_ratio,
                                    'start_sample': start_sample,
                                    'end_sample': end_sample,
                                    'sample_rate': target_sr,
                                    'segment_number': i,
                                    'feature_type': 'egemaps'  # 标记是eGeMAPS特征
                                }
                                # 添加字典中的所有内容
                                for key, value in features.items():
                                    save_dict[key] = value

                                np.savez(output_path, **save_dict)
                                logger.info(
                                    f"保存片段 {i} 的eGeMAPS特征，形状: {features.get('egemaps_features', 'unknown').shape if hasattr(features.get('egemaps_features', None), 'shape') else 'unknown'}")
                            else:
                                # 如果是梅尔频谱特征，按原来方式保存
                                np.savez(
                                    output_path,
                                    features=features,
                                    speech_ratio=speech_ratio,
                                    start_sample=start_sample,
                                    end_sample=end_sample,
                                    sample_rate=target_sr,
                                    segment_number=i,
                                    feature_type='mel'  # 标记是梅尔频谱特征
                                )
                                logger.debug(f"保存片段 {i} 的梅尔频谱特征")
                            valid_segments += 1
                        else:
                            discarded_segments += 1
                            logger.debug(f"丢弃片段 {i}: 语音活动比例 {speech_ratio:.4f} 不满足要求")

                    processed_count += 1
                    logger.info(
                        f"成功处理音频文件: {audio_file}，生成了 {valid_segments} 个有效片段，丢弃了 {discarded_segments} 个片段")

                    # 如果没有有效片段，输出警告
                    if valid_segments == 0:
                        logger.warning(f"警告: 音频文件 {audio_file} 未生成任何有效片段，请检查VAD参数配置是否合适")

                except Exception as e:
                    logger.error(f"处理音频文件 {audio_file} 时出错: {str(e)}")
                    logger.error(traceback.format_exc())
                    continue

            logger.info(f"音频处理完成。成功处理 {processed_count} 个文件")

            # 如果处理成功，创建标志文件
            if processed_count > 0:
                try:
                    # 创建标志文件并写入处理时间信息
                    with open(flag_file, 'w') as f:
                        import datetime
                        import json
                        processing_info = {
                            'processed_time': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                            'processed_files': processed_count,
                            'total_files': len(audio_files)
                        }
                        json.dump(processing_info, f, indent=2)
                    logger.info(f"创建音频处理标志文件: {flag_file}")
                except Exception as e:
                    logger.error(f"创建音频处理标志文件失败: {str(e)}")

            return processed_count > 0

        except Exception as e:
            logger.error(f"音频处理过程中发生错误: {str(e)}")
            logger.error(traceback.format_exc())
            return False

    def _convert_numpy_to_serializable(self, obj):
        """
        将包含NumPy数组的对象转换为可JSON序列化的对象
        Args:
            obj: 任意对象

        Returns:
            转换后的可序列化对象
        """
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._convert_numpy_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._convert_numpy_to_serializable(item) for item in obj]
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        else:
            return str(obj)

    def get_metadata(self, synced_data: List[SyncedData]) -> dict:
        """
        获取同步数据的元数据，确保可以JSON序列化
        Args:
            synced_data: 同步后的数据列表

        Returns:
            dict: 可序列化的元数据字典
        """
        metadata = {
            'total_samples': len(synced_data),
            'participants': {},
            'emotion_distribution': {},
            'processing_stats': {
                'total_processed': 0,
                'skipped_no_audio': 0,
                'skipped_low_speech': 0,
                'skipped_no_features': 0
            }
        }

        # 统计每个参与者的数据
        for data in synced_data:
            participant_id = data.audio.participant_id
            if participant_id not in metadata['participants']:
                metadata['participants'][participant_id] = {
                    'total_segments': 0,
                    'emotion_distribution': {}
                }

            metadata['participants'][participant_id]['total_segments'] += 1

            # 统计情感分布
            emotion_label = data.emotion_label
            metadata['participants'][participant_id]['emotion_distribution'][emotion_label] = \
                metadata['participants'][participant_id]['emotion_distribution'].get(emotion_label, 0) + 1
            metadata['emotion_distribution'][emotion_label] = \
                metadata['emotion_distribution'].get(emotion_label, 0) + 1

        # 确保所有数据都是可序列化的
        return self._convert_numpy_to_serializable(metadata)

    def synchronize_data(self) -> List[SyncedData]:
        """
        同步音频和生理信号数据，基于相同的片段ID直接配对
        Returns:
            List[SyncedData]: 同步后的数据列表
        """
        self.logger.info("开始同步音频和生理信号数据...")
        self.logger.info("注意：将同时检查'features'和'egemaps_features'作为音频特征键")

        synced_data = []
        speech_threshold = self.config.get('sync_params', {}).get('speech_threshold', 0.2)
        self.logger.info(f"语音活动比例阈值: {speech_threshold}")

        try:
            # 获取处理后的目录
            physio_dir = self.config['paths']['processed_physio_dir']
            audio_dir = self.config['paths']['processed_audio_dir']

            self.logger.info(f"处理后的生理信号数据目录: {physio_dir}")
            self.logger.info(f"处理后的音频数据目录: {audio_dir}")

            if not os.path.exists(physio_dir) or not os.path.exists(audio_dir):
                self.logger.error(f"处理后的数据目录不存在: physio_dir={physio_dir}, audio_dir={audio_dir}")
                return []

            # 获取所有处理后的生理信号数据目录
            participant_dirs = [d for d in os.listdir(physio_dir)
                                if os.path.isdir(os.path.join(physio_dir, d))]

            self.logger.info(f"找到的参与者目录列表: {participant_dirs}")

            if not participant_dirs:
                self.logger.error("在处理后的生理信号数据目录中未找到参与者目录")
                return []

            # 获取音频文件列表并按参与者ID分组
            audio_files_by_participant = {}
            for audio_file in os.listdir(audio_dir):
                if not audio_file.endswith('.npz'):
                    continue
                try:
                    # 从音频文件名中提取参与者ID和片段ID
                    # 支持两种格式：P1_0023.npz 和 p01_0023.npz
                    if audio_file.startswith('P'):
                        # 处理大写P格式
                        parts = audio_file.split('_')
                        if len(parts) != 2:
                            self.logger.warning(f"无效的音频文件名格式: {audio_file}")
                            continue

                        raw_pid = parts[0][1:]  # 去掉P前缀
                        try:
                            pid_num = int(raw_pid)
                            participant_id = f"p{pid_num:02d}"  # 转换为标准格式 p01
                        except ValueError:
                            self.logger.warning(f"无法解析参与者ID: {raw_pid} 从文件 {audio_file}")
                            continue

                        segment_id = int(parts[1].split('.')[0])
                    else:
                        # 处理小写p格式
                        parts = audio_file.split('_')
                        if len(parts) != 2:
                            self.logger.warning(f"无效的音频文件名格式: {audio_file}")
                            continue

                        participant_id = parts[0]  # 已经是标准格式 p01
                        segment_id = int(parts[1].split('.')[0])

                    if participant_id not in audio_files_by_participant:
                        audio_files_by_participant[participant_id] = {}
                    audio_files_by_participant[participant_id][segment_id] = audio_file

                except (IndexError, ValueError) as e:
                    self.logger.warning(f"无法解析音频文件名: {audio_file}, 错误: {str(e)}")
                    continue

            self.logger.info(
                f"按参与者分组的音频文件数量: {[(pid, len(files)) for pid, files in audio_files_by_participant.items()]}")

            # 处理统计
            stats = {
                'total_processed': 0,
                'skipped_no_audio': 0,
                'skipped_low_speech': 0,
                'skipped_no_features': 0,
                'regular_features_count': 0,
                'egemaps_features_count': 0,
                'participants': {},
                'emotion_distribution': {i: 0 for i in range(4)}  # 四种情感类别
            }

            # 处理每个参与者
            for participant_dir in participant_dirs:
                try:
                    participant_id = participant_dir  # 目录名就是参与者ID
                    self.logger.info(f"\n处理参与者: {participant_id}")

                    stats['participants'][participant_id] = {
                        'total_segments': 0,
                        'valid_segments': 0,
                        'emotion_distribution': {i: 0 for i in range(4)}
                    }

                    # 获取该参与者的处理后生理信号数据
                    participant_physio_dir = os.path.join(physio_dir, participant_dir)
                    physio_files = [f for f in os.listdir(participant_physio_dir) if f.endswith('.npz')]

                    if not physio_files:
                        self.logger.warning(f"参与者 {participant_dir} 没有处理后的生理信号数据")
                        continue

                    stats['participants'][participant_id]['total_segments'] = len(physio_files)

                    # 处理每个生理信号文件
                    for physio_file in physio_files:
                        try:
                            # 从文件名中提取片段ID
                            segment_id = int(physio_file.split('_')[1].split('.')[0])

                            # 检查音频文件是否存在
                            if (participant_id not in audio_files_by_participant or
                                    segment_id not in audio_files_by_participant[participant_id]):
                                stats['skipped_no_audio'] += 1
                                continue

                            audio_file = audio_files_by_participant[participant_id][segment_id]
                            audio_path = os.path.join(audio_dir, audio_file)
                            physio_path = os.path.join(participant_physio_dir, physio_file)

                            # 加载数据
                            physio_data = np.load(physio_path, allow_pickle=True)
                            audio_data = np.load(audio_path, allow_pickle=True)

                            # 检查语音活动
                            speech_ratio = float(audio_data.get('speech_ratio', 0))
                            if speech_ratio < speech_threshold:
                                stats['skipped_low_speech'] += 1
                                continue

                            # 创建同步数据对象
                            audio_features = audio_data.get('features', None)
                            if audio_features is None:
                                # 尝试获取eGeMAPS特征
                                audio_features = audio_data.get('egemaps_features', None)
                                if audio_features is None:
                                    stats['skipped_no_features'] += 1
                                    continue
                                else:
                                    self.logger.debug(f"使用eGeMAPS特征: {audio_file}")
                                    stats['egemaps_features_count'] += 1
                            else:
                                stats['regular_features_count'] += 1

                            audio_segment = AudioSegment(
                                start_time=segment_id * 5.0,
                                end_time=(segment_id + 1) * 5.0,
                                audio_data=None,
                                sample_rate=int(audio_data.get('sample_rate', 16000)),
                                features=audio_features,
                                participant_id=participant_id,
                                segment_id=segment_id
                            )

                            physio_segment = PhysioSegment(
                                start_time=segment_id * 5.0,
                                end_time=(segment_id + 1) * 5.0,
                                signals={
                                    'bvp': physio_data['bvp'],
                                    'eda': physio_data['eda'],
                                    'temp': physio_data['temp'],
                                    'ecg': physio_data['ecg']
                                },
                                labels={
                                    'emotion_class': int(physio_data['emotion_class']),
                                    'mean_arousal': float(physio_data['mean_arousal']),
                                    'mean_valence': float(physio_data['mean_valence'])
                                }
                            )

                            # 获取情感类别和唤醒/效价
                            emotion_class = int(physio_data['emotion_class'])
                            arousal = float(physio_data['mean_arousal'])
                            valence = float(physio_data['mean_valence'])

                            # 验证情感类别在0-3范围内，如果不在，重新计算
                            if not 0 <= emotion_class <= 3:
                                self.logger.warning(f"发现无效的情感类别: {emotion_class}，重新计算")
                                emotion_class = self._convert_to_quadrant(arousal, valence)

                            synced = SyncedData(
                                audio=audio_segment,
                                physio=physio_segment,
                                emotion_label=emotion_class,
                                arousal=arousal,
                                valence=valence
                            )

                            synced_data.append(synced)
                            stats['total_processed'] += 1
                            stats['participants'][participant_id]['valid_segments'] += 1

                            # 更新情感分布统计
                            stats['emotion_distribution'][emotion_class] += 1
                            stats['participants'][participant_id]['emotion_distribution'][emotion_class] += 1

                        except Exception as e:
                            self.logger.error(f"同步文件 {physio_file} 时出错: {str(e)}")
                            self.logger.error(traceback.format_exc())
                            continue

                    self.logger.info(
                        f"参与者 {participant_id} 处理完成: "
                        f"总片段={stats['participants'][participant_id]['total_segments']}, "
                        f"有效片段={stats['participants'][participant_id]['valid_segments']}"
                    )

                except Exception as e:
                    self.logger.error(f"处理参与者 {participant_dir} 时出错: {str(e)}")
                    self.logger.error(traceback.format_exc())
                    continue

            if not synced_data:
                self.logger.error("没有成功同步任何数据")
                return []

            # 保存元数据
            metadata = {
                'total_samples': len(synced_data),
                'processing_stats': stats,
                'creation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'config': {
                    'speech_threshold': speech_threshold,
                    'window_size': 5.0
                }
            }

            # 添加每个同步样本的数据到元数据中
            for synced in synced_data:
                sample_key = f"{synced.audio.participant_id}_{synced.audio.segment_id:04d}"
                metadata[sample_key] = {
                    'participant_id': synced.audio.participant_id,
                    'segment_id': synced.audio.segment_id,
                    'emotion_class': int(synced.emotion_label),
                    'arousal': float(synced.arousal),
                    'valence': float(synced.valence),
                    'audio_path': f"{synced.audio.participant_id}_{synced.audio.segment_id:04d}.npz",
                    'physio_path': f"{synced.audio.participant_id}_{synced.audio.segment_id:04d}.npz"
                }

            # 确保所有数据都是JSON可序列化的
            metadata = self._convert_numpy_to_serializable(metadata)

            # 保存元数据到文件
            metadata_file = os.path.join(self.config['paths']['synced_data_dir'], 'sync_metadata.json')
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)

            self.logger.info(f"成功同步 {len(synced_data)} 条数据")
            self.logger.info(f"元数据已保存到: {metadata_file}")

            # 添加更详细的统计信息
            egemaps_count = stats.get('egemaps_features_count', 0)
            regular_count = stats.get('regular_features_count', 0)
            self.logger.info(f"统计信息：")
            self.logger.info(f" - 使用常规特征的样本数: {regular_count}")
            self.logger.info(f" - 使用eGeMAPS特征的样本数: {egemaps_count}")
            self.logger.info(f" - 跳过的样本(无音频): {stats['skipped_no_audio']}")
            self.logger.info(f" - 跳过的样本(低语音活动): {stats['skipped_low_speech']}")
            self.logger.info(f" - 跳过的样本(无特征): {stats['skipped_no_features']}")

            return synced_data

        except Exception as e:
            self.logger.error(f"同步数据时出错: {str(e)}")
            self.logger.error(traceback.format_exc())
            return []

    def get_default_config(self) -> Dict:
        """获取默认配置"""
        return {
            "paths": {
                "audio_dir": "./data/audio",
                "physio_dir": "./data/physio",
                "metadata_dir": "./data/metadata",
                "output_dir": "./data/processed"
            },
            "physio_params": {
                "channels": ["bvp", "eda", "temp", "ecg"],
                "sample_rates": {
                    "bvp": 64.0,
                    "eda": 4.0,
                    "temp": 4.0,
                    "ecg": 1.0
                },
                "target_sample_rate": 4.0,
                "normalize": True,
                "participant_level_normalization": True  # 启用参与者级别标准化
            },
            "audio_params": {
                "sample_rate": 16000,
                "feature_type": "mel",
                "egemaps_dim": 88
            },
            "sync_params": {
                "speech_threshold": 0.2,
                "window_size": 5.0,
                "hop_size": 1.0,
                "segment_duration": 5.0,
                "hop_duration": 1.0
            },
            "data_params": {
                "segment_duration": 5.0,
                "utc_offset": 9
            }
        }