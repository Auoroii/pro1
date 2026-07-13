import numpy as np
import logging
from collections import defaultdict


class TemporalPredictionEnhancer:
    def __init__(self, window_size=5, confidence_threshold=0.6, weights=None,
                 multimodal_bonus=0.1):
        """
        初始化时域预测增强器

        Args:
            window_size: 历史窗口大小
            confidence_threshold: 置信度阈值，低于此值的预测将被过滤
            weights: 时间窗口内各预测的权重，若为None则使用指数衰减权重
            multimodal_bonus: 多模态数据预测的附加置信度提升
        """
        self.window_size = window_size
        self.confidence_threshold = confidence_threshold
        self.multimodal_bonus = multimodal_bonus
        self.logger = logging.getLogger('tpe')

        # 为每个受试者维护一个预测历史
        self.prediction_history = defaultdict(lambda: defaultdict(list))
        # 记录数据模态类型
        self.modality_history = defaultdict(list)

        # 设置权重
        if weights is None:
            self.weights = [np.exp(-i / 2) for i in range(window_size)]
            # 归一化权重
            self.weights = [w / sum(self.weights) for w in self.weights]
        else:
            self.weights = weights

        self.logger.info(f"初始化TPE增强器: 窗口大小={window_size}, 置信度阈值={confidence_threshold}, "
                         f"多模态奖励={multimodal_bonus}, 权重={self.weights}")

    def update(self, participant_id, predictions, confidences, is_multimodal):
        """
        更新特定受试者的预测历史

        Args:
            participant_id: 受试者ID
            predictions: 当前预测的情绪类别
            confidences: 当前预测的置信度
            is_multimodal: 是否为多模态数据

        Returns:
            None
        """
        # 为多模态数据增加置信度奖励
        if is_multimodal:
            confidences = [min(conf + self.multimodal_bonus, 1.0) for conf in confidences]

        # 记录模态类型
        self.modality_history[participant_id].append(is_multimodal)
        if len(self.modality_history[participant_id]) > self.window_size:
            self.modality_history[participant_id].pop(0)

        # 为每个情绪类别维护一个历史队列
        for pred, conf in zip(predictions, confidences):
            # 只保存置信度高于阈值的预测
            if conf > self.confidence_threshold:
                # 存储(预测类别, 置信度, 是否多模态)
                self.prediction_history[participant_id][pred].append((conf, is_multimodal))

                # 保持窗口大小
                if len(self.prediction_history[participant_id][pred]) > self.window_size:
                    self.prediction_history[participant_id][pred].pop(0)

    def enhance(self, participant_id, current_predictions, current_confidences, is_multimodal):
        """
        增强当前预测，结合历史预测

        Args:
            participant_id: 受试者ID
            current_predictions: 当前预测的情绪类别
            current_confidences: 当前预测的置信度
            is_multimodal: 是否为多模态数据

        Returns:
            增强后的预测类别和置信度
        """
        # 更新历史
        self.update(participant_id, current_predictions, current_confidences, is_multimodal)

        # 计算每个类别的加权累积分数
        class_scores = defaultdict(float)

        # 当前预测的贡献
        for pred, conf in zip(current_predictions, current_confidences):
            adjusted_conf = conf
            if is_multimodal:
                adjusted_conf = min(conf + self.multimodal_bonus, 1.0)
            class_scores[pred] += adjusted_conf * self.weights[0]

        # 历史预测的贡献
        for pred_class, history in self.prediction_history[participant_id].items():
            if len(history) > 0:
                # 计算加权分数，考虑历史预测的模态
                for i, (conf, is_multi) in enumerate(history[-min(len(history), self.window_size):]):
                    weight_idx = i + 1
                    if weight_idx < len(self.weights):
                        class_scores[pred_class] += conf * self.weights[weight_idx]

        # 找出得分最高的类别
        if class_scores:
            enhanced_prediction = max(class_scores.items(), key=lambda x: x[1])
            return enhanced_prediction[0], enhanced_prediction[1]
        else:
            # 如果没有历史数据，返回当前最高置信度的预测
            max_idx = np.argmax(current_confidences)
            return current_predictions[max_idx], current_confidences[max_idx]