#!/usr/bin/env python3
"""一键数据预处理流水线 (K-EmoCon)
顺序执行：生理信号处理 -> Wav2Vec特征提取 -> 会话索引生成
"""

import os
import sys
import yaml
import logging
import argparse
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def run_command(script_name: str, step_name: str, extra_args: str = ""):
    """使用当前 Python 解释器执行脚本，并在失败时立即退出"""
    python_exec = sys.executable
    command = f"{python_exec} {script_name} {extra_args}".strip()

    logger.info("\n>>> 正在执行步骤: %s", step_name)
    logger.info("命令: %s", command)

    exit_code = os.system(command)
    if exit_code != 0:
        logger.error("❌ 步骤 '%s' 失败! (退出码: %s)", step_name, exit_code)
        sys.exit(exit_code if exit_code != 0 else 1)

    logger.info("✅ 步骤 '%s' 完成。", step_name)


def main():
    parser = argparse.ArgumentParser(description='K-EmoCon 数据预处理流水线')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('--skip-physio', action='store_true', help='跳过生理信号预处理（如果已有数据）')
    parser.add_argument('--skip-audio', action='store_true', help='跳过音频特征提取（如果已有数据）')
    parser.add_argument('--index-only', action='store_true', help='只生成索引文件（跳过所有预处理）')
    args = parser.parse_args()

    if not os.path.exists(args.config):
        logger.error("配置文件未找到: %s", args.config)
        sys.exit(1)

    config = load_config(args.config)

    # 从配置中提取常用路径/参数
    hop_duration = config['data_params']['hop_duration']
    wav2vec_dir = config['paths']['wav2vec_features_dir']
    data_dir = config['paths']['data_dir']

    logger.info("🚀 开始 K-EmoCon 数据预处理流水线")
    logger.info("使用配置: %s (hop_duration=%.2fs)", args.config, hop_duration)

    # 步骤 1: 生理信号预处理（可选）
    if not args.skip_physio and not args.index_only:
        if os.path.exists("preprocess_physio_features.py"):
            run_command("preprocess_physio_features.py", "预处理生理信号 (Physio)",
                        f"--config {args.config}")
        else:
            logger.warning("⚠️  未找到 preprocess_physio_features.py，跳过生理信号预处理")
            logger.info("如果已有预处理数据，可以继续")
    else:
        logger.info("⏭️  跳过生理信号预处理")

    # 步骤 2: Wav2Vec 音频特征提取（可选）
    if not args.skip_audio and not args.index_only:
        if os.path.exists("preprocess_wav2vec_features.py"):
            run_command("preprocess_wav2vec_features.py", "提取 Wav2Vec 音频特征 (Audio)",
                        f"--config {args.config}")
        else:
            logger.warning("⚠️  未找到 preprocess_wav2vec_features.py，跳过音频特征提取")
    else:
        logger.info("⏭️  跳过音频特征提取")

    # 步骤 3: 生成样本索引 (用于 Stage 1)
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    sample_index_path = os.path.join(data_dir, "sample_index.json")
    physio_dir = config['paths']['processed_physio_dir']
    run_command("generate_sample_index.py", "生成样本索引 (Sample Index)",
                f"--wav2vec_dir {wav2vec_dir} --physio_dir {physio_dir} --output {sample_index_path}")

    # 步骤 4: 生成会话索引 (用于 Stage 2)
    session_index_path = os.path.join(data_dir, "session_index.json")
    run_command("generate_session_index.py", "生成会话索引 (Session Index)",
                f"--data_dir {wav2vec_dir} --output {session_index_path}")

    logger.info("\n" + "=" * 50)
    logger.info("🎉 所有预处理步骤已成功完成！")
    logger.info("=" * 50)
    logger.info("生成的索引文件:")
    logger.info("  - %s (用于 Stage 1 训练)", sample_index_path)
    logger.info("  - %s (用于 Stage 2 GNN训练)", session_index_path)
    logger.info("\n现在可以运行训练脚本，例如:")
    logger.info("%s train.py", sys.executable)
    logger.info("%s train_two_stage.py", sys.executable)


if __name__ == "__main__":
    main()
