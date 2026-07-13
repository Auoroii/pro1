"""
日志工具模块
提供统一的日志配置和管理
"""
import logging
import os
from typing import Optional


def setup_logger(
        log_dir: str,
        log_level: str = 'INFO',
        console_output: bool = True
) -> logging.Logger:
    """
    设置日志记录器

    Args:
        log_dir: 日志目录路径
        log_level: 日志级别，可以是 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'
        console_output: 是否输出到控制台，默认为 True

    Returns:
        logging.Logger: 配置好的日志记录器
    """
    # 创建日志记录器
    logger = logging.getLogger('kemocon')

    # 转换日志级别
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    # 设置日志格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 添加文件处理器
    if log_dir:
        # 确保日志目录存在
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, 'emotion_recognition.log')
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.DEBUG)  # 文件记录器使用更详细的日志级别
        logger.addHandler(file_handler)

    # 添加控制台处理器
    if console_output:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler.setLevel(numeric_level)  # 控制台使用指定的日志级别
        logger.addHandler(console_handler)

    # 设置第三方库的日志级别
    for lib in ['matplotlib', 'PIL', 'urllib3']:
        logging.getLogger(lib).setLevel(logging.WARNING)

    return logger