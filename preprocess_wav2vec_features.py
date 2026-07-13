import os
import glob
import numpy as np
import torch
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from tqdm.notebook import tqdm # 使用 notebook 的 tqdm 以获得更好的显示效果，如果普通环境用 from tqdm import tqdm
import logging
import re # 用于解析文件名

# --- 配置区域 ---
# !! 请在运行前仔细检查并修改以下路径 !!
NPZ_DIR = "/root/autodl-tmp/projectkemo/output/processed_audio/" # 包含 .npz 元数据文件的目录
RAW_AUDIO_DIR = "/root/autodl-tmp/EmoConDataset/pre_audio/"      # 包含原始长音频文件 (P1.wav, P2.wav...) 的目录
OUTPUT_FEATURE_DIR = "/root/autodl-tmp/projectkemo/output/wav2vec_features/" # 保存提取的 Wav2Vec 特征的目录

MODEL_NAME = "/root/autodl-tmp/hf_models/wav2vec2-base/" # 使用你存放模型文件的本地路径
TARGET_SAMPLE_RATE = 16000 # Wav2Vec 2.0 需要的采样率
# ---------------

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def extract_participant_num(filename):
    """从 pXX_YYYY.npz 文件名中提取参与者编号 XX"""
    match = re.match(r"p(\d+)_", filename)
    if match:
        return int(match.group(1))
    return None

def main():
    logging.info("开始 Wav2Vec 2.0 特征提取预处理...")

    # 检查输出目录是否存在，如果不存在则创建
    if not os.path.exists(OUTPUT_FEATURE_DIR):
        logging.info(f"输出目录 {OUTPUT_FEATURE_DIR} 不存在，正在创建...")
        os.makedirs(OUTPUT_FEATURE_DIR)

    # 检查设备 (GPU or CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"将使用设备: {device}")

    # 加载 Wav2Vec 2.0 模型和处理器
    logging.info(f"正在加载模型: {MODEL_NAME}")
    try:
        processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
        model = Wav2Vec2Model.from_pretrained(MODEL_NAME).to(device)
        model.eval() # 设置为评估模式
    except Exception as e:
        logging.error(f"加载模型或处理器失败: {e}")
        return

    logging.info("模型加载完成.")

    # 查找所有 .npz 文件
    npz_files = glob.glob(os.path.join(NPZ_DIR, "p*.npz"))
    if not npz_files:
        logging.error(f"在目录 {NPZ_DIR} 中未找到任何 .npz 文件。请检查路径。")
        return
    logging.info(f"找到 {len(npz_files)} 个 .npz 元数据文件。")

    # --- 开始处理每个文件 ---
    processed_count = 0
    skipped_count = 0
    error_count = 0

    # 使用 tqdm 显示进度条
    for npz_path in tqdm(npz_files, desc="处理音频片段"):
        base_filename = os.path.basename(npz_path)
        output_filename = os.path.splitext(base_filename)[0] + ".pt" # 输出文件名用 .pt 后缀
        output_feature_path = os.path.join(OUTPUT_FEATURE_DIR, output_filename)

        # 如果特征文件已存在，则跳过
        if os.path.exists(output_feature_path):
            logging.debug(f"特征文件 {output_feature_path} 已存在，跳过。")
            skipped_count += 1
            continue

        try:
            # 1. 解析参与者编号
            participant_num = extract_participant_num(base_filename)
            if participant_num is None:
                logging.warning(f"无法从 {base_filename} 解析参与者编号，跳过。")
                skipped_count += 1
                continue

            # 2. 构建原始音频文件路径 (假设 P1.wav, P2.wav...)
            raw_audio_filename = f"P{participant_num}.wav"
            raw_audio_path = os.path.join(RAW_AUDIO_DIR, raw_audio_filename)

            if not os.path.exists(raw_audio_path):
                logging.warning(f"找不到对应的原始音频文件 {raw_audio_path} (来自 {base_filename})，跳过。")
                skipped_count += 1
                continue

            # 3. 加载 .npz 元数据
            metadata = np.load(npz_path)
            start_sample = int(metadata['start_sample'])
            end_sample = int(metadata['end_sample'])
            original_sample_rate = int(metadata['sample_rate'])
            metadata.close() # 关闭 npz 文件

            num_frames = end_sample - start_sample
            if num_frames <= 0:
                 logging.warning(f"文件 {base_filename} 的采样点信息无效 (start={start_sample}, end={end_sample})，跳过。")
                 skipped_count += 1
                 continue

            # 4. 加载音频片段
            # 使用 torchaudio 加载指定片段，frame_offset 是起始采样点，num_frames 是要读取的采样点数
            audio_segment, sr = torchaudio.load(raw_audio_path, frame_offset=start_sample, num_frames=num_frames)

            # 5. 检查并重采样至目标采样率
            if sr != TARGET_SAMPLE_RATE:
                logging.debug(f"文件 {base_filename} 原始采样率 {sr} != {TARGET_SAMPLE_RATE}，进行重采样...")
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=TARGET_SAMPLE_RATE)
                audio_segment = resampler(audio_segment)

            # 确保音频是单声道 (Wav2Vec2 通常处理单声道)
            if audio_segment.shape[0] > 1:
                audio_segment = torch.mean(audio_segment, dim=0, keepdim=True)

            # 6. 使用处理器准备模型输入
            # processor 会处理采样率转换（虽然我们已经手动做了）、归一化、填充等
            # 注意：需要传递 sampling_rate 参数
            input_values = processor(audio_segment.squeeze(0), sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt").input_values
            input_values = input_values.to(device) # 将输入移动到 GPU/CPU

            # 7. 模型推理 (关闭梯度计算以节省内存)
            with torch.no_grad():
                outputs = model(input_values)

            # 8. 提取最后一层隐藏状态并进行平均池化
            # last_hidden_state shape: (batch_size=1, sequence_length, hidden_size=768 for base model)
            last_hidden_state = outputs.last_hidden_state
            # 对序列长度维度 (dim=1) 进行平均池化
            pooled_features = torch.mean(last_hidden_state, dim=1) # shape: (1, hidden_size)

            # 9. 保存特征 (移动到 CPU 并保存为 .pt 文件)
            feature_tensor = pooled_features.squeeze(0).cpu() # shape: (hidden_size,)
            torch.save(feature_tensor, output_feature_path)

            processed_count += 1
            logging.debug(f"成功处理并保存特征到 {output_feature_path}")

        except torchaudio.TorchaudioException as e:
            logging.error(f"加载或处理音频文件 {raw_audio_path} (片段对应 {base_filename}) 时出错: {e}")
            error_count += 1
        except Exception as e:
            logging.error(f"处理文件 {npz_path} 时发生未知错误: {e}")
            error_count += 1

    # --- 处理结束 ---
    logging.info("="*30 + " 处理完成 " + "="*30)
    logging.info(f"总共找到 .npz 文件: {len(npz_files)}")
    logging.info(f"成功处理并保存特征: {processed_count}")
    logging.info(f"已存在或因其他原因跳过: {skipped_count}")
    logging.info(f"处理过程中发生错误: {error_count}")
    logging.info(f"提取的 Wav2Vec 2.0 特征已保存到: {OUTPUT_FEATURE_DIR}")

if __name__ == "__main__":
    main()