"""用 test_pcm_8080.raw 验证 HiFi4 mel 特征，与 Kotlin 端对比。"""
import numpy as np
import sys
sys.path.insert(0, '.')

from mel_spectrum_hifi4_aligned import compute_mel_spectrum_hifi4_aligned

# 读取同一份 PCM 数据
raw_path = r"E:\GJX_Project\APK_test\py_audiorecord\app\src\main\assets\test_pcm_8080.raw"
byte_data = open(raw_path, 'rb').read()
pcm_int16 = np.frombuffer(byte_data, dtype=np.int16)
print(f"PCM 长度: {len(pcm_int16)}")
print(f"PCM 前10个值: {pcm_int16[:10].tolist()}")

# 转 float 归一化
pcm_float = pcm_int16.astype(np.float64) / 32768.0

# 提取特征（参数与 Kotlin 完全一致）
log_fbe = compute_mel_spectrum_hifi4_aligned(
    pcm_float, 16000,
    n_filters=40,
    frame_size=0.032,
    frame_stride=0.01,
    low_freq=0.0,
    upp_freq=8000.0,
    scale_exp=15,
    log_base='natural',
    win_type='hann_periodic'
)

print(f"mel shape: {log_fbe.shape}")
print(f"melFlat 总长度: {log_fbe.size}, 帧数: {log_fbe.shape[0]}")

for i in range(min(5, log_fbe.shape[0])):
    print(f"第{i}帧: {log_fbe[i].tolist()}")
