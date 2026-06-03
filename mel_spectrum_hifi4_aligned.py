"""
Python mel spectrogram extraction aligned with HiFi4 NatureDSP logmelf API.

Replicates the exact processing pipeline of logmelf_process():
  1. Windowing (user-specified, default Hann)
  2. Real FFT
  3. Magnitude spectrum: |X[k]| = sqrt(re^2 + im^2)
  4. Triangular mel filterbank (HTK mel scale, HTK weights)
  5. FBE clamp: max(fbe, 1.0) * 2^scaleExp
  6. Natural log

Parameters match logmel_params_t defaults.
"""
import numpy as np


def hz2mel_htk(hz):
    """HTK mel scale: 2595 * log10(1 + f/700)"""
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel2hz_htk(mel):
    """Inverse HTK mel scale"""
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def build_filterbank_htk(sr, fft_size, num_bands, low_freq, upp_freq):
    """
    Build triangular mel filterbank weights identical to HiFi4 buildFilterbank (HTK mode).

    Returns:
        weights: array of shape (binUpp-binLow,), concatenated triangle weights
        segments: array of shape (num_bands+1,), bin counts per segment
        binLow, binUpp: FFT bin range
    """
    # Bin range: HTK rounding (round to nearest, then truncate +1/-0)
    binLow = int(np.round(low_freq / sr * fft_size)) + 1
    binUpp = int(np.round(upp_freq / sr * fft_size))
    binUpp = min(binUpp, fft_size // 2 + 1)
    binLow = min(binLow, binUpp)

    mel_low = hz2mel_htk(low_freq)
    mel_upp = hz2mel_htk(upp_freq)
    mel_step = (mel_upp - mel_low) / (num_bands + 1)

    weights = np.zeros(binUpp - binLow, dtype=np.float64)
    segments = np.zeros(num_bands + 1, dtype=np.int32)

    bin_l = binLow
    mel_l = mel_low

    for m in range(num_bands):
        mel_r = mel_low + mel_step * (m + 1)
        lin_r = mel2hz_htk(mel_r)
        bin_r = max(binLow, min(binUpp, int(lin_r / sr * fft_size) + 1))

        for n in range(bin_l, bin_r):
            f = n / fft_size * sr
            weights[n - binLow] = (hz2mel_htk(f) - mel_l) / mel_step

        segments[m] = bin_r - bin_l
        mel_l = mel_r
        bin_l = bin_r

    # Last segment (negative slope of last triangle)
    mel_r = mel_upp
    bin_r = binUpp
    for n in range(bin_l, bin_r):
        f = n / fft_size * sr
        weights[n - binLow] = (mel_r - hz2mel_htk(f)) / mel_step

    segments[num_bands] = bin_r - bin_l
    return weights, segments, binLow, binUpp


def logmelf_process(spectra, sr, fft_size, num_bands, low_freq, upp_freq,
                    scale_exp=15, log_base='natural'):
    """
    Compute log mel filterbank energies for one frame, matching HiFi4 logmelf_process.

    Args:
        spectra: complex FFT output, shape (fft_size//2+1,)
        sr: sample rate
        fft_size: FFT size
        num_bands: number of mel bands
        low_freq: lower frequency edge (Hz)
        upp_freq: upper frequency edge (Hz)
        scale_exp: scale exponent (default 15 for signal in [-1,1])
        log_base: 'natural' or 'log10'

    Returns:
        logFbe: log-scaled filterbank energies, shape (num_bands,)
    """
    weights, segments, binLow, binUpp = build_filterbank_htk(
        sr, fft_size, num_bands, low_freq, upp_freq)

    # Magnitude spectrum
    mag = np.abs(spectra[binLow:binUpp]).astype(np.float64)

    # Compute FBE using overlapping triangles
    spec_scale = 2.0 ** scale_exp
    fbe = np.zeros(num_bands, dtype=np.float64)
    offset = 0

    # Positive slope of first triangle
    n0 = segments[0]
    acc_l = np.sum(weights[offset:offset + n0] * mag[offset:offset + n0])
    offset += n0

    for m in range(num_bands - 1):
        n_seg = segments[m + 1]
        w = weights[offset:offset + n_seg]
        s = mag[offset:offset + n_seg]
        # Negative slope for band m: weight = (1-w)
        acc_l += np.sum((1.0 - w) * s)
        fbe[m] = max(1.0, spec_scale * acc_l)
        # Positive slope for band m+1
        acc_l = np.sum(w * s)
        offset += n_seg

    # Last segment: negative slope of last triangle
    n_seg = segments[num_bands]
    w = weights[offset:offset + n_seg]
    s = mag[offset:offset + n_seg]
    acc_l += np.sum(w * s)
    fbe[num_bands - 1] = max(1.0, spec_scale * acc_l)

    # Log
    if log_base == 'log10':
        return np.log10(fbe).astype(np.float32)
    else:
        return np.log(fbe).astype(np.float32)


def _segments_to_dense_matrix(weights, segments, binLow, binUpp, num_bands):
    """Convert sparse segment-based filterbank to dense matrix (num_bands, binUpp-binLow).
    Replicates the overlapping triangle accumulation logic of logmelf_process."""
    bin_num = binUpp - binLow
    fb = np.zeros((num_bands, bin_num), dtype=np.float64)
    offset = 0

    # First segment: positive slope only contributes to band 0
    n0 = segments[0]
    fb[0, offset:offset + n0] = weights[offset:offset + n0]
    offset += n0

    for m in range(num_bands - 1):
        n_seg = segments[m + 1]
        w = weights[offset:offset + n_seg]
        # Negative slope for band m
        fb[m, offset:offset + n_seg] += (1.0 - w)
        # Positive slope for band m+1
        fb[m + 1, offset:offset + n_seg] += w
        offset += n_seg

    # Last segment: negative slope for last band
    n_seg = segments[num_bands]
    fb[num_bands - 1, offset:offset + n_seg] += weights[offset:offset + n_seg]

    return fb


def _make_window(win_len, win_type='hann_symmetric'):
    """Generate window function.
    Args:
        win_len: window length in samples
        win_type: 'hann_symmetric'  - standard symmetric Hann (numpy default)
                  'hann_periodic'   - periodic/DFT-even Hann (microfrontend style)
                  'hamming'         - Hamming window
                  'rectangular'     - no windowing
    """
    if win_type == 'hann_periodic':
        i = np.arange(win_len)
        return 0.5 - 0.5 * np.cos(2.0 * np.pi * (i + 0.5) / win_len)
    elif win_type == 'hann_symmetric':
        return np.hanning(win_len)
    elif win_type == 'hamming':
        return np.hamming(win_len)
    elif win_type == 'rectangular':
        return np.ones(win_len)
    else:
        raise ValueError(f"Unknown window type: {win_type}")


def compute_mel_spectrum_hifi4_aligned(signal, audio_fs, n_filters=40,
                                       frame_size=0.032, frame_stride=0.01,
                                       low_freq=0.0, upp_freq=8000.0,
                                       scale_exp=15, log_base='natural',
                                       win_type='hann_symmetric'):
    """
    Extract mel spectrogram aligned with HiFi4 logmelf pipeline (vectorized).

    Args:
        signal: audio signal (float, range [-1,1] or int16)
        audio_fs: sample rate
        n_filters: number of mel bands (<=40)
        frame_size: frame length in seconds
        frame_stride: frame hop in seconds
        low_freq: lower frequency edge (Hz)
        upp_freq: upper frequency edge (Hz)
        scale_exp: scale exponent (15 for [-1,1] signal)
        log_base: 'natural' or 'log10'
        win_type: window function type:
                  'hann_symmetric'  - standard symmetric Hann (default)
                  'hann_periodic'   - periodic Hann (microfrontend style)
                  'hamming'         - Hamming window
                  'rectangular'     - no windowing

    Returns:
        log_fbe: shape (num_frames, n_filters), float32
    """
    sig = np.asarray(signal, dtype=np.float64)
    if np.max(np.abs(sig)) > 2.0:
        sig = sig / 32768.0

    win_len = int(frame_size * audio_fs)
    hop_len = int(frame_stride * audio_fs)
    fft_size = 1
    while fft_size < win_len:
        fft_size <<= 1

    num_frames = max(0, (len(sig) - win_len) // hop_len + 1)
    if num_frames == 0:
        return np.zeros((0, n_filters), dtype=np.float32)

    # Vectorized framing + windowing
    window = _make_window(win_len, win_type)
    indices = np.arange(win_len)[None, :] + np.arange(num_frames)[:, None] * hop_len
    frames = sig[indices] * window

    # Batch zero-pad + FFT
    if fft_size > win_len:
        padded = np.zeros((num_frames, fft_size), dtype=np.float64)
        padded[:, :win_len] = frames
    else:
        padded = frames
    spectra = np.fft.rfft(padded, n=fft_size)  # (num_frames, fft_size//2+1)

    # Build dense filterbank matrix
    weights, segments, binLow, binUpp = build_filterbank_htk(
        audio_fs, fft_size, n_filters, low_freq, upp_freq)
    fb_matrix = _segments_to_dense_matrix(weights, segments, binLow, binUpp, n_filters)

    # Batch magnitude spectrum + matrix multiply
    mag = np.abs(spectra[:, binLow:binUpp])  # (num_frames, bin_num)
    fbe = mag @ fb_matrix.T                  # (num_frames, n_filters)

    # Clamp and scale
    spec_scale = 2.0 ** scale_exp
    fbe = np.maximum(1.0, spec_scale * fbe)

    # Log
    if log_base == 'log10':
        return np.log10(fbe).astype(np.float32)
    else:
        return np.log(fbe).astype(np.float32)


def extract_mel_features_hifi4_aligned(audio_file, audio_fs, n_mels=40,
                                       buffer_size=0.5, step_size=0.5,
                                       frame_rate=100, win_type='hann_periodic',
                                       padding=0):
    """
    从音频文件提取mel特征，输出与HiFi4 NatureDSP logmel32x32对齐。

    与 C 端对齐的关键参数:
      - win_type='hann_periodic'  (C 端 hann periodic half-shift 窗)
      - padding=0                 (C 端无额外 padding，窗口 8032 samples)
      - scale_exp=15              (对应 scaleExp=15+bexp 的浮点等效)
    """
    import librosa
    audio_signal, _ = librosa.load(audio_file, sr=audio_fs)
    buffer_samples = int(buffer_size * audio_fs)
    step_samples = int(step_size * audio_fs)

    num_frames = (buffer_samples - 512) // 160 + 1+1  # C 端窗口为 8032 samples = (48-1)*160+512

    model_input = []
    for i in range(0, len(audio_signal) - buffer_samples + 1, step_samples):
        buf = audio_signal[i:i + buffer_samples]
        if padding > 0:
            buf = np.pad(buf, (0, padding), mode='constant')
        # C 端窗口为 8032 samples = (48-1)*160+512，补 32 个零对齐

        stft_win_samples = (num_frames-1)*160 + 512

        if len(buf) < stft_win_samples:
            buf = np.pad(buf, (0, stft_win_samples - len(buf)), mode='constant')
        log_fbe = compute_mel_spectrum_hifi4_aligned(
            buf, audio_fs, n_filters=n_mels,
            frame_size=0.032, frame_stride=1.0 / frame_rate,
            low_freq=0.0, upp_freq=8000.0,
            scale_exp=15, log_base='natural',
            win_type=win_type)
        model_input.append(log_fbe)

    return np.array(model_input)


if __name__ == '__main__':
    import sys
    # Quick test with a sine wave
    sr = 16000
    t = np.arange(sr, dtype=np.float64) / sr
    sig = 0.5 * np.sin(2 * np.pi * 440 * t)
    result = compute_mel_spectrum_hifi4_aligned(sig, sr)
    print(f"Output shape: {result.shape}")
    print(f"Sample values (frame 0): {result[0, :5]}")
