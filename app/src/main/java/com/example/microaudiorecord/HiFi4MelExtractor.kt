package com.example.microaudiorecord

import kotlin.math.*

/**
 * HiFi4 NatureDSP logmelf 对齐的梅尔谱提取器（纯 Kotlin 实现）。
 *
 * Pipeline: hann_periodic 窗 → real FFT → |X[k]| → HTK mel filterbank → clamp → ln
 *
 * 参数: sr=16000, fftSize=512, winLen=512, hopLen=160,
 *       numBands=40, lowFreq=0, uppFreq=8000, scaleExp=15
 */
class HiFi4MelExtractor(
    private val sampleRate: Int = 16000,
    private val numBands: Int = 40,
    private val winLen: Int = 512,
    private val hopLen: Int = 160,
    private val lowFreq: Double = 0.0,
    private val uppFreq: Double = 8000.0,
    private val scaleExp: Int = 15
) {
    private val fftSize = winLen  // next power of 2 >= winLen, here 512
    private val fftOutLen = fftSize / 2 + 1  // 257

    // 预计算
    private val window = buildHannPeriodic(winLen)
    private val fbMatrix: Array<DoubleArray>  // (numBands, binUpp-binLow)
    private val binLow: Int
    private val binUpp: Int
    private val specScale = (1L shl scaleExp).toDouble()  // 2^15 = 32768.0

    // FFT 预计算 twiddle factors
    private val cosTable = DoubleArray(fftSize / 2)
    private val sinTable = DoubleArray(fftSize / 2)

    init {
        // Twiddle factors
        for (i in 0 until fftSize / 2) {
            val angle = -2.0 * PI * i / fftSize
            cosTable[i] = cos(angle)
            sinTable[i] = sin(angle)
        }

        // Build filterbank
        val fb = buildFilterbankHTK()
        binLow = fb.binLow
        binUpp = fb.binUpp
        fbMatrix = buildDenseMatrix(fb)
    }

    /**
     * 从 int16 PCM 提取 log mel 特征。
     * @param pcm int16 采样点
     * @return FloatArray, 长度 = numFrames * numBands, 行优先
     */
    fun extract(pcm: ShortArray): FloatArray {
        val numFrames = maxOf(0, (pcm.size - winLen) / hopLen + 1)
        if (numFrames == 0) return FloatArray(0)

        val binCount = binUpp - binLow
        val result = FloatArray(numFrames * numBands)

        // 复用缓冲区
        val frame = DoubleArray(fftSize)
        val fftReal = DoubleArray(fftOutLen)
        val fftImag = DoubleArray(fftOutLen)
        val mag = DoubleArray(binCount)

        for (f in 0 until numFrames) {
            val offset = f * hopLen

            // 分帧 + 加窗 + int16→float归一化
            for (i in 0 until winLen) {
                frame[i] = pcm[offset + i].toDouble() / 32768.0 * window[i]
            }
            // zero-pad (fftSize == winLen here, so no padding needed)

            // Real FFT
            realFFT(frame, fftReal, fftImag)

            // 幅度谱 [binLow, binUpp)
            for (i in 0 until binCount) {
                val bi = binLow + i
                val re = fftReal[bi]
                val im = fftImag[bi]
                mag[i] = sqrt(re * re + im * im)
            }

            // mel filterbank: fbe = mag × fbMatrix^T
            for (b in 0 until numBands) {
                var sum = 0.0
                val row = fbMatrix[b]
                for (i in 0 until binCount) {
                    sum += mag[i] * row[i]
                }
                // clamp + scale + ln
                val fbe = maxOf(1.0, specScale * sum)
                result[f * numBands + b] = ln(fbe).toFloat()
            }
        }

        return result
    }

    // ==================== Hann periodic window ====================

    private fun buildHannPeriodic(len: Int): DoubleArray {
        return DoubleArray(len) { i ->
            0.5 - 0.5 * cos(2.0 * PI * (i + 0.5) / len)
        }
    }

    // ==================== HTK mel filterbank ====================

    private data class FilterbankResult(
        val weights: DoubleArray,
        val segments: IntArray,
        val binLow: Int,
        val binUpp: Int
    )

    private fun hz2mel(hz: Double): Double = 2595.0 * log10(1.0 + hz / 700.0)
    private fun mel2hz(mel: Double): Double = 700.0 * (10.0.pow(mel / 2595.0) - 1.0)

    private fun buildFilterbankHTK(): FilterbankResult {
        var bLow = (lowFreq / sampleRate * fftSize).roundToInt() + 1
        var bUpp = (uppFreq / sampleRate * fftSize).roundToInt()
        bUpp = minOf(bUpp, fftSize / 2 + 1)
        bLow = minOf(bLow, bUpp)

        val melLow = hz2mel(lowFreq)
        val melUpp = hz2mel(uppFreq)
        val melStep = (melUpp - melLow) / (numBands + 1)

        val weights = DoubleArray(bUpp - bLow)
        val segments = IntArray(numBands + 1)

        var binL = bLow
        var melL = melLow

        for (m in 0 until numBands) {
            val melR = melLow + melStep * (m + 1)
            val linR = mel2hz(melR)
            val binR = maxOf(bLow, minOf(bUpp, (linR / sampleRate * fftSize).toInt() + 1))

            for (n in binL until binR) {
                val freq = n.toDouble() / fftSize * sampleRate
                weights[n - bLow] = (hz2mel(freq) - melL) / melStep
            }
            segments[m] = binR - binL
            melL = melR
            binL = binR
        }

        // Last segment
        val binR = bUpp
        for (n in binL until binR) {
            val freq = n.toDouble() / fftSize * sampleRate
            weights[n - bLow] = (melUpp - hz2mel(freq)) / melStep
        }
        segments[numBands] = binR - binL

        return FilterbankResult(weights, segments, bLow, bUpp)
    }

    private fun buildDenseMatrix(fb: FilterbankResult): Array<DoubleArray> {
        val binCount = fb.binUpp - fb.binLow
        val matrix = Array(numBands) { DoubleArray(binCount) }
        var offset = 0

        // First segment: positive slope → band 0
        val n0 = fb.segments[0]
        for (i in offset until offset + n0) {
            matrix[0][i] = fb.weights[i]
        }
        offset += n0

        for (m in 0 until numBands - 1) {
            val nSeg = fb.segments[m + 1]
            for (i in 0 until nSeg) {
                val w = fb.weights[offset + i]
                matrix[m][offset + i] += (1.0 - w)      // negative slope for band m
                matrix[m + 1][offset + i] += w           // positive slope for band m+1
            }
            offset += nSeg
        }

        // Last segment: negative slope → last band
        val nSeg = fb.segments[numBands]
        for (i in 0 until nSeg) {
            matrix[numBands - 1][offset + i] += fb.weights[offset + i]
        }

        return matrix
    }

    // ==================== In-place radix-2 real FFT ====================

    private fun realFFT(input: DoubleArray, outReal: DoubleArray, outImag: DoubleArray) {
        val n = fftSize
        val halfN = n / 2

        // Pack real input into complex: even→real, odd→imag
        val re = DoubleArray(halfN)
        val im = DoubleArray(halfN)
        for (i in 0 until halfN) {
            re[i] = input[2 * i]
            im[i] = input[2 * i + 1]
        }

        // In-place FFT of size halfN
        fftInPlace(re, im, halfN)

        // Unpack to get real FFT of size N
        outReal[0] = re[0] + im[0]
        outImag[0] = 0.0
        outReal[halfN] = re[0] - im[0]
        outImag[halfN] = 0.0

        for (k in 1 until halfN) {
            val k2 = halfN - k
            val angle = -2.0 * PI * k / n
            val twRe = cos(angle)
            val twIm = sin(angle)

            val eRe = 0.5 * (re[k] + re[k2])
            val eIm = 0.5 * (im[k] - im[k2])
            val oRe = 0.5 * (im[k] + im[k2])
            val oIm = 0.5 * (re[k2] - re[k])

            val tRe = oRe * twRe - oIm * twIm
            val tIm = oRe * twIm + oIm * twRe

            outReal[k] = eRe + tRe
            outImag[k] = eIm + tIm
        }
    }

    private fun fftInPlace(re: DoubleArray, im: DoubleArray, n: Int) {
        // Bit-reversal permutation
        var j = 0
        for (i in 0 until n) {
            if (i < j) {
                var tmp = re[i]; re[i] = re[j]; re[j] = tmp
                tmp = im[i]; im[i] = im[j]; im[j] = tmp
            }
            var m = n / 2
            while (m >= 1 && j >= m) {
                j -= m
                m /= 2
            }
            j += m
        }

        // Cooley-Tukey butterfly
        var step = 1
        while (step < n) {
            val halfStep = step
            step *= 2
            val twiddleStep = fftSize / 2 / halfStep  // map to precomputed table
            for (k in 0 until halfStep) {
                val twIdx = (k * twiddleStep) % (fftSize / 2)
                val wRe = cosTable[twIdx]
                val wIm = sinTable[twIdx]
                var i = k
                while (i < n) {
                    val j2 = i + halfStep
                    val tRe = wRe * re[j2] - wIm * im[j2]
                    val tIm = wRe * im[j2] + wIm * re[j2]
                    re[j2] = re[i] - tRe
                    im[j2] = im[i] - tIm
                    re[i] += tRe
                    im[i] += tIm
                    i += step
                }
            }
        }
    }
}
