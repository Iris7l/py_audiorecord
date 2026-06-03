package com.example.microaudiorecord

import android.Manifest
import android.R
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.*
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import org.tensorflow.lite.Interpreter
import java.io.BufferedWriter
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.text.SimpleDateFormat
import java.util.*
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit

class DetectionForegroundService : Service() {

    private val binder = LocalBinder()
    private val CHANNEL_ID = "DetectionServiceChannel_1001"
    private val NOTIFICATION_ID = 1001
    private val REQUEST_CODE = 1002

    // ====================== 音频参数 ======================
    private val AUDIO_FS = 16000
    private val STEP_SIZE_SEC = 0.1f
    private var THRESHOLD = 0.90f
    private val STEP_SIZE = (STEP_SIZE_SEC * AUDIO_FS).toInt()  // 1600

    private val MICRO_WINDOW_SIZE_MS = 32
    private val MICRO_WINDOW_STEP_MS = 10
    private val NUM_CHANNELS = 40
    private val PAD_SIZE = 32

    // ====================== 动态参数（由窗长决定，startDetection 时设置）======================
    private var bufferSizeMs = 500
    private var BUFFER_SIZE = bufferSizeMs * AUDIO_FS / 1000
    private var PADDED_BUFFER_SIZE = BUFFER_SIZE + PAD_SIZE
    private var NUM_FRAMES = (PADDED_BUFFER_SIZE - MICRO_WINDOW_SIZE_MS * AUDIO_FS / 1000) /
            (MICRO_WINDOW_STEP_MS * AUDIO_FS / 1000) + 1

    // ====================== 后处理参数 ======================
    private val PREHEAT_FRAME_COUNT = 2
    private var CONTINUOUS_FRAME_THRESHOLD = 3
    private val COOLDOWN_DURATION = 3000L

    // ====================== 成员变量 ======================
    private var audioRecord: AudioRecord? = null
    private var tfliteInterpreter: Interpreter? = null
    private val executor = ThreadPoolExecutor(1, 1, 0L, TimeUnit.MILLISECONDS, LinkedBlockingQueue())
    private val mainHandler = Handler(Looper.getMainLooper())
    private lateinit var vibrator: Vibrator

    @Volatile
    var isRecording: Boolean = false
        private set

    /**
     * 滑动窗口历史缓冲区（int16）。
     * 维护最近 BUFFER_SIZE (8000) 个采样点，每步追加 STEP_SIZE (1600) 新数据并移除最旧的。
     */
    private var slidingWindowBuffer = ShortArray(BUFFER_SIZE)

    /** HiFi4 对齐的梅尔谱提取器（纯 Kotlin） */
    private val melExtractor = HiFi4MelExtractor()

    @Volatile
    private var isInCooldown = false
    private var lastWakeTime: Long = 0
    private val cooldownHandler = Handler(Looper.getMainLooper())
    private val cooldownRunnable = object : Runnable {
        override fun run() {
            if (System.currentTimeMillis() - lastWakeTime >= COOLDOWN_DURATION) {
                isInCooldown = false
            } else {
                cooldownHandler.postDelayed(this, 200)
            }
        }
    }

    private var frameCounter: Int = 0

    @Volatile
    private var continuousProximityFrames = 0

    // WAV 录音
    private var wavOutputStream: FileOutputStream? = null
    private var currentRecordingFile: File? = null
    private var audioBytesWritten: Long = 0L

    // CSV 记录
    private var csvWriter: BufferedWriter? = null
    private var currentCsvFile: File? = null
    private var detectionStartTimeMs: Long = 0L

    var onDetectionResult: ((DetectionResult) -> Unit)? = null

    inner class LocalBinder : Binder() {
        fun getService(): DetectionForegroundService = this@DetectionForegroundService
    }

    // ====================== 生命周期 ======================

    override fun onCreate() {
        super.onCreate()
        vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            getSystemService(VibratorManager::class.java).defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            getSystemService(VIBRATOR_SERVICE) as Vibrator
        }
        initTFLiteModel("hifi_aligned_core_win500.tflite")
        createNotificationChannel()
    }

    override fun onBind(intent: Intent): IBinder = binder

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int = START_STICKY

    override fun onDestroy() {
        super.onDestroy()
        stopDetection()
        executor.shutdownNow()
        tfliteInterpreter?.close()
        tfliteInterpreter = null
        mainHandler.removeCallbacksAndMessages(null)
        cooldownHandler.removeCallbacksAndMessages(null)
    }

    // ====================== 初始化 ======================

    /**
     * 加载核心 CNN 模型（不含预处理）。
     * 输入：(1, NUM_FRAMES, NUM_CHANNELS) = (1, 48, 40) Float32
     * 输出：(1, 1) Float32（sigmoid）或 (1, 2) Float32（softmax）
     */
    private fun initTFLiteModel(modelName: String) {
        try {
            tfliteInterpreter?.close()
            val modelBuffer = loadModelFile(modelName)
            val options = Interpreter.Options().apply { setNumThreads(1) }
            tfliteInterpreter = Interpreter(modelBuffer, options)
            android.util.Log.d("PY_AUDIO", "Loaded model: $modelName")
        } catch (e: Exception) {
            android.util.Log.e("PY_AUDIO", "Failed to load model: $modelName", e)
            tfliteInterpreter = null
        }
    }

    private fun loadModelFile(modelName: String): ByteBuffer {
        val assetFileDescriptor = assets.openFd(modelName)
        val inputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val buffer = fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            assetFileDescriptor.startOffset,
            assetFileDescriptor.declaredLength
        ).order(ByteOrder.nativeOrder())
        inputStream.close()
        assetFileDescriptor.close()
        return buffer
    }

    // ====================== 通知 ======================

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "语音检测服务",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "后台持续检测语音活动，检测到近讲会振动提醒"
                setSound(null, null)
                enableVibration(false)
            }
            getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
        }
    }

    private fun getForegroundNotification(): Notification {
        val intent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_REORDER_TO_FRONT or Intent.FLAG_ACTIVITY_NEW_TASK
        }
        val pendingIntentFlags = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        } else {
            PendingIntent.FLAG_UPDATE_CURRENT
        }
        val pendingIntent = PendingIntent.getActivity(this, REQUEST_CODE, intent, pendingIntentFlags)
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("近讲检测中")
            .setContentText("后台持续运行，检测到近讲会振动提醒")
            .setSmallIcon(R.drawable.ic_notification_overlay)
            .setContentIntent(pendingIntent)
            .setOngoing(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .build()
    }

    // ====================== 检测控制 ======================

    fun startDetection(windowMs: Int = 500, threshold: Float = 0.90f, contFrames: Int = 3, modelName: String = "hifi_aligned_core_win500.tflite") {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            mainHandler.post { onDetectionResult?.invoke(DetectionResult(0f, false, false)) }
            return
        }

        // 动态设置窗长相关参数
        bufferSizeMs = windowMs
        BUFFER_SIZE = bufferSizeMs * AUDIO_FS / 1000
        PADDED_BUFFER_SIZE = BUFFER_SIZE + PAD_SIZE
        NUM_FRAMES = (PADDED_BUFFER_SIZE - MICRO_WINDOW_SIZE_MS * AUDIO_FS / 1000) /
                (MICRO_WINDOW_STEP_MS * AUDIO_FS / 1000) + 1
        slidingWindowBuffer = ShortArray(BUFFER_SIZE)
        THRESHOLD = threshold
        CONTINUOUS_FRAME_THRESHOLD = contFrames
        android.util.Log.d("PY_AUDIO", "Window: ${windowMs}ms, threshold=$THRESHOLD, contFrames=$CONTINUOUS_FRAME_THRESHOLD, buffer=$BUFFER_SIZE, frames=$NUM_FRAMES")

        // 加载对应模型
        initTFLiteModel(modelName)

        isRecording = true
        isInCooldown = false
        frameCounter = 0
        continuousProximityFrames = 0
        // 清空滑动窗口历史缓冲区
        slidingWindowBuffer.fill(0)

        startForeground(NOTIFICATION_ID, getForegroundNotification())

        val minBufferSize = AudioRecord.getMinBufferSize(
            AUDIO_FS,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        val bufferSize = if (minBufferSize > 0) minBufferSize * 2 else 16384

        audioRecord = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            AUDIO_FS,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufferSize
        )

        openWavRecorder()
        detectionStartTimeMs = System.currentTimeMillis()
        openCsvLogger()

        if (audioRecord?.state == AudioRecord.STATE_INITIALIZED) {
            audioRecord?.startRecording()
            // 查询系统音效链
            val effects = android.media.audiofx.AudioEffect.queryEffects()
            for (e in effects) {
                android.util.Log.d("AudioFX", "name=${e.name}, type=${e.type}, uuid=${e.uuid}, connectMode=${e.connectMode}")
            }
            // 检查当前session是否启用了NS
            val sessionId = audioRecord!!.audioSessionId
            android.util.Log.d("AudioFX", "sessionId=$sessionId")
            if (android.media.audiofx.NoiseSuppressor.isAvailable()) {
                val ns = android.media.audiofx.NoiseSuppressor.create(sessionId)
                android.util.Log.d("AudioFX", "NS instance=${ns != null}, enabled=${ns?.enabled}")
                ns?.release()
            } else {
                android.util.Log.d("AudioFX", "NoiseSuppressor not available")
            }
            executor.execute { processAudioStream() }
        } else {
            mainHandler.post {
                stopDetection()
                onDetectionResult?.invoke(DetectionResult(0f, false, false))
            }
        }
    }

    fun stopDetection() {
        if (!isRecording) return
        isRecording = false
        isInCooldown = false
        frameCounter = 0
        continuousProximityFrames = 0
        cooldownHandler.removeCallbacks(cooldownRunnable)
        vibrator.cancel()

        audioRecord?.let {
            if (it.recordingState == AudioRecord.RECORDSTATE_RECORDING) it.stop()
            it.release()
            audioRecord = null
        }

        closeWavRecorder()
        closeCsvLogger()
        stopForeground(STOP_FOREGROUND_REMOVE)
    }

    // ====================== 音频处理主循环 ======================

    private fun processAudioStream() {
        val byteBufferSize = STEP_SIZE * 2
        val audioBuffer = ByteArray(byteBufferSize)
        var lastInferenceTime = 0L

        try {
            while (isRecording && audioRecord != null) {
                val bytesRead = audioRecord?.read(audioBuffer, 0, byteBufferSize) ?: -1
                if (bytesRead > 0) {
                    // 写入 WAV 数据区
                    try {
                        wavOutputStream?.write(audioBuffer, 0, bytesRead)
                        audioBytesWritten += bytesRead
                    } catch (ioe: Exception) {
                        ioe.printStackTrace()
                    }

                    // 将 ByteArray 转为 ShortArray（int16 PCM）
                    val stepShortBuffer = convertBytesToShort(audioBuffer, bytesRead)

                    // 更新滑动窗口（每步都更新，保证数据连续）
                    System.arraycopy(
                        slidingWindowBuffer, STEP_SIZE,
                        slidingWindowBuffer, 0,
                        BUFFER_SIZE - STEP_SIZE
                    )
                    val copyLen = minOf(stepShortBuffer.size, STEP_SIZE)
                    System.arraycopy(stepShortBuffer, 0, slidingWindowBuffer, BUFFER_SIZE - STEP_SIZE, copyLen)

                    // 只在上次推理完成后才进行下一次推理（跳过中间帧）
                    val now = System.currentTimeMillis()
                    if (now - lastInferenceTime < 100) continue
                    lastInferenceTime = now

                    val result = runInference()

                    var isWakeUpTriggered = false
                    val isEffectiveFrame = frameCounter >= PREHEAT_FRAME_COUNT && !isInCooldown

                    if (isEffectiveFrame) {
                        if (result.isProximity) {
                            continuousProximityFrames++
                        } else {
                            continuousProximityFrames = 0
                        }
                        if (continuousProximityFrames >= CONTINUOUS_FRAME_THRESHOLD) {
                            triggerWakeUp()
                            continuousProximityFrames = 0
                            isWakeUpTriggered = true
                        }
                    } else {
                        continuousProximityFrames = 0
                    }

                    appendCsvEntry(result.probability, result.isProximity, isWakeUpTriggered)
                    mainHandler.post {
                        onDetectionResult?.invoke(
                            DetectionResult(result.probability, result.isProximity, isWakeUpTriggered)
                        )
                    }
                }
            }
        } catch (e: InterruptedException) {
            Thread.currentThread().interrupt()
        } catch (e: Exception) {
            e.printStackTrace()
            mainHandler.post { stopDetection() }
        }
    }

    // ====================== 字节转换 ======================

    private fun convertBytesToShort(audioData: ByteArray, length: Int): ShortArray {
        val shortCount = length / 2
        val result = ShortArray(shortCount)
        ByteBuffer.wrap(audioData, 0, length)
            .order(ByteOrder.LITTLE_ENDIAN)
            .asShortBuffer()
            .get(result)
        return result
    }

    // ====================== 特征提取 + TFLite 推理 ======================

    /**
     * 完整的推理流程：
     *   1. 将新的 STEP_SIZE(1600) 个采样点追加到滑动窗口末尾，移除最旧的部分。
     *   2. 在窗口末尾补零 PAD_SIZE 点。
     *   3. 通过 HiFi4MelExtractor 提取梅尔谱。
     *   4. 将 (NUM_FRAMES × NUM_CHANNELS) 的梅尔谱 reshape 为 (1, NUM_FRAMES, NUM_CHANNELS)。
     *   5. 送入核心 CNN 模型推理，得到概率值。
     */
    private fun runInference(): DetectionResult {
        val interpreter = tfliteInterpreter ?: run {
            android.util.Log.e("PY_AUDIO", "tfliteInterpreter is null")
            return DetectionResult(0f, false, false)
        }

        try {
            // ---- Step 1：补零，构造 8080 点的输入 ----
            val paddedBuffer = ShortArray(PADDED_BUFFER_SIZE)
            System.arraycopy(slidingWindowBuffer, 0, paddedBuffer, 0, BUFFER_SIZE)

            // ---- Step 2：Kotlin 提取梅尔谱 ----
            val t0 = System.currentTimeMillis()
            val melFlat = melExtractor.extract(paddedBuffer)
            val t1 = System.currentTimeMillis()
            android.util.Log.d("PY_AUDIO", "Kotlin mel: ${melFlat.size} values, ${t1-t0}ms")

            // 验证返回长度是否合法（容错处理）
            val expectedSize = NUM_FRAMES * NUM_CHANNELS
            if (melFlat.size < expectedSize) {
                frameCounter++
                return DetectionResult(0f, false, false)
            }

            // ---- Step 4：Reshape 为 (1, NUM_FRAMES, NUM_CHANNELS) ----
            // TFLite 需要直接传 Array<Array<FloatArray>>
            val melInput = Array(1) { Array(NUM_FRAMES) { frame ->
                FloatArray(NUM_CHANNELS) { channel ->
                    melFlat[frame * NUM_CHANNELS + channel]
                }
            }}

            // ---- Step 5：模型推理 ----
            // 根据模型输出格式（sigmoid: [1,1] 或 softmax: [1,2]）选择合适的输出 buffer
            val outputTensorShape = interpreter.getOutputTensor(0).shape()
            val outputSize = outputTensorShape.fold(1) { acc, i -> acc * i }

            val outputBuffer = Array(1) { FloatArray(outputSize) }
            interpreter.run(melInput, outputBuffer)
            android.util.Log.d("PY_AUDIO", "TFLite output: ${outputBuffer[0].toList()}")

            // 提取正类概率
            val prob = when {
                outputSize == 1 -> outputBuffer[0][0]          // sigmoid 输出
                outputSize >= 2 -> outputBuffer[0][1]          // softmax 输出，取正类（索引 1）
                else -> 0f
            }

            // 预热帧强制输出 0，避免冷启动时的误触发
            val finalProb = if (frameCounter < PREHEAT_FRAME_COUNT) 0f else prob
            val isProximity = finalProb > THRESHOLD
            frameCounter++

            return DetectionResult(finalProb, isProximity, false)

        } catch (e: Exception) {
            android.util.Log.e("PY_AUDIO", "runInference error: ${e.message}", e)
            return DetectionResult(0f, false, false)
        }
    }

    // ====================== 唤醒触发 ======================

    private fun triggerWakeUp() {
        isInCooldown = true
        lastWakeTime = System.currentTimeMillis()

        // 震动已关闭
        // if (vibrator.hasVibrator()) { ... }

        cooldownHandler.removeCallbacks(cooldownRunnable)
        cooldownRunnable.run()
    }

    // ====================== WAV 录音 ======================

    private fun openWavRecorder() {
        try {
            closeWavRecorder()
            val dir = getExternalFilesDir(Environment.DIRECTORY_MUSIC) ?: filesDir
            if (!dir.exists()) dir.mkdirs()
            val time = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.getDefault()).format(Date())
            val file = File(dir, "recording_${time}.wav")
            currentRecordingFile = file
            wavOutputStream = FileOutputStream(file, false)
            wavOutputStream?.write(ByteArray(44))  // 占位 WAV 头，停止时回写
            audioBytesWritten = 0L
        } catch (e: Exception) {
            e.printStackTrace()
            wavOutputStream = null
            currentRecordingFile = null
            audioBytesWritten = 0L
        }
    }

    private fun closeWavRecorder() {
        try { wavOutputStream?.flush() } catch (_: Exception) {}
        try { wavOutputStream?.fd?.sync() } catch (_: Exception) {}
        try { wavOutputStream?.close() } catch (_: Exception) {}
        wavOutputStream = null

        try {
            val file = currentRecordingFile
            if (file != null && file.exists() && audioBytesWritten > 0) {
                val raf = RandomAccessFile(file, "rw")
                writeWavHeader(
                    raf = raf,
                    totalAudioLen = audioBytesWritten,
                    sampleRate = AUDIO_FS,
                    channels = 1,
                    bitsPerSample = 16
                )
                raf.close()
            }
        } catch (e: Exception) {
            e.printStackTrace()
        } finally {
            audioBytesWritten = 0L
            currentRecordingFile = null
        }
    }

    private fun writeWavHeader(
        raf: RandomAccessFile,
        totalAudioLen: Long,
        sampleRate: Int,
        channels: Int,
        bitsPerSample: Int
    ) {
        val totalDataLen = totalAudioLen + 36
        val byteRate = sampleRate * channels * bitsPerSample / 8
        val blockAlign = channels * bitsPerSample / 8
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)

        header.put("RIFF".toByteArray(Charsets.US_ASCII))
        header.putInt(totalDataLen.toInt())
        header.put("WAVE".toByteArray(Charsets.US_ASCII))
        header.put("fmt ".toByteArray(Charsets.US_ASCII))
        header.putInt(16)
        header.putShort(1)
        header.putShort(channels.toShort())
        header.putInt(sampleRate)
        header.putInt(byteRate)
        header.putShort(blockAlign.toShort())
        header.putShort(bitsPerSample.toShort())
        header.put("data".toByteArray(Charsets.US_ASCII))
        header.putInt(totalAudioLen.toInt())

        raf.seek(0)
        raf.write(header.array(), 0, 44)
    }

    // ====================== CSV 日志 ======================

    private fun openCsvLogger() {
        try {
            closeCsvLogger()
            val dir = getExternalFilesDir(Environment.DIRECTORY_MUSIC) ?: filesDir
            val wavFile = currentRecordingFile
            val csvName = if (wavFile != null) {
                val base = wavFile.name
                if (base.endsWith(".wav", ignoreCase = true))
                    base.substring(0, base.length - 4) + ".csv"
                else "$base.csv"
            } else {
                "recording_${SimpleDateFormat("yyyyMMdd_HHmmss", Locale.getDefault()).format(Date())}.csv"
            }
            val csvFile = File(wavFile?.parentFile ?: dir, csvName)
            currentCsvFile = csvFile
            csvWriter = BufferedWriter(
                OutputStreamWriter(FileOutputStream(csvFile, false), Charsets.UTF_8)
            )
            csvWriter?.write("elapsed_ms,probability,isProximity,wakeTriggered\n")
            csvWriter?.flush()
        } catch (e: Exception) {
            e.printStackTrace()
            csvWriter = null
            currentCsvFile = null
        }
    }

    private fun closeCsvLogger() {
        try { csvWriter?.flush() } catch (_: Exception) {}
        try { csvWriter?.close() } catch (_: Exception) {}
        csvWriter = null
        currentCsvFile = null
    }

    private fun appendCsvEntry(prob: Float, isProximity: Boolean, wakeTriggered: Boolean) {
        try {
            val elapsed = System.currentTimeMillis() - detectionStartTimeMs
            csvWriter?.write("$elapsed,$prob,$isProximity,$wakeTriggered\n")
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }

    // ====================== 公开工具方法 ======================

    fun getLastCsvFilePath(): String? = currentCsvFile?.absolutePath
    fun getLastRecordingFilePath(): String? = currentRecordingFile?.absolutePath

    // ====================== 数据类 ======================

    data class DetectionResult(
        val probability: Float,
        val isProximity: Boolean,
        val isWakeUpTriggered: Boolean
    )
}
