package com.example.microaudiorecord
import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.os.*
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import java.util.Locale
class MainActivity : AppCompatActivity() {
    private lateinit var tvProbability: TextView
    private lateinit var tvResult: TextView
    private lateinit var tvCooldown: TextView
    private lateinit var btnControl: Button
    private lateinit var spinnerWinLen: Spinner
    private lateinit var spinnerThreshold: Spinner
    private lateinit var spinnerContFrames: Spinner
    data class WinOption(val label: String, val windowMs: Int, val modelName: String)
    private val windowOptions = listOf(
        WinOption("100ms", 100, "hifi_aligned_core_win100.tflite"),
        WinOption("200ms", 200, "hifi_aligned_core_win200.tflite"),
        WinOption("300ms", 300, "hifi_aligned_core_win300.tflite"),
        WinOption("400ms", 400, "hifi_aligned_core_win400.tflite"),
        WinOption("500ms", 500, "hifi_aligned_core_win500.tflite"),
        WinOption("continuous", 500, "hifi_aligned_core_win500_continuous.tflite"),
        WinOption("aug_mix", 500, "hifi_aligned_core_win500_aug_mix.tflite"),
        WinOption("0pad", 500, "hifi_aligned_core_win500_0pad_right.tflite"),
        WinOption("peaknorm", 500, "hifi_aligned_core_win500_0pad_peaknorm.tflite"),
        WinOption("gain_aug", 500, "hifi_aligned_core_win_0pad_gain_aug.tflite"),
    )

    private val thresholdOptions = listOf(0.50f, 0.60f, 0.70f, 0.80f, 0.85f, 0.90f, 0.95f)
    private val contFrameOptions = listOf(2, 3, 4, 5)
    private var detectionService: DetectionForegroundService? = null
    private var isServiceBound = false
    private var isInCooldown = false
    private var lastWakeTime: Long = 0
    private val COOLDOWN_DURATION = 3000L
    private val requestPermissionsLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { permissions ->
        val recordAudioGranted = permissions[Manifest.permission.RECORD_AUDIO] ?: false
        val postNotificationGranted = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            permissions[Manifest.permission.POST_NOTIFICATIONS] ?: false
        } else {
            true
        }
        if (recordAudioGranted && postNotificationGranted) {
            btnControl.isEnabled = true
        } else {
            val missingPerms = mutableListOf<String>()
            if (!recordAudioGranted) missingPerms.add("麦克风")
            if (!postNotificationGranted) missingPerms.add("通知")
            btnControl.isEnabled = false
            showErrorDialog("应用需要${missingPerms.joinToString()}权限才能正常运行")
        }
    }
    private val serviceConnection = object : ServiceConnection {
        override fun onServiceConnected(className: ComponentName, service: IBinder) {
            val binder = service as DetectionForegroundService.LocalBinder
            detectionService = binder.getService()
            isServiceBound = true
            detectionService?.onDetectionResult = { result ->
                runOnUiThread { updateUI(result) }
            }
            if (detectionService?.isRecording == true) {
                btnControl.text = "停止"
            }
        }
        override fun onServiceDisconnected(arg0: ComponentName) {
            isServiceBound = false
            detectionService?.onDetectionResult = null
            detectionService = null
            btnControl.text = "开始"
        }
        override fun onBindingDied(name: ComponentName) {
            onServiceDisconnected(name)
        }
    }
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        initViews()
        bindServiceSafely()
        checkPermissions()
    }
    private fun bindServiceSafely() {
        if (!isServiceBound) {
            Intent(this, DetectionForegroundService::class.java).also { intent ->
                bindService(intent, serviceConnection, Context.BIND_AUTO_CREATE)
            }
        }
    }
    private fun initViews() {
        tvProbability = findViewById(R.id.tvProbability)
        tvResult = findViewById(R.id.tvResult)
        tvCooldown = findViewById(R.id.tvCooldown)
        btnControl = findViewById(R.id.btnControl)
        spinnerWinLen = findViewById(R.id.spinnerWinLen)
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item,
            windowOptions.map { it.label })
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        spinnerWinLen.adapter = adapter
        spinnerWinLen.setSelection(windowOptions.indexOfFirst { it.windowMs == 500 && it.label == "500ms" })

        spinnerThreshold = findViewById(R.id.spinnerThreshold)
        val threshAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_item,
            thresholdOptions.map { "阈值 $it" })
        threshAdapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        spinnerThreshold.adapter = threshAdapter
        spinnerThreshold.setSelection(thresholdOptions.indexOf(0.90f))  // 默认0.90

        spinnerContFrames = findViewById(R.id.spinnerContFrames)
        val cfAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_item,
            contFrameOptions.map { "连续${it}帧" })
        cfAdapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        spinnerContFrames.adapter = cfAdapter
        spinnerContFrames.setSelection(contFrameOptions.indexOf(3))  // 默认3

        btnControl.setOnClickListener {
            if (detectionService?.isRecording == true) {
                stopDetection()
            } else {
                startDetection()
            }
        }
        tvProbability.text = "0.0000"
        tvResult.text = "等待"
        tvCooldown.text = "0秒"
        btnControl.isEnabled = false



    }
    private fun checkPermissions() {
        val permissions = mutableListOf(Manifest.permission.RECORD_AUDIO)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            permissions.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        val deniedPermissions = permissions.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (deniedPermissions.isEmpty()) {
            btnControl.isEnabled = true
        } else {
            requestPermissionsLauncher.launch(deniedPermissions.toTypedArray())
        }
    }
    private fun startDetection() {
        if (!isServiceBound) {
            showErrorDialog("服务未连接，请重启应用")
            bindServiceSafely()
            return
        }
        val selected = windowOptions[spinnerWinLen.selectedItemPosition]
        val selectedThreshold = thresholdOptions[spinnerThreshold.selectedItemPosition]
        val selectedContFrames = contFrameOptions[spinnerContFrames.selectedItemPosition]
        detectionService?.startDetection(selected.windowMs, selectedThreshold, selectedContFrames, selected.modelName)
        btnControl.text = "停止"
        spinnerWinLen.isEnabled = false
        spinnerThreshold.isEnabled = false
        spinnerContFrames.isEnabled = false
    }
    private fun stopDetection() {
        detectionService?.stopDetection()
        btnControl.text = "开始"
        spinnerWinLen.isEnabled = true
        spinnerThreshold.isEnabled = true
        spinnerContFrames.isEnabled = true
        tvResult.text = "等待"
        tvResult.setTextColor(ContextCompat.getColor(this, android.R.color.holo_green_dark))
        isInCooldown = false
        tvCooldown.text = "0秒"
        tvCooldown.setTextColor(ContextCompat.getColor(this, android.R.color.darker_gray))
        // 新增：提示保存路径（WAV）
        val wavPath = detectionService?.getLastRecordingFilePath()
        if (!wavPath.isNullOrEmpty()) {
            Toast.makeText(this, "录音已保存：$wavPath", Toast.LENGTH_LONG).show()
        }
        // 新增：提示保存路径（CSV）
        val csvPath = detectionService?.getLastCsvFilePath()
        if (!csvPath.isNullOrEmpty()) {
            Toast.makeText(this, "概率已保存：$csvPath", Toast.LENGTH_LONG).show()
        }
    }
    private fun updateUI(result: DetectionForegroundService.DetectionResult) {
        tvProbability.text = String.format(Locale.getDefault(), "%.4f", result.probability)
        if (result.isWakeUpTriggered && !isInCooldown) {
            isInCooldown = true
            lastWakeTime = System.currentTimeMillis()
            tvResult.text = "近讲 ✓"
            tvResult.setTextColor(ContextCompat.getColor(this, android.R.color.holo_green_dark))
            Toast.makeText(this, "检测到近讲！", Toast.LENGTH_SHORT).show()
        } else if (isInCooldown && System.currentTimeMillis() - lastWakeTime >= COOLDOWN_DURATION) {
            isInCooldown = false
            tvResult.text = "非近讲 ✗"
            tvResult.setTextColor(ContextCompat.getColor(this, android.R.color.holo_red_dark))
        }
        updateCooldownDisplay()
        if (isInCooldown) {
            tvResult.text = "近讲 ✓"
            tvResult.setTextColor(ContextCompat.getColor(this, android.R.color.holo_green_dark))
        }
    }
    private fun updateCooldownDisplay() {
        if (isInCooldown) {
            val elapsed = System.currentTimeMillis() - lastWakeTime
            val remaining = COOLDOWN_DURATION - elapsed
            val seconds = if (remaining > 0) (remaining / 1000).toInt() + 1 else 0
            tvCooldown.text = "${seconds}秒"
            tvCooldown.setTextColor(
                when {
                    seconds >= 4 -> ContextCompat.getColor(this, android.R.color.holo_red_dark)
                    seconds >= 2 -> ContextCompat.getColor(this, android.R.color.holo_orange_dark)
                    else -> ContextCompat.getColor(this, android.R.color.holo_green_dark)
                }
            )
        } else {
            tvCooldown.text = "0秒"
            tvCooldown.setTextColor(ContextCompat.getColor(this, android.R.color.darker_gray))
        }
    }
    private fun showErrorDialog(message: String) {
        AlertDialog.Builder(this)
            .setTitle("提示")
            .setMessage(message)
            .setPositiveButton("确定") { dialog, _ -> dialog.dismiss() }
            .create()
            .show()
    }






    private fun verifyMelFeatures() {
        Thread {
            try {
                val inputStream = assets.open("test_pcm_8080.raw")
                val byteArray = inputStream.readBytes()
                inputStream.close()

                val shortCount = byteArray.size / 2
                val pcmShort = ShortArray(shortCount)
                java.nio.ByteBuffer.wrap(byteArray)
                    .order(java.nio.ByteOrder.LITTLE_ENDIAN)
                    .asShortBuffer()
                    .get(pcmShort)

                android.util.Log.d("MEL_VERIFY", "PCM 长度: ${pcmShort.size}")
                android.util.Log.d("MEL_VERIFY", "PCM 前10个值: ${pcmShort.take(10)}")

                val extractor = HiFi4MelExtractor()
                val melFlat = extractor.extract(pcmShort)

                val numChannels = 40
                val numFrames = melFlat.size / numChannels
                android.util.Log.d("MEL_VERIFY", "melFlat 总长度: ${melFlat.size}, 帧数: $numFrames")

                for (i in 0 until minOf(5, numFrames)) {
                    val frameStart = i * numChannels
                    val frameData = melFlat.slice(frameStart until frameStart + numChannels)
                    android.util.Log.d("MEL_VERIFY", "第${i}帧: $frameData")
                }

                runOnUiThread {
                    Toast.makeText(this, "验证完成，请查看 Logcat（标签: MEL_VERIFY）", Toast.LENGTH_LONG).show()
                }
            } catch (e: Exception) {
                android.util.Log.e("MEL_VERIFY", "验证出错", e)
                runOnUiThread {
                    Toast.makeText(this, "验证出错: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }.start()
    }







    override fun onDestroy() {
        super.onDestroy()
        if (isServiceBound) {
            detectionService?.onDetectionResult = null
            unbindService(serviceConnection)
            isServiceBound = false
        }
    }
    override fun onResume() {
        super.onResume()
        if (!isServiceBound) {
            bindServiceSafely()
        }
    }
}
