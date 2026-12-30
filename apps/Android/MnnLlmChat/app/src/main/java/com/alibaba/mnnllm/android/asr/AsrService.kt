// Created by ruoyi.sjd on 2025/3/12.
// Copyright (c) 2024 Alibaba Group Holding Limited All rights reserved.

package com.alibaba.mnnllm.android.asr

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler // Import Audio Effects for clean audio capture
import android.media.audiofx.NoiseSuppressor
import android.util.Log
import androidx.core.app.ActivityCompat
import com.alibaba.mnnllm.android.debug.DebugActivity
import com.alibaba.mnnllm.android.utils.DeviceUtils
import com.alibaba.mnnllm.android.utils.Permissions.REQUEST_RECORD_AUDIO_PERMISSION
import com.k2fsa.sherpa.mnn.OnlineCtcFstDecoderConfig
import com.k2fsa.sherpa.mnn.OnlineRecognizer
import com.k2fsa.sherpa.mnn.OnlineRecognizerConfig
import com.k2fsa.sherpa.mnn.getEndpointConfig
import com.k2fsa.sherpa.mnn.getFeatureConfig
import com.k2fsa.sherpa.mnn.setAsrModelDir
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import com.alibaba.mnnllm.android.utils.VoiceModelPathUtils
import com.k2fsa.sherpa.mnn.getModelConfigFromDirectory
import com.k2fsa.sherpa.mnn.getOnlineLMConfigFromDirectory

class AsrService(
    private val activity: Activity,
    private val modelDir: String? = null // Allow null to use dynamic path
) {

    private val permissions = arrayOf(Manifest.permission.RECORD_AUDIO)

    companion object {
        const val TAG = "AsrService"
        // Serialize libsherpa-mnn-jni calls so concurrent threads cannot race on MNN's global executor allocator.
        private val SHERPA_GLOBAL_LOCK = Any()
    }

    private val initComplete = CompletableDeferred<Boolean>()
    private var recognizer: OnlineRecognizer? = null
    private var audioRecord: AudioRecord? = null
    private var recordingThread: Thread? = null
    // Use VOICE_COMMUNICATION to enable hardware-level Acoustic Echo Cancellation (AEC)
    private val audioSource = MediaRecorder.AudioSource.VOICE_COMMUNICATION
    private val sampleRateInHz = 16000
    private val channelConfig = AudioFormat.CHANNEL_IN_MONO
    private val audioFormat = AudioFormat.ENCODING_PCM_16BIT
    private val isRecording = AtomicBoolean(false)
    @Volatile
    private var isLoaded = false
    
    // Callback for final result (Endpoint detected)
    var onRecognizeText: ((String) -> Unit)? = null
    // Callback triggered immediately when speech is detected (Partial result available)
    var onSpeechDetected: (() -> Unit)? = null

    private val acceptTimeNs = AtomicLong(0)
    private val decodeTimeNs = AtomicLong(0)
    private val chunkCount = AtomicLong(0)
    private val decodeCount = AtomicLong(0)

    private var utteranceProcTimeNs: Long = 0
    private var utteranceAudioTimeSec: Double = 0.0
    private var totalRtf: Double = 0.0
    private var utteranceCount: Int = 0

    suspend fun initRecognizer() {
        val actualModelDir = modelDir ?: VoiceModelPathUtils.getAsrModelPath(activity)
        setAsrModelDir(actualModelDir)
        Log.i(TAG, "Set ASR model directory: $actualModelDir (from ${if (modelDir != null) "parameter" else "VoiceModelPathUtils"})")
        
        //Use new config system, pass model directory directly
        Log.i(TAG, "Loading model configuration from: $actualModelDir")
        val config = getModelConfigFromDirectory(actualModelDir)?.let {
            OnlineRecognizerConfig(
                getFeatureConfig(sampleRateInHz, 80),
                it,
                getOnlineLMConfigFromDirectory(actualModelDir),
                OnlineCtcFstDecoderConfig("", 3000),
                getEndpointConfig(),
                true,
                "greedy_search",
                4,
                "",
                1.5f,
                "", ""
            )
        } ?: throw IllegalStateException("Invalid ASR model config in $actualModelDir")
        CoroutineScope(Dispatchers.IO).async {
            recognizer = synchronized(SHERPA_GLOBAL_LOCK) {
                OnlineRecognizer(null, config)
            }
        }.await()
        isLoaded = true
        initComplete.complete(true)
        Log.d(TAG, "initRecognizer done ")
    }

    private fun initMicrophone(): Boolean {
        if (ActivityCompat.checkSelfPermission(
                activity,
                Manifest.permission.RECORD_AUDIO
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(activity, permissions, REQUEST_RECORD_AUDIO_PERMISSION)
            return false
        }
        val numBytes = AudioRecord.getMinBufferSize(sampleRateInHz, channelConfig, audioFormat)
        Log.i(TAG, "buffer size in milliseconds: ${numBytes * 1000.0f / sampleRateInHz}")
        audioRecord = AudioRecord(audioSource, sampleRateInHz, channelConfig, audioFormat, numBytes * 2)
        
        // Initialize and enable Acoustic Echo Canceler (AEC) if supported by the device
        if (AcousticEchoCanceler.isAvailable()) {
            val echoCanceler = AcousticEchoCanceler.create(audioRecord!!.audioSessionId)
            echoCanceler.enabled = true
            Log.i(TAG, "AcousticEchoCanceler enabled")
        } else {
            Log.w(TAG, "AcousticEchoCanceler not available")
        }

        // Initialize and enable Noise Suppressor (NS) to reduce background noise
        if (NoiseSuppressor.isAvailable()) {
            val noiseSuppressor = NoiseSuppressor.create(audioRecord!!.audioSessionId)
            noiseSuppressor.enabled = true
            Log.i(TAG, "NoiseSuppressor enabled")
        } else {
             Log.w(TAG, "NoiseSuppressor not available")
        }
        
        return true
    }

    private val isMuted = AtomicBoolean(false) // Atomic flag to safely control mute state across threads

    // Set the mute state. If true, recorded audio will be silenced.
    fun setMuted(muted: Boolean) {
        isMuted.set(muted)
        Log.i(TAG, "Microphone muted: $muted")
    }

    private fun processSamples() {
        Log.i(TAG, "processing samples")
        val rec = recognizer ?: return
        val record = audioRecord ?: return
        val stream = synchronized(SHERPA_GLOBAL_LOCK) { rec.createStream("") }
        val interval = 0.1 // i.e., 100 ms
        val bufferSize = (interval * sampleRateInHz).toInt() // in samples
        val buffer = ShortArray(bufferSize)

        try {
            while (isRecording.get()) {
                val ret = try {
                    record.read(buffer, 0, buffer.size)
                } catch (e: IllegalStateException) {
                    Log.w(TAG, "AudioRecord read interrupted", e)
                    break
                }
                if (ret > 0) {
                    // If muted, replace the buffer content with zeros (silence) to prevent ASR from processing audio
                    if (isMuted.get()) {
                        buffer.fill(0)
                    }
                    chunkCount.incrementAndGet()
                    val samples = FloatArray(ret) { i -> buffer[i] / 32768.0f }
                    utteranceAudioTimeSec += ret.toDouble() / sampleRateInHz
                    val tStartProc = System.nanoTime()
                    val tAcceptStart = tStartProc
                    synchronized(SHERPA_GLOBAL_LOCK) {
                        stream.acceptWaveform(samples, sampleRateInHz)
                    }
                    val tAcceptEnd = System.nanoTime()
                    acceptTimeNs.addAndGet(tAcceptEnd - tAcceptStart)
                    while (synchronized(SHERPA_GLOBAL_LOCK) { rec.isReady(stream) }) {
                        val tDecodeStart = System.nanoTime()
                        synchronized(SHERPA_GLOBAL_LOCK) { rec.decode(stream) }
                        val tDecodeEnd = System.nanoTime()
                        decodeTimeNs.addAndGet(tDecodeEnd - tDecodeStart)
                        decodeCount.incrementAndGet()
                    }
                    val tEndProc = System.nanoTime()
                    utteranceProcTimeNs += (tEndProc - tStartProc)

                    val isEndpoint = synchronized(SHERPA_GLOBAL_LOCK) { rec.isEndpoint(stream) }
                    var text = synchronized(SHERPA_GLOBAL_LOCK) { rec.getResult(stream).text }
                    // Check if any speech is detected in the current stream to trigger early interruption
                    if (text.isNotBlank()) {
                        onSpeechDetected?.invoke()
                    }

                    if (isEndpoint && rec.config.modelConfig.paraformer.encoder.isNotEmpty()) {
                        val tailPaddings = FloatArray((0.8 * sampleRateInHz).toInt())
                        synchronized(SHERPA_GLOBAL_LOCK) {
                            stream.acceptWaveform(tailPaddings, sampleRateInHz)
                            while (rec.isReady(stream)) {
                                rec.decode(stream)
                            }
                            text = rec.getResult(stream).text
                        }
                    }

                    if (isEndpoint) {
                        val T_proc = utteranceProcTimeNs / 1_000_000_000.0
                        val T_audio = utteranceAudioTimeSec
                        val rtf = if (T_audio > 0) T_proc / T_audio else 0.0
                        totalRtf += rtf
                        utteranceCount += 1
                        synchronized(SHERPA_GLOBAL_LOCK) { rec.reset(stream) }
                        if (text.isNotEmpty()) {
                            onRecognizeText?.invoke(text)
                            Log.d(TAG, "recognize text: $text")
                        }
                        utteranceProcTimeNs = 0
                        utteranceAudioTimeSec = 0.0
                    }
                }
            }
        } finally {
            synchronized(SHERPA_GLOBAL_LOCK) {
                stream.release()
            }
        }
        val totalChunks = chunkCount.get().takeIf { it > 0 } ?: 1
        val totalDecodes = decodeCount.get().takeIf { it > 0 } ?: 1
        val avgAcceptMs = acceptTimeNs.get() / totalChunks / 1_000_000.0
        val avgDecodeMs = decodeTimeNs.get() / totalDecodes / 1_000_000.0
        Log.i(TAG, "Average acceptWaveform: ${"%.2f".format(avgAcceptMs)} ms over $totalChunks chunks")
        Log.i(TAG, "Average decode: ${"%.2f".format(avgDecodeMs)} ms over $totalDecodes calls")

        if (utteranceCount > 0) {
            val avgRtf = totalRtf / utteranceCount
            Log.i(TAG, "Average RTF over $utteranceCount utterances = ${"%.3f".format(avgRtf)}")
        }
        acceptTimeNs.set(0)
        decodeTimeNs.set(0)
        chunkCount.set(0)
        decodeCount.set(0)
        totalRtf = 0.0
        utteranceCount = 0
    }

    fun stopRecord() {
        Log.i(TAG, "stopRecord isRecording: ${isRecording.get()}")
        if (!isRecording.get()) {
            return
        }
        isRecording.set(false)
        val record = audioRecord
        val thread = recordingThread
        audioRecord = null
        recordingThread = null
        runCatching { record?.stop() }
        if (thread != null && Thread.currentThread() !== thread) {
            runCatching { thread.join(500) }
        }
        runCatching { record?.release() }
        Log.i(TAG, "Stopped recording")
    }

    fun startRecord() {
        if (isRecording.get()) {
            return
        }
        val ret = initMicrophone()
        if (!ret) {
            Log.e(TAG, "Failed to initialize microphone")
            return
        }
        audioRecord?.let {
            Log.i(TAG, "state: ${it.state}")
            it.startRecording()
            isRecording.set(true)
            recordingThread = Thread { this.processSamples() }
            recordingThread!!.start()
            Log.i(TAG, "Started recording")
        }
    }
}