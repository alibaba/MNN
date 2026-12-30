package com.taobao.meta.avatar.tts

import android.os.Looper
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.launch

class TtsService {
    private val lock = Any()
    private var ttsServiceNative: Long = 0
    @Volatile
    private var isLoaded = false
    private var initDeferred: Deferred<Boolean>? = null
    private var currentLanguage: String = DEFAULT_LANGUAGE

    init {
        ttsServiceNative = nativeCreateTTS(currentLanguage)
    }

    fun destroy() {
        val ptr = synchronized(lock) {
            isLoaded = false
            initDeferred = null
            val current = ttsServiceNative
            ttsServiceNative = 0L
            current
        }
        if (ptr != 0L) {
            if (Looper.myLooper() == Looper.getMainLooper()) {
                CoroutineScope(Dispatchers.IO).launch {
                    nativeDestroy(ptr)
                }
            } else {
                nativeDestroy(ptr)
            }
        }
    }

    suspend fun init(modelDir: String): Boolean {
        if (isLoaded) return true
        val deferred = synchronized(lock) {
            if (isLoaded) return true
            if (ttsServiceNative == 0L) {
                ttsServiceNative = nativeCreateTTS(currentLanguage)
            }
            initDeferred ?: CoroutineScope(Dispatchers.IO).async {
                val ptr = synchronized(lock) { ttsServiceNative }
                if (ptr == 0L) {
                    false
                } else {
                    nativeLoadResourcesFromFile(ptr, modelDir, "", "")
                }
            }.also { initDeferred = it }
        }
        val result = deferred.await()
        synchronized(lock) {
            if (result && ttsServiceNative != 0L) {
                isLoaded = true
            } else {
                isLoaded = false
                if (initDeferred === deferred) {
                    initDeferred = null
                }
            }
        }
        return result
    }

    suspend fun waitForInitComplete(): Boolean {
        if (isLoaded) return true
        val deferred = synchronized(lock) { initDeferred }
        return deferred?.await() ?: isLoaded
    }

    fun setCurrentIndex(index: Int) {
        synchronized(lock) {
            if (ttsServiceNative != 0L) {
                nativeSetCurrentIndex(ttsServiceNative, index)
            }
        }
    }

    fun process(text: String, id: Int): ShortArray {
        val ptr = synchronized(lock) {
            if (!isLoaded) {
                0L
            } else {
                ttsServiceNative
            }
        }
        if (ptr == 0L) {
            return ShortArray(0)
        }
        // Native side serializes execution under its mutex so destroy() is never blocked by lock.
        return nativeProcess(ptr, text, id)
    }

    fun setSpeakerId(speakerId: String) {
        synchronized(lock) {
            if (ttsServiceNative != 0L) {
                nativeSetSpeakerId(ttsServiceNative, speakerId)
            }
        }
    }

    fun setLanguage(language: String) {
        synchronized(lock) {
            if (currentLanguage != language) {
                currentLanguage = language
                isLoaded = false
                initDeferred = null
                if (ttsServiceNative != 0L) {
                    nativeDestroy(ttsServiceNative)
                    ttsServiceNative = 0
                }
                ttsServiceNative = nativeCreateTTS(language)
            }
        }
    }

    // Native methods
    private external fun nativeSetCurrentIndex(ttsServiceNative: Long, index: Int)
    private external fun nativeCreateTTS(language:String): Long
    private external fun nativeDestroy(nativePtr: Long)
    private external fun nativeLoadResourcesFromFile(nativePtr: Long,
                                                   resourceDir: String,
                                                   modelName:String,
                                                   mmapDir:String): Boolean
    private external fun nativeSetSpeakerId(nativePtr: Long, speakerId: String)
    private external fun nativeProcess(nativePtr: Long, text: String, id: Int): ShortArray

    companion object {
        private const val TAG = "TtsService"
        private const val LIBRARY_NAME = "mnn_tts"
        private const val DEFAULT_LANGUAGE = "en"
        
        init {
            System.loadLibrary(LIBRARY_NAME)
            Log.d(TAG, "mnn_tts native library loaded successfully")
        }
    }
}