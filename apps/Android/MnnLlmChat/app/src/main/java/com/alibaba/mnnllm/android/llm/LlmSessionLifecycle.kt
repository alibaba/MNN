package com.alibaba.mnnllm.android.llm

internal class LlmSessionLifecycle {
    @Volatile
    var modelLoading = false
        private set

    @Volatile
    var generating = false
        private set

    private var releaseRequested = false

    @Synchronized
    fun beginLoading() {
        modelLoading = true
    }

    @Synchronized
    fun finishLoading(): Boolean {
        modelLoading = false
        return releaseRequested
    }

    @Synchronized
    fun beginGenerating() {
        generating = true
    }

    @Synchronized
    fun finishGenerating(): Boolean {
        generating = false
        return releaseRequested
    }

    @Synchronized
    fun requestRelease(): Boolean {
        releaseRequested = true
        return !modelLoading && !generating
    }

    @Synchronized
    fun releaseFinished() {
        releaseRequested = false
    }
}
