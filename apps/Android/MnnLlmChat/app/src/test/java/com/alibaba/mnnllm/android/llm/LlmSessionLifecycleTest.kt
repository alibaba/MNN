package com.alibaba.mnnllm.android.llm

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LlmSessionLifecycleTest {

    @Test
    fun `release during loading is deferred until load finishes`() {
        val lifecycle = LlmSessionLifecycle()

        lifecycle.beginLoading()

        assertFalse(lifecycle.requestRelease())
        assertTrue(lifecycle.finishLoading())
    }

    @Test
    fun `failed load can still finish and release the session`() {
        val lifecycle = LlmSessionLifecycle()
        lifecycle.beginLoading()
        lifecycle.requestRelease()

        assertTrue(lifecycle.finishLoading())
        assertTrue(lifecycle.requestRelease())

        lifecycle.releaseFinished()
        assertTrue(lifecycle.requestRelease())
    }

    @Test
    fun `release during generation is deferred until generation finishes`() {
        val lifecycle = LlmSessionLifecycle()

        lifecycle.beginGenerating()

        assertFalse(lifecycle.requestRelease())
        assertTrue(lifecycle.finishGenerating())
    }
}
