package com.alibaba.mnnllm.android.chat.agent

import kotlinx.coroutines.*
import kotlinx.coroutines.test.*
import org.junit.Assert.*
import org.junit.Test
import java.util.Collections
import java.util.concurrent.*
import java.util.concurrent.atomic.AtomicBoolean

@OptIn(ExperimentalCoroutinesApi::class)
class LlmSessionAgentInferenceTest {
    private data class Settings(val tokens: Int, val audio: Boolean, val thinking: Boolean)

    private class FakeSession : AgentSessionAccess {
        val original = Settings(256, true, true); var settings = original
        val events: MutableList<String> = Collections.synchronizedList(mutableListOf())
        var restorations = 0; var throwOnConfigure = false; var onCancel: () -> Unit = {}
        var onSubmit: (AgentInferenceRequest, (String?) -> Boolean) -> Map<String, Any> = { _, p -> assertFalse(p("6")); mapOf("success" to true) }

        override fun captureConfiguration(): AgentPassConfiguration {
            events.add("capture"); val before = settings
            return object : AgentPassConfiguration {
                override fun configure(request: AgentInferenceRequest) {
                    events.add("configure"); settings = Settings(request.outputTokenLimit, false, request.allowThinking)
                    if (throwOnConfigure) throw IllegalArgumentException("Invalid configuration")
                }
                override fun restore() { restorations++; events.add("restore"); settings = before }
            }
        }
        override fun submit(request: AgentInferenceRequest, onChunk: (String?) -> Boolean): Map<String, Any> {
            events.add("submit_start"); assertEquals(Settings(request.outputTokenLimit, false, request.allowThinking), settings)
            return try { onSubmit(request, onChunk) } finally { events.add("submit_end") }
        }
        override fun cancel() { events.add("cancel"); onCancel() }
    }

    private val request = AgentInferenceRequest(listOf(AgentMessage(AgentRole.USER, "2*3")), true, false, 32)

    @Test
    fun `configures restores handles failures cancellation and caller preparation`() = runTest {
        val d = StandardTestDispatcher(testScheduler)
        val ok = FakeSession()
        assertEquals("6", LlmSessionAgentInference(ok, dispatcher = d).generate(request) {}.text)
        assertEquals(ok.original, ok.settings); assertEquals(listOf("capture", "configure", "submit_start", "submit_end", "restore"), ok.events.toList())

        val cfgFail = FakeSession().also { it.throwOnConfigure = true }
        try { LlmSessionAgentInference(cfgFail, dispatcher = d).generate(request) {}; fail() } catch (_: IllegalArgumentException) {}
        assertEquals(cfgFail.original, cfgFail.settings); assertEquals(listOf("capture", "configure", "restore"), cfgFail.events.toList())

        listOf(true, false).forEach { thr ->
            val s = FakeSession().also { it.onSubmit = { _, _ -> if (thr) throw IllegalStateException("fail") else mapOf("error" to true) } }
            try { LlmSessionAgentInference(s, dispatcher = d).generate(request) {}; fail() } catch (_: IllegalStateException) {}
            assertEquals(s.original, s.settings); assertEquals(1, s.restorations); assertTrue(s.events.indexOf("restore") > s.events.indexOf("submit_end"))
        }

        val s = FakeSession(); val entered = CompletableDeferred<Unit>(); val latch = CountDownLatch(1); val running = AtomicBoolean(false); var shown = false
        s.onCancel = { latch.countDown() }
        s.onSubmit = { _, p -> running.set(true); entered.complete(Unit); try { check(latch.await(5, TimeUnit.SECONDS)); assertTrue(p("Must not show")); mapOf("success" to true) } finally { running.set(false) } }
        val job = launch { LlmSessionAgentInference(s).generate(request) { shown = true } }
        entered.await(); job.cancel(); job.join()
        assertTrue(job.isCancelled && !running.get() && !shown && s.events.indexOf("restore") > s.events.indexOf("submit_end")); assertEquals(s.original, s.settings)

        val caller = FakeSession(); val snap = caller.captureConfiguration()
        try {
            assertEquals("6", LlmSessionAgentInference(caller, preparePass = { snap.configure(it) }, dispatcher = d).generate(request) {}.text)
            assertEquals(0, caller.restorations); assertEquals(Settings(32, false, false), caller.settings)
        } finally { snap.restore() }
        assertEquals(1, caller.restorations)

        val prep = FakeSession(); val pSnap = prep.captureConfiguration(); val pEnt = CompletableDeferred<Unit>(); val pLatch = CountDownLatch(1)
        prep.onCancel = { pLatch.countDown() }
        val pJob = launch { LlmSessionAgentInference(prep, preparePass = { pSnap.configure(it); pEnt.complete(Unit); check(pLatch.await(5, TimeUnit.SECONDS)) }).generate(request) {} }
        try { pEnt.await(); pJob.cancel(); pJob.join(); assertFalse("submit_start" in prep.events) } finally { pSnap.restore() }
        assertEquals(prep.original, prep.settings)
    }
}
