package com.alibaba.mnnllm.android.chat.agent

import kotlinx.coroutines.*
import kotlinx.coroutines.test.*
import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.*
import java.util.concurrent.atomic.AtomicBoolean

@OptIn(ExperimentalCoroutinesApi::class)
class AgentBlockingInferenceTest {
    private val request = AgentInferenceRequest(listOf(AgentMessage(AgentRole.USER, "hello")), false, false)

    @Test
    fun `streams history handles native failures overflow and invokes cancel hook`() = runTest {
        val disp = StandardTestDispatcher(testScheduler); val deltas = mutableListOf<String>()
        val gen = AgentBlockingInference(submit = { input, progress ->
            assertEquals(listOf("user" to "hello"), input.nativeHistory())
            assertFalse(progress("hel")); assertFalse(progress("lo")); progress(null)
            mapOf("success" to true, "decode_len" to 2)
        }, cancel = {}, dispatcher = disp).generate(request, deltas::add)
        assertEquals(listOf("hel", "lo"), deltas); assertEquals("hello", gen.text); assertEquals(2, gen.metrics["decode_len"])

        try {
            AgentBlockingInference({ _, _ -> mapOf("error" to true) }, {}, disp).generate(request) {}
            throw AssertionError("Native failure was ignored")
        } catch (_: IllegalStateException) {}
        try {
            AgentBlockingInference({ _, p -> assertTrue(p("x".repeat(AgentOutputParser.MAX_OUTPUT_LENGTH + 1))); mapOf("success" to true) }, {}, disp).generate(request) {}
            throw AssertionError("Output limit was ignored")
        } catch (_: IllegalArgumentException) {}

        val entered = CompletableDeferred<Unit>(); val stopped = AtomicBoolean(false); val latch = CountDownLatch(1); var delivered = false
        val cancellable = AgentBlockingInference(submit = { _, progress ->
            entered.complete(Unit); check(latch.await(5, TimeUnit.SECONDS))
            assertTrue(progress("Must not be delivered")); mapOf("success" to true)
        }, cancel = { stopped.set(true); latch.countDown() })
        val job = launch { cancellable.generate(request) { delivered = true } }
        entered.await(); job.cancel(); job.join()
        assertTrue(stopped.get()); assertFalse(delivered)
    }
}
