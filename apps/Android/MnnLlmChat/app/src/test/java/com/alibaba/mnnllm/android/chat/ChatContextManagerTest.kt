package com.alibaba.mnnllm.android.chat

import com.alibaba.mnnllm.android.chat.chatlist.ChatViewHolders
import com.alibaba.mnnllm.android.chat.model.*
import com.alibaba.mnnllm.android.llm.*
import com.alibaba.mnnllm.android.modelsettings.ModelConfig
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.*
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

@RunWith(RobolectricTestRunner::class)
class ChatContextManagerTest {
    private class FakeStore(var stored: StoredContextSummary? = null, var userIds: List<Long> = emptyList()) : ContextSummaryStore {
        var cleared = false
        override fun load(sessionId: String) = stored
        override fun save(sessionId: String, summary: String, anchorId: Long) { stored = StoredContextSummary(summary, anchorId) }
        override fun clear(sessionId: String) { stored = null; cleared = true }
        override fun userMessageIds(sessionId: String) = userIds
    }

    private class FakeSession(var compression: ContextCompression = ContextCompression(false, "", 0), var throwOnCompress: Boolean = false) : ContextAwareSession {
        override var contextSummary: String? = null; override var contextAnchorId: Long = -1L; var compressCalls = 0
        override fun checkContext(prompt: String) = ContextCheck.NONE
        override fun compressContext() = (++compressCalls).let { if (throwOnCompress) throw IllegalStateException("boom") else compression }
        override fun countContextTokens() = 321; override fun contextLimits() = ContextLimits(4096, 32768); override fun cancelContextWork() {}
    }

    private val compressCheck = ContextCheck(3800, 3072, 4096, ContextAction.COMPRESS)
    private fun item(type: Int, dbId: Long) = ChatDataItem(null, type, "t$dbId").also { it.dbId = dbId }

    @Test
    fun anchorRestoreApplyAndCompressionLifecycle() {
        val ids = listOf(10L, 12L, 14L, 16L, 18L)
        assertEquals(14L, ChatContextManager.anchorFor(ids, 2, 18L)); assertEquals(16L, ChatContextManager.anchorFor(ids, 1, 18L))
        assertEquals(10L, ChatContextManager.anchorFor(ids, 4, 18L)); assertNull(ChatContextManager.anchorFor(ids, 5, 18L))
        assertEquals(18L, ChatContextManager.anchorFor(ids, 0, 18L)); assertNull(ChatContextManager.anchorFor(ids, 0, -1L))
        assertNull(ChatContextManager.anchorFor(ids, -1, 18L)); assertNull(ChatContextManager.anchorFor(emptyList(), 1))
        assertEquals(16L, ChatContextManager.anchorFor(listOf(10L, 12L, 14L, 16L), 1, -1L))

        val store = FakeStore(StoredContextSummary("S", 3L))
        val hist = listOf(item(ChatViewHolders.USER, 1), item(ChatViewHolders.ASSISTANT, 2), item(ChatViewHolders.USER, 3))
        val mgr = ChatContextManager(store)
        assertNull(mgr.restore(null, hist)); assertNull(mgr.restore("s", emptyList())); assertFalse(store.cleared)
        assertEquals(StoredContextSummary("S", 3L), mgr.restore("s", hist))
        val stale = FakeStore(StoredContextSummary("S", 99L))
        assertNull(ChatContextManager(stale).restore("s", listOf(item(ChatViewHolders.USER, 1)))); assertTrue(stale.cleared)
        val s = FakeSession(); mgr.apply(s, StoredContextSummary("S", 7L)); assertEquals("S", s.contextSummary); assertEquals(7L, s.contextAnchorId)
        mgr.apply(s, null); assertNull(s.contextSummary); assertEquals(-1L, s.contextAnchorId)

        val dStore = FakeStore(userIds = listOf(1L, 3L, 5L, 7L, 9L)); val dMgr = ChatContextManager(dStore)
        dMgr.compressIfNeeded(FakeSession(ContextCompression(true, "summary", 2)), "s", compressCheck, 9L)
        assertNull(dStore.stored); assertFalse(dMgr.usage.value.compressing)
        dMgr.onTurnFinished(hashMapOf("context_limit" to 4096L, "context_tokens" to 900L), 9L)
        assertEquals(StoredContextSummary("summary", 5L), dStore.stored)

        val rejStore = FakeStore(userIds = listOf(1L, 3L, 5L))
        ChatContextManager(rejStore).apply {
            compressIfNeeded(FakeSession(ContextCompression(true, "S", 0)), "s", compressCheck, 5L)
            onTurnFinished(hashMapOf("error" to true, "message" to ChatPresenter.CONTEXT_TOO_LONG), 5L)
            onTurnFinished(hashMapOf("error" to true, "message" to ChatPresenter.CONTEXT_TOO_LONG), 7L); assertNull(rejStore.stored)
            onTurnFinished(hashMapOf("context_limit" to 4096L), 9L); assertEquals(StoredContextSummary("S", 9L), rejStore.stored)
        }
        val kept = FakeStore(userIds = listOf(1L, 3L, 5L, 7L))
        ChatContextManager(kept).apply {
            compressIfNeeded(FakeSession(ContextCompression(true, "S", 1)), "s", compressCheck, 7L)
            onTurnFinished(hashMapOf("error" to true, "message" to ChatPresenter.CONTEXT_TOO_LONG), 7L)
        }
        assertEquals(StoredContextSummary("S", 5L), kept.stored)

        val reset = FakeStore(userIds = listOf(1L, 3L))
        ChatContextManager(reset).apply {
            compressIfNeeded(FakeSession(ContextCompression(true, "S", 0)), "s", compressCheck, 3L)
            onConversationReset(); onTurnFinished(hashMapOf("context_limit" to 4096L), 11L)
        }
        assertNull(reset.stored)

        val noOp = FakeSession(ContextCompression(true, "summary", 1))
        ChatContextManager(FakeStore(userIds = listOf(1L, 2L))).apply {
            compressIfNeeded(noOp, "s", compressCheck.copy(action = ContextAction.SEND)); compressIfNeeded(noOp, null, compressCheck)
        }
        assertEquals(0, noOp.compressCalls)
        val old = StoredContextSummary("old", 1L); val failStore = FakeStore(old, listOf(1L, 2L, 3L)); val failMgr = ChatContextManager(failStore)
        failMgr.compressIfNeeded(FakeSession(ContextCompression(false, "", 0)), "s", compressCheck)
        failMgr.compressIfNeeded(FakeSession(throwOnCompress = true), "s", compressCheck)
        assertEquals(old, failStore.stored); assertFalse(failMgr.usage.value.compressing)
        val noAnchor = FakeStore(userIds = listOf(1L))
        ChatContextManager(noAnchor).compressIfNeeded(FakeSession(ContextCompression(true, "s", 2)), "s", compressCheck, 1L)
        assertNull(noAnchor.stored)
    }

    @OptIn(ExperimentalCoroutinesApi::class)
    @Test
    fun noticesTelemetryRefreshAndDefaultListener() = runTest {
        val mgr = ChatContextManager(FakeStore()); val notices = mutableListOf<ContextNotice>()
        val job = launch(UnconfinedTestDispatcher(testScheduler)) { mgr.notices.toList(notices) }
        val trunc = hashMapOf<String, Any>("context_tokens" to 900L, "context_limit" to 4096L, "context_truncated" to true)
        mgr.onTurnFinished(trunc); mgr.onTurnFinished(trunc); assertEquals(listOf(ContextNotice.TRUNCATED), notices)
        mgr.onTurnFinished(hashMapOf("context_tokens" to 1234L, "context_limit" to 4096L)); mgr.onTurnFinished(hashMapOf("response" to ""))
        assertEquals(1234, mgr.usage.value.tokens)
        mgr.refresh(FakeSession()); assertEquals(321, mgr.usage.value.tokens); assertEquals(32768, mgr.usage.value.modelMax)
        mgr.onConversationReset(); assertEquals(0, mgr.usage.value.tokens); assertEquals(4096, mgr.usage.value.limit)
        mgr.onTurnFinished(trunc); assertEquals(listOf(ContextNotice.TRUNCATED, ContextNotice.TRUNCATED), notices); job.cancel()
        assertFalse(ContextUsageState().visible); assertTrue(ContextUsageState(3300, 4096).nearlyFull); assertFalse(ContextUsageState(3000, 4096).nearlyFull)

        var finished: Map<String, Any>? = null
        val l = object : ChatPresenter.GenerateListener {
            override fun onDiffusionGenerateProgress(progress: String?, diffusionDestPath: String?) {}
            override fun onGenerateStart() {}
            override fun onGenerateFinished(benchMarkResult: HashMap<String, Any>) { finished = benchMarkResult }
            override fun onLlmGenerateProgress(progress: String?, generateResultProcessor: GenerateResultProcessor) {}
        }
        l.onContextRejected(item(ChatViewHolders.USER, -1))
        assertEquals(true, finished?.get("error")); assertEquals(ChatPresenter.CONTEXT_TOO_LONG, finished?.get("message"))
    }

    @Test
    fun tokenCountsAndContextLimitChoices() {
        assertEquals("0", ContextUsageFormat.tokens(-3)); assertEquals("950", ContextUsageFormat.tokens(950))
        assertEquals("1.2K", ContextUsageFormat.tokens(1234)); assertEquals("4K", ContextUsageFormat.tokens(4096))
        assertEquals("32K", ContextUsageFormat.tokens(32768)); assertEquals("117K", ContextUsageFormat.tokens(120000))
        assertEquals(listOf(1024, 2048, 4096, 8192), ModelConfig.contextLimitChoices(8192, 4096))
        assertEquals(ModelConfig.CONTEXT_TOKEN_LIMIT_CHOICES, ModelConfig.contextLimitChoices(0, 4096))
        assertEquals(listOf(1024, 2048, 3000), ModelConfig.contextLimitChoices(3000, 3000))
        assertEquals(listOf(512), ModelConfig.contextLimitChoices(512, 512))
        assertEquals(listOf(ModelConfig.DEFAULT_CONTEXT_TOKEN_LIMIT), ModelConfig.contextLimitChoices(512, 0))
    }
}
