package com.alibaba.mnnllm.android.llm

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.alibaba.mnnllm.android.chat.chatlist.ChatViewHolders
import com.alibaba.mnnllm.android.chat.model.ChatDataItem
import org.json.JSONObject
import org.junit.*
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.runner.RunWith
import java.io.File
import java.util.concurrent.*
import java.util.concurrent.atomic.*

@RunWith(AndroidJUnit4::class)
class ContextBudgetDeviceTest {
    private val sessions = mutableListOf<LlmSession>()
    private val filler = listOf("apple", "river", "green", "stone", "cloud", "music", "table", "light")

    @Before fun requireModel() { assumeTrue("model missing at $MODEL_DIR", File(MODEL_DIR, "config.json").exists()) }
    @After fun releaseAll() { sessions.forEach { it.release() } }

    private fun newSession(history: List<ChatDataItem>? = null, summary: String? = null, anchor: Long = -1, modelDir: String = MODEL_DIR, limit: Int? = 1024) =
        LlmSession("local/$modelDir", "device-test-${System.nanoTime()}", "$modelDir/config.json", history, useCustomConfig = false).apply {
            setKeepHistory(true); contextSummary = summary; contextAnchorId = anchor; load(); sessions += this
            if (limit != null) updateConfig("""{"context_token_limit": $limit, "auto_compress_context": true}""")
            updateMaxNewTokens(48)
        }

    private fun conv(turns: Int, words: Int, firstUser: String? = null) = (0 until turns).flatMap { t ->
        listOf(ChatDataItem(null, ChatViewHolders.USER, if (t == 0 && firstUser != null) firstUser else "Turn $t. ${longText(words)}").also { it.dbId = 2L * t + 1 },
            ChatDataItem(null, ChatViewHolders.ASSISTANT, "Answer $t. ${longText(words / 2)}").also { it.dbId = 2L * t + 2 })
    }

    private fun LlmSession.ask(prompt: String, onChunk: (String) -> Unit = {}) = generate(prompt, emptyMap(), object : GenerateProgressListener {
        override fun onProgress(progress: String?): Boolean { progress?.let(onChunk); return false }
    })

    private fun longText(words: Int) = (0 until words).joinToString(" ") { filler[it % filler.size] }
    private fun thinkingFlag(s: LlmSession) = JSONObject(s.dumpConfig()).optJSONObject("jinja")?.optJSONObject("context")?.opt("enable_thinking")

    @Test
    fun defaultLimitTrimRejectAndEmojiJni() {
        assertEquals(8192, newSession(limit = null).contextLimits().limit)
        val s = newSession(); val chunks = StringBuilder()
        assertFalse(s.ask("请原样重复：你好😀🚀 then say ok") { chunks.append(it) }["error"] == true); assertTrue(chunks.isNotEmpty())
        s.updateSystemPrompt("You are helpful 😀"); assertTrue("😀" in s.getSystemPrompt()!!)
        val before = s.countContextTokens(); val huge = longText(1500)
        assertEquals(ContextAction.TOO_LONG, s.checkContext(huge).action)
        val rej = s.ask(huge); assertEquals(true, rej["error"]); assertEquals("context_too_long", rej["message"]); assertEquals(before, s.countContextTokens())
        var truncated = false
        repeat(8) { turn ->
            val r = s.ask("Turn $turn. ${longText(120)} Reply with one short sentence.")
            assertFalse(r["error"] == true); assertTrue((r["context_tokens"] as Number).toInt() <= (r["context_limit"] as Number).toInt())
            truncated = truncated || r["context_truncated"] == true; assertTrue((r["peak_anon_kb"] as Number).toLong() > 0)
        }
        assertTrue(truncated)
    }

    @Test
    fun compressionBoundedCancelThinkingRestoreAndSummaryAnchor() {
        val longS = newSession(conv(60, 160)); assertEquals(ContextAction.COMPRESS, longS.checkContext("Next question").action)
        val t0 = System.nanoTime(); val comp = longS.compressContext()
        assertTrue(comp.success && (System.nanoTime() - t0) / 1e9 < 60 && longS.countContextTokens() < 1024)

        val cancelS = newSession(conv(20, 160)); assertEquals(ContextAction.COMPRESS, cancelS.checkContext("Next").action)
        val done = CountDownLatch(1); Thread { cancelS.compressContext(); done.countDown() }.start()
        Thread.sleep(1500); val tc = System.nanoTime(); cancelS.cancelContextWork()
        assertTrue(done.await(15, TimeUnit.SECONDS) && (System.nanoTime() - tc) / 1_000_000 < 5000)
        assertFalse(cancelS.ask("still works?")["error"] == true)

        listOf(true, false).forEach { value ->
            val s = newSession(); s.updateConfig("""{"jinja": {"context": {"enable_thinking": $value}}, "context_token_limit": 4096}""")
            repeat(3) { s.ask("Fact $it: BLUE$it. ${longText(200)}") }; s.updateConfig("""{"context_token_limit": 1024}""")
            val prompt = "What are my code words? ${longText(150)}"; assertEquals(ContextAction.COMPRESS, s.checkContext(prompt).action)
            val before = s.countContextTokens(); val c = s.compressContext()
            assertTrue(c.success && c.summary.isNotBlank() && "<eop>" !in c.summary && s.countContextTokens() < before)
            assertEquals(value, thinkingFlag(s))
            val res = s.ask(prompt); assertFalse(res["error"] == true || res["context_truncated"] == true); s.release(); sessions.remove(s)
        }

        fun item(type: Int, id: Long, text: String) = ChatDataItem(null, type, text).also { it.dbId = id }
        val hist = listOf(item(ChatViewHolders.USER, 1, longText(200)), item(ChatViewHolders.ASSISTANT, 2, longText(200)),
            item(ChatViewHolders.USER, 3, "recent question"), item(ChatViewHolders.ASSISTANT, 4, "recent answer"))
        fun count(sum: String?, anchor: Long) = newSession(hist, sum, anchor).let { s -> s.countContextTokens().also { s.release(); sessions.remove(s) } }
        val full = count(null, -1); assertTrue(count("The user likes tea.", 3) < full / 2); assertEquals(full, count("stale", 99))
    }

    @Test
    fun omniSummarySkipsVisionAndUiCallsNeverBlockOrCrashOnRelease() {
        if (File(OMNI_DIR, "config.json").exists()) {
            val omni = newSession(conv(4, 120, "<img>/data/local/tmp/does-not-exist.jpg</img>What is in this picture?"), modelDir = OMNI_DIR)
            assertEquals(ContextAction.COMPRESS, omni.checkContext("Summarize. ${longText(120)}").action)
            val c = omni.compressContext(); assertTrue(c.success && "does-not-exist" !in c.summary)
        }
        val s = newSession().apply { updateMaxNewTokens(200) }; val started = CountDownLatch(1)
        val worker = Thread { s.ask("Write a long story. ${longText(50)}") { started.countDown() } }.apply { start() }
        assertTrue(started.await(60, TimeUnit.SECONDS))
        val slowest = AtomicLong()
        repeat(50) { i ->
            val t0 = System.nanoTime()
            s.updateConfig("""{"context_token_limit": ${if (i % 2 == 0) 1024 else 2048}}"""); s.updateSystemPrompt("prompt $i")
            s.updateMaxNewTokens(200); s.dumpConfig(); s.debugInfo; s.cancelContextWork()
            slowest.set(maxOf(slowest.get(), System.nanoTime() - t0))
        }
        worker.join(120_000); Log.i("ContextBudgetDeviceTest", "slowest UI batch: ${slowest.get() / 1_000_000} ms")
        assertTrue(slowest.get() < 200_000_000)

        val stop = AtomicBoolean(false)
        val ui = Thread { while (!stop.get()) { s.updateConfig("""{"auto_compress_context": true}"""); s.dumpConfig(); s.getSystemPrompt(); s.cancelContextWork() } }.apply { start() }
        Thread.sleep(50); s.release(); sessions.remove(s); Thread.sleep(50); stop.set(true); ui.join(10_000)
        assertEquals("{}", s.dumpConfig())
    }

    companion object {
        private const val MODEL_DIR = "/data/local/tmp/mnn_models/Qwen2.5-0.5B-Instruct-MNN"
        private const val OMNI_DIR = "/data/local/tmp/mnn_models/gemma-4-E2B-it-MNN"
    }
}
