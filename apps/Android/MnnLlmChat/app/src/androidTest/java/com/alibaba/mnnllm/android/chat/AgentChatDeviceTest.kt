package com.alibaba.mnnllm.android.chat

import android.app.Activity
import android.content.Intent
import android.os.*
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.runner.lifecycle.*
import androidx.test.uiautomator.*
import com.alibaba.mnnllm.android.R
import com.alibaba.mnnllm.android.chat.agent.*
import com.alibaba.mnnllm.android.chat.chatlist.ChatViewHolders
import com.alibaba.mnnllm.android.chat.model.ChatDataManager
import com.alibaba.mnnllm.android.llm.*
import com.alibaba.mnnllm.android.main.MainActivity
import com.alibaba.mnnllm.android.mainsettings.MainSettings
import com.alibaba.mnnllm.android.modelsettings.ModelConfig
import com.alibaba.mnnllm.api.openai.di.ServiceLocator
import com.alibaba.mnnllm.api.openai.manager.ServerEventManager
import kotlinx.coroutines.*
import org.json.JSONObject
import org.junit.*
import org.junit.Assert.*
import org.junit.runner.RunWith
import java.io.File
import java.util.UUID
import java.util.concurrent.*
import java.util.concurrent.atomic.*

@RunWith(AndroidJUnit4::class)
class AgentChatDeviceTest {
    private val inst = InstrumentationRegistry.getInstrumentation()
    private val ctx = inst.targetContext
    private val device = UiDevice.getInstance(inst)
    private var origIdle = 0L; private var workDeadline = Long.MAX_VALUE; private var hardDeadline = Long.MAX_VALUE

    @Before fun setup() {
        workDeadline = SystemClock.elapsedRealtime() + 360_000L; hardDeadline = workDeadline + 60_000L
        origIdle = Configurator.getInstance().waitForIdleTimeout; Configurator.getInstance().waitForIdleTimeout = 0L
    }
    @After fun tearDown() { Configurator.getInstance().waitForIdleTimeout = origIdle }

    @Test
    fun qwen35AgentCalculatesUsingRealTool() {
        val qwen = model("qwen", "Qwen3.5-0.8B-MNN")
        unchangedConfigs(listOf(qwen)) {
            withChat(qwen) { chat ->
                assertFalse(main { chat.presenter.isAgentMode })
                val toggle = device.wait(Until.findObject(By.res(ctx.packageName, "btn_agent_mode")), budget(15_000L)) ?: throw AssertionError("btn_agent_mode missing")
                assertTrue(toggle.isEnabled); toggle.click()
                assertTrue(device.wait(Until.hasObject(By.text(ctx.getString(R.string.agent_consent_title))), budget(15_000L)))
                val pos = device.wait(Until.findObject(By.res("android", "button1")), budget(15_000L)) ?: throw AssertionError("Positive button missing")
                assertTrue(pos.text.equals(ctx.getString(R.string.agent_consent_enable), ignoreCase = true)); pos.click()
                awaitCond("Agent reload", 120_000L) { chat.requireAlive(); main { chat.presenter.isAgentMode && chat.presenter.agentChat.mode.value.authorized } && chat.loaded() }
                runBlocking { chat.presenter.agentChat.consent.confirmEnable(networkAllowed = false, persistenceAllowed = false) }
                assertEquals(qwen.id, chat.session.modelId()); assertEquals(appBackend(qwen), nativeBackend(chat.session))
                chat.configure(384)
                val prompt = "Use the calculator tool to calculate 17 * 23. Reply with the numeric result."
                val result = chat.send(prompt)
                val state = result["agent_state"] as? AgentRunState ?: throw AssertionError("AgentRunState missing")
                val answer = chat.displayText()
                assertOk(result); assertOk(state.metrics); assertNull(state.error); assertEquals(AgentPhase.COMPLETED, state.phase)
                assertTrue("Answer missing 391: $answer", NUM_391.containsMatchIn(answer))
                assertClean(answer); assertClean(result["response"] as? String ?: "")
                assertTrue(state.steps.any {
                    it.kind == AgentStepKind.CALCULATOR && it.status == AgentStepStatus.DONE && NUM_391.containsMatchIn(it.result) &&
                        AgentCalculator.normalize(it.detail).replace(Regex("[\\s()]"), "") in setOf("17*23", "23*17")
                })
                assertTrue(state.steps.all { it.kind in setOf(AgentStepKind.CALCULATOR, AgentStepKind.TIME) && it.status == AgentStepStatus.DONE })
                assertTrue(state.toolCalls > 0 && state.pass >= 2)
                assertEquals(listOf(prompt), ChatDataManager.getInstance(ctx).getChatDataBySession(chat.session.sessionId).filter { it.type == ChatViewHolders.USER }.map { it.text })
                if (InstrumentationRegistry.getArguments().getString("checkToolStepStore") == "true") {
                    assertTrue(runBlocking { chat.presenter.agentChat.store.toolStepsForSession(chat.session.sessionId) }
                        .any { r -> r.phase == AgentPhase.COMPLETED && r.steps.any { it.kind == AgentStepKind.CALCULATOR && it.status == AgentStepStatus.DONE } })
                }
            }
        }
    }

    @Test
    fun hunyuanOpenclThenQwenFirstEntry() {
        val hy = model("hunyuan", "Hunyuan-0.5B-Instruct-MNN"); val qwen = model("qwen", "Qwen3.5-0.8B-MNN")
        requireRealApp(); assertEquals("cpu", appBackend(qwen))
        unchangedConfigs(listOf(hy, qwen)) {
            val direct = DirectSession(hy)
            try {
                direct.work("load") { direct.session.load() }
                assertTrue(direct.session.isModelLoaded()); assertEquals("opencl", nativeBackend(direct.session))
                configure(direct.session, 64)
                val proc = GenerateResultProcessor().apply { generateBegin() }
                assertOk(direct.work("generate") { direct.session.generate(HELLO, emptyMap(), object : GenerateProgressListener {
                    override fun onProgress(p: String?): Boolean { proc.process(p); return direct.stop.get() }
                }) })
                assertClean(proc.getNormalOutput())
            } finally { direct.close() }
            withChat(qwen) { chat -> assertEquals("cpu", nativeBackend(chat.session)); chat.configure(64); assertOk(chat.send(HELLO)); assertClean(chat.displayText()); chat.requireAlive() }
        }
    }

    @Test
    fun hunyuanAppThenQwenFirstEntry() {
        val hy = model("hunyuan", "Hunyuan-0.5B-Instruct-MNN"); val qwen = model("qwen", "Qwen3.5-0.8B-MNN")
        unchangedConfigs(listOf(hy, qwen)) {
            withChat(hy) { chat ->
                chat.configure(64); assertOk(chat.send(HELLO)); assertClean(chat.displayText())
                assertTrue(device.pressBack()); awaitCond("Hunyuan destroy", 15_000L) { main { chat.activity.isDestroyed } }
            }
            withChat(qwen) { chat -> chat.configure(64); assertOk(chat.send(HELLO)); assertClean(chat.displayText()); chat.requireAlive() }
        }
    }

    private data class DeviceModel(val id: String, val name: String, val config: File)

    private fun model(prefix: String, name: String): DeviceModel {
        val id = InstrumentationRegistry.getArguments().getString("${prefix}ModelId") ?: "ModelScope/MNN/$name"
        assertTrue(id in setOf("ModelScope/MNN/$name", "MNN/$name"))
        val dir = File(ctx.filesDir, ".mnnmodels/modelscope/$name"); val cfg = File(dir, "config.json")
        assertTrue(cfg.isFile && cfg.length() > 0)
        val json = JSONObject(cfg.readText())
        listOf("llm_model" to "llm.mnn", "llm_weight" to "llm.mnn.weight").forEach { (k, fb) ->
            val p = json.optString(k, fb); val f = if (File(p).isAbsolute) File(p) else File(dir, p)
            assertTrue(p.isNotBlank() && f.isFile && f.canRead() && f.length() > 0)
        }
        return DeviceModel(id, name, cfg)
    }

    private fun requireRealApp() {
        assertFalse(MainSettings.isApiServiceEnabled(ctx) || ServerEventManager.getInstance().isServerRunning() || LlmSession.mockLatex)
        assertNull(ServiceLocator.getLlmRuntimeController().getActiveModelId())
    }

    private fun appBackend(m: DeviceModel) = (ModelConfig.loadMergedConfig(m.config.absolutePath, ModelConfig.getExtraConfigFile(m.id))!!.backendType ?: "cpu").also { assertTrue(it in setOf("cpu", "opencl")) }
    private fun nativeBackend(s: LlmSession) = JSONObject(s.dumpConfig()).getString("backend_type").also { assertTrue(it in setOf("cpu", "opencl")) }

    private fun configure(s: LlmSession, tokens: Int) {
        val jinja = JSONObject(s.dumpConfig()).optJSONObject("jinja") ?: JSONObject()
        jinja.put("context", (jinja.optJSONObject("context") ?: JSONObject()).put("enable_thinking", false))
        s.updateConfig(JSONObject().put("sampler_type", "greedy").put("jinja", jinja).toString())
        s.updateMaxNewTokens(tokens); s.setEnableAudioOutput(false)
        val rt = JSONObject(s.dumpConfig())
        assertEquals("greedy", rt.getString("sampler_type")); assertFalse(rt.getJSONObject("jinja").getJSONObject("context").getBoolean("enable_thinking"))
        assertEquals(tokens, s.captureAgentConfig().maxNewTokens)
    }

    private fun resumedApp(): Activity? = main {
        ActivityLifecycleMonitorRegistry.getInstance().getActivitiesInStage(Stage.RESUMED).firstOrNull {
            it.packageName == ctx.packageName && (it is MainActivity || it is ChatActivity) && !it.isFinishing && !it.isDestroyed && it.window.decorView.isShown
        }
    }

    private fun <T> withChat(m: DeviceModel, action: (LiveChat) -> T): T {
        requireRealApp()
        val fg = resumedApp() ?: run {
            ctx.startActivity(ctx.packageManager.getLaunchIntentForPackage(ctx.packageName)!!.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            var found: Activity? = null; awaitCond("MainActivity", 30_000L) { found = resumedApp(); found != null }; checkNotNull(found)
        }
        val expected = appBackend(m); val id = "agent-device-${UUID.randomUUID()}"
        val intent = Intent(fg, ChatActivity::class.java).apply {
            putExtra("modelId", m.id); putExtra("modelName", m.name); putExtra("configFilePath", m.config.absolutePath); putExtra("chatSessionId", id)
        }
        val obs = AtomicReference<ChatActivity?>(); val stage = AtomicReference<Stage?>()
        val mon = main { ActivityLifecycleMonitorRegistry.getInstance() }
        val cb = ActivityLifecycleCallback { a, s -> if (a is ChatActivity && a.intent.getStringExtra("chatSessionId") == id) { obs.compareAndSet(null, a); if (obs.get() === a) stage.set(s) } }
        var chat: LiveChat? = null; main { mon.addLifecycleCallback(cb) }
        try {
            main { fg.startActivity(intent) }
            awaitCond("ChatActivity RESUMED", 30_000L) { val t = obs.get() ?: return@awaitCond false; main { !t.isFinishing && !t.isDestroyed && stage.get() == Stage.RESUMED } }
            val live = LiveChat(checkNotNull(obs.get())).also { chat = it }
            awaitCond("${m.name} load", 120_000L) { live.requireAlive(); live.loaded() }
            assertEquals(id, live.session.sessionId); assertEquals(expected, nativeBackend(live.session))
            return action(live)
        } finally { try { chat?.close() ?: obs.get()?.let { main { it.finish() } } } finally { main { mon.removeLifecycleCallback(cb) } } }
    }

    private inner class LiveChat(val activity: ChatActivity) {
        val presenter: ChatPresenter = main { field(activity, "chatPresenter") }
        private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
        private var turn: Deferred<HashMap<String, Any>>? = null
        private val sessions = linkedSetOf<LlmSession>()
        val session: LlmSession get() = main { activity.chatSession as? LlmSession }?.also { sessions.add(it) } ?: throw AssertionError("LlmSession missing")
        fun requireAlive() = main { assertFalse(activity.isFinishing || activity.isDestroyed) }
        fun loaded() = main { (activity.chatSession as? LlmSession)?.also { sessions.add(it) }?.isModelLoaded() == true && !activity.isLoading && jobsQuiet(presenter) }
        fun configure(tokens: Int) = this@AgentChatDeviceTest.configure(session, tokens)
        fun displayText() = main { activity.chatListComponent.recentItem?.displayText.orEmpty() }
        fun send(prompt: String): HashMap<String, Any> {
            requireAlive(); assertTrue(loaded())
            val pending = scope.async { presenter.sendMessage(prompt) }.also { turn = it }
            awaitCond("Generation", 120_000L) { pending.isCompleted }
            val res = runBlocking { pending.await() }; awaitCond("UI done", 15_000L) { main { !activity.isGenerating } }; requireAlive(); return res
        }
        private fun track() = main {
            (activity.chatSession as? LlmSession)?.let(sessions::add)
            listOf("chatSession", "loadingSession", "ownedAgentSession").mapNotNull { field<Any?>(presenter, it) as? LlmSession }.forEach(sessions::add)
        }
        fun close() {
            try {
                track(); main { presenter.stopGenerate(); if (!activity.isDestroyed) activity.finish() }
                awaitCond("Destroy & release", 60_000L, true) {
                    track(); turn?.isCompleted != false && jobsQuiet(presenter) && sessions.all(::nativeReleased) && !presenter.agentChat.consent.state.value.enabled && main { activity.isDestroyed }
                }
            } finally { scope.cancel() }
        }
    }

    private inner class DirectSession(m: DeviceModel) {
        val session = LlmSession("local/agent-device-${UUID.randomUUID()}/${m.name}", "agent-device-${UUID.randomUUID()}", m.config.absolutePath, null, backendType = "opencl", useCustomConfig = false)
        val stop = AtomicBoolean(false); private var done: CountDownLatch? = null
        fun <T> work(stage: String, block: () -> T): T {
            val l = CountDownLatch(1).also { done = it }; val ref = AtomicReference<Result<T>>()
            Thread({ try { ref.set(runCatching(block)) } finally { l.countDown() } }, "agent-$stage").start()
            assertTrue("Native $stage timeout", l.await(budget(120_000L), TimeUnit.MILLISECONDS)); return ref.get().getOrThrow()
        }
        fun close() {
            stop.set(true); session.cancelContextWork()
            done?.let { if (it.count > 0) assertTrue(it.await(budget(60_000L, true), TimeUnit.MILLISECONDS)) }
            session.release(); awaitCond("Native release", 60_000L, true) { nativeReleased(session) }
        }
    }

    private fun jobsQuiet(p: ChatPresenter) = listOf("loadJob", "activeGeneration", "agentGeneration").all { field<Job?>(p, it)?.isCompleted != false }
    private fun nativeReleased(s: LlmSession) = ChatService.provide().let { svc -> synchronized(field<Any>(svc, "loadLock")) { field<Any?>(svc, "residentSession") !== s && s.lifecycle.nativePtr == 0L } }
    private fun budget(t: Long, cleanup: Boolean = false) = ((if (cleanup) hardDeadline else workDeadline) - SystemClock.elapsedRealtime()).also { assertTrue(it > 0) }.coerceAtMost(t)
    private fun awaitCond(desc: String, t: Long, cleanup: Boolean = false, cond: () -> Boolean) {
        val b = budget(t, cleanup); val ok = runBlocking { withTimeoutOrNull(b) { while (!cond()) delay(100); true } } == true
        Log.i("AgentChatDeviceTest", "$desc: ok=$ok"); assertTrue("Timed out (${b}ms): $desc", ok)
    }
    private fun assertOk(r: Map<String, Any>) {
        listOf("error", "session_invalid", "session_unavailable", "context_rejected", "agent_persistence_failed").forEach { assertFalse("$it: ${r["message"]}", r[it] == true) }
        assertFalse(r["success"] == false || r.containsKey("agent_rejected"))
    }
    private fun assertClean(text: String) {
        assertTrue(text.isNotBlank())
        listOf("<answer", "</answer>", "tool_call", "<function=", "<think", "</think>", "```", "{", "}", "[TOOL_ERROR]", "Error:", "generation_failed")
            .forEach { assertFalse("Leaked $it in: $text", text.contains(it, ignoreCase = true)) }
    }
    private fun <T> unchangedConfigs(models: List<DeviceModel>, block: () -> T): T {
        val before = models.flatMap { listOf(it.config, File(ModelConfig.getExtraConfigFile(it.id))) }.distinct().associateWith { if (it.exists()) it.readBytes() else null }
        try { return block() } finally { before.forEach { (f, b) -> if (b == null) assertFalse(f.exists()) else assertArrayEquals(b, f.readBytes()) } }
    }
    private fun <T> main(block: () -> T): T {
        if (Looper.myLooper() == Looper.getMainLooper()) return block()
        var r: Result<T>? = null; inst.runOnMainSync { r = runCatching(block) }; return checkNotNull(r).getOrThrow()
    }
    @Suppress("UNCHECKED_CAST") private fun <T> field(obj: Any, name: String): T = obj.javaClass.getDeclaredField(name).apply { isAccessible = true }.get(obj) as T

    companion object {
        private const val HELLO = "Say hello in one short sentence."
        private val NUM_391 = Regex("(?<![0-9])391(?![0-9])")
    }
}
