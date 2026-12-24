package com.alibaba.mnnllm.android.chat
import android.app.Application
import android.content.Intent
import android.database.sqlite.*
import android.net.Uri
import android.os.Looper
import android.view.View
import android.widget.TextView
import androidx.appcompat.view.menu.MenuBuilder
import androidx.lifecycle.*
import androidx.test.core.app.ApplicationProvider
import com.alibaba.mnnllm.android.R
import com.alibaba.mnnllm.android.chat.agent.*
import com.alibaba.mnnllm.android.chat.chatlist.*
import com.alibaba.mnnllm.android.chat.input.ChatInputComponent
import com.alibaba.mnnllm.android.chat.model.*
import com.alibaba.mnnllm.android.llm.*
import com.alibaba.mnnllm.api.openai.di.ServiceLocator
import com.alibaba.mnnllm.api.openai.manager.ServerEventManager
import com.alibaba.mnnllm.api.openai.runtime.DefaultLlmRuntimeController
import com.google.android.material.color.MaterialColors
import io.mockk.*
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.*
import org.junit.*
import org.junit.Assert.*
import org.junit.runner.RunWith
import org.robolectric.*
import org.robolectric.android.controller.ActivityController
import org.robolectric.annotation.*
import java.util.UUID
import java.util.concurrent.*
import java.util.concurrent.atomic.AtomicBoolean
@RunWith(RobolectricTestRunner::class)
@Config(application = Application::class, sdk = [28])
@OptIn(ExperimentalCoroutinesApi::class)
class AgentChatIntegrationTest {
    private val stores = mutableListOf<SqliteAgentStore>()
    private val activities = mutableListOf<ActivityController<ChatActivity>>()
    private val noTools = AgentToolExecutor { _, _ -> throw AssertionError("Unexpected tool execution") }
    @After fun tearDown() {
        activities.forEach { it.destroy() }
        runBlocking { stores.forEach { it.close() } }
        unmockkAll(); Dispatchers.resetMain()
    }
    private fun integration(dispatcher: CoroutineDispatcher): AgentChatIntegration {
        val consent = AgentConsentController(dispatcher)
        val store = SqliteAgentStore(ApplicationProvider.getApplicationContext(), consent,
            "agent-int-${UUID.randomUUID()}.sqlite3", Dispatchers.IO).also(stores::add)
        return AgentChatIntegration({ store }, consent, dispatcher)
    }
    private class FakeInference(private vararg val outputs: String) : AgentInference {
        val requests = mutableListOf<AgentInferenceRequest>()
        override suspend fun countTokens(messages: List<AgentMessage>) = 100
        override suspend fun generate(request: AgentInferenceRequest, onDelta: (String) -> Unit): AgentGeneration {
            val text = outputs[requests.size]; requests.add(request); text.chunked(7).forEach(onDelta); return AgentGeneration(text)
        }
    }
    private class FakeSession(
        override val sessionId: String,
        private val history: List<ChatDataItem> = emptyList(),
        private val loader: (FakeSession) -> Unit = {},
        private val releaser: (FakeSession) -> Unit = {},
    ) : ChatSession {
        val releaseRequested = AtomicBoolean(false)
        override val debugInfo = "fake"; override val supportOmni = false
        override fun load() = loader(this)
        override fun release() { if (releaseRequested.compareAndSet(false, true)) releaser(this) }
        override fun getHistory() = history
        override fun setHistory(history: List<ChatDataItem>?) = throw AssertionError()
        override fun reset() = sessionId
        override fun setKeepHistory(keepHistory: Boolean) {}
        override fun setEnableAudioOutput(enable: Boolean) {}
        override fun updateThinking(thinking: Boolean) {}
        override fun generate(prompt: String, params: Map<String, Any>, progressListener: GenerateProgressListener): HashMap<String, Any> = throw AssertionError()
    }
    private fun presenterActivity() = mockk<ChatActivity>(relaxed = true).also {
        every { it.intent } returns Intent(); every { it.modelId } returns "Qwen3.5-0.8B"
        mockkObject(ChatDataManager.Companion); every { ChatDataManager.getInstance(any()) } returns mockk(relaxed = true)
    }
    private fun user(t: String) = ChatDataItem(ChatViewHolders.USER).apply { text = t }
    private fun assistant(t: String) = ChatDataItem(ChatViewHolders.ASSISTANT).apply { text = t }
    private suspend fun rejected(block: suspend () -> Unit) { try { block(); fail("Expected rejection") } catch (_: IllegalStateException) {} }
    private fun ui(chat: AgentChatIntegration): Pair<ChatActivity, ChatPresenter> {
        val act = Robolectric.buildActivity(ChatActivity::class.java).create().also(activities::add).get()
        act.modelName = "Qwen3.5-0.8B"
        field(act, "layoutModelLoading", act.findViewById<View>(R.id.layout_model_loading))
        val p = mockk<ChatPresenter>(relaxed = true).also {
            every { it.isAgentMode } returns true; every { it.agentChat } returns chat
            every { it.contextUsage } returns MutableStateFlow(ContextUsageState())
        }
        field(act, "chatPresenter", p); field(act, "chatInputModule", mockk<ChatInputComponent>(relaxed = true))
        val item = assistant("").apply { loading = true }
        act.chatListComponent = mockk<ChatListComponent>(relaxed = true).also { every { it.recentItem } returns item }
        return act to p
    }
    private fun field(target: Any, name: String, value: Any) =
        (if (target is ChatPresenter) ChatPresenter::class.java else ChatActivity::class.java)
            .getDeclaredField(name).apply { isAccessible = true }.set(target, value)
    @Test
    fun modeConsentHistoryIncarnationAndLocalDataLifecycle() = runTest {
        val chat = integration(StandardTestDispatcher(testScheduler))
        chat.restore(null, emptyList())
        val unused = FakeInference("must not run")
        assertFalse(chat.mode.value.agent || chat.consent.state.value.enabled)
        rejected { chat.run(unused, AgentRequest("hello"), noTools) }; assertTrue(unused.requests.isEmpty())
        chat.changeMode("history", true); assertTrue(chat.store.isAgentSession("history") && chat.mode.value.authorized)
        chat.changeMode("history", false); assertFalse(chat.store.isAgentSession("history") || chat.consent.state.value.networkAllowed)
        chat.changeMode("history", true)
        val grant = chat.consent.state.value.revision
        chat.store.saveMemory("likes tea", "preference", grant); chat.store.saveMemory("likes coffee", "preference", grant)
        chat.store.saveSkill(AgentSkill("release", listOf("release"), "test then release"), grant)
        chat.store.deleteMemory("likes coffee"); assertEquals("likes tea", chat.store.allMemories().single().content)
        chat.store.clearSkills(); assertTrue(chat.store.allSkills().isEmpty())
        chat.restore("history", listOf(user("earlier")))
        assertTrue(chat.mode.value.agent && !chat.mode.value.authorized && !chat.mode.value.canChange)
        val inf = FakeInference("<answer>new answer</answer>")
        rejected { chat.run(inf, AgentRequest("hello", sessionId = "history"), noTools) }
        rejected { chat.changeMode("history", false) }
        chat.confirm()
        val history = listOf(ChatDataItem(ChatViewHolders.HEADER), user("older user"), assistant("<think>hidden</think><answer>older answer</answer>"))
        assertEquals(AgentPhase.COMPLETED, chat.run(inf, AgentRequest("UNIQUE_CURRENT_USER", history = AgentChatIntegration.history(history), sessionId = "history"), noTools).phase)
        val msgs = inf.requests.single().messages
        assertEquals(listOf(AgentRole.SYSTEM, AgentRole.USER, AgentRole.ASSISTANT, AgentRole.USER), msgs.map { it.role })
        assertEquals("older answer", msgs[2].content); assertEquals(1, msgs.count { it.content.contains("UNIQUE_CURRENT_USER") })
        assertFalse(msgs.any { it.content.contains("hidden") || it.content.contains("TOOL_RESULT") })
        chat.restore("ordinary", listOf(user("hello"), assistant("hi")))
        rejected { chat.changeMode("ordinary", true) }; assertFalse(chat.mode.value.agent)
        chat.store.clearAll(); assertTrue(chat.store.allMemories().isEmpty() && chat.store.isAgentSession("history"))
        val p = ChatPresenter(presenterActivity(), "Qwen3.5-0.8B", "test")
        val incF = ChatPresenter::class.java.getDeclaredField("incarnation").apply { isAccessible = true }
        val bumpM = ChatPresenter::class.java.getDeclaredMethod("bumpIncarnation").apply { isAccessible = true }
        val isCurrM = ChatPresenter::class.java.getDeclaredMethod("isCurrent", Int::class.javaPrimitiveType).apply { isAccessible = true }
        val c0 = incF.getInt(p); assertTrue(isCurrM.invoke(p, c0) as Boolean); bumpM.invoke(p); assertFalse(isCurrM.invoke(p, c0) as Boolean)
        val c1 = incF.getInt(p); assertTrue(isCurrM.invoke(p, c1) as Boolean); p.destroy(); assertTrue(incF.getInt(p) > c1 && !(isCurrM.invoke(p, c1) as Boolean))
    }
    @Test
    fun uiStreamsToolStepsThinkingFilterAndHandlesFailureOrCancel() = runTest {
        Dispatchers.setMain(UnconfinedTestDispatcher(testScheduler))
        val chat = integration(StandardTestDispatcher(testScheduler)).also { it.changeMode("history", true) }
        val (act, p) = ui(chat)
        act.onGenerateStart(user("2*3"))
        val inf = FakeInference("<think>calculate</think><tool_call><function=calculator><parameter=expression>2*3</parameter></function></tool_call>", "<answer>**6**</answer>")
        val updates = mutableListOf<AgentRunState>()
        val final = chat.run(inf, AgentRequest("2*3", sessionId = "history"), AgentToolExecutor { _, _ -> AgentToolResult("[CALC_RESULT]\nresult: 6") }) { updates.add(it); act.onAgentState(it) }
        assertTrue(updates.any { s -> s.steps.any { it.status == AgentStepStatus.RUNNING } })
        assertFalse(updates.any { it.answer.contains("tool_call") })
        act.onGenerateFinished(hashMapOf("agent" to true, "agent_state" to final))
        val item = act.chatListComponent.recentItem!!
        assertEquals("**6**", item.displayText); assertEquals("calculate", item.thinkingText)
        assertEquals(ChatViewHolders.THINKING_COMPLETE_WITHOUT_TIMING, item.thinkingFinishedTime)
        val steps = act.findViewById<TextView>(R.id.tv_agent_steps).text.toString()
        assertTrue(steps.contains(act.getString(R.string.agent_tool_calculator)) && steps.contains(act.getString(R.string.agent_step_done)))
        act.onGenerateStart(user("literal"))
        act.onGenerateFinished(hashMapOf("agent" to true, "agent_state" to AgentRunState(phase = AgentPhase.COMPLETED, answer = "<answer><answer>literal</answer></answer>")))
        assertEquals("<answer>literal</answer>", item.displayText); assertEquals("<answer>literal</answer>", AgentChatIntegration.history(listOf(item)).single().content)
        act.onGenerateStart(user("cancel"))
        act.onGenerateFinished(hashMapOf("agent" to true, "agent_state" to AgentRunState(phase = AgentPhase.CANCELLED, answer = "partial"))); assertFalse(act.isGenerating)
        act.onGenerateStart(user("fail")); act.onGenerateFinished(hashMapOf("agent" to true, "error" to true))
        assertEquals(act.getString(R.string.agent_failed), item.displayText); verify(exactly = 0) { p.saveResponseToDatabase(any()) }
    }
    @Test
    fun cancellationRevocationPresenterExitAndStaleLoaderSafety() = runBlocking {
        Dispatchers.setMain(UnconfinedTestDispatcher())
        val chat = integration(Dispatchers.IO).also { it.changeMode("history", true) }
        val entered = CompletableDeferred<Unit>()
        val inf = object : AgentInference {
            override suspend fun countTokens(messages: List<AgentMessage>) = 100
            override suspend fun generate(request: AgentInferenceRequest, onDelta: (String) -> Unit): AgentGeneration { entered.complete(Unit); awaitCancellation() }
        }
        val revokeJob = launch { chat.run(inf, AgentRequest("记住：我喜欢茶", sessionId = "history"), noTools) }
        entered.await(); chat.close(); revokeJob.join()
        assertTrue(revokeJob.isCancelled && chat.state.value.phase == AgentPhase.CANCELLED && !chat.mode.value.authorized)
        val chat2 = integration(Dispatchers.IO).also { it.changeMode("history", true) }
        val p = ChatPresenter(presenterActivity(), "test", "test", chat2)
        val session = mockk<ChatSession>(relaxed = true).also { field(p, "chatSession", it) }
        val bEntered = CountDownLatch(1); val bExit = CountDownLatch(1); val bCancelled = CountDownLatch(1)
        val blocking = AgentBlockingInference({ _, _ -> bEntered.countDown(); assertTrue(bExit.await(3, TimeUnit.SECONDS)); emptyMap() }, { bCancelled.countDown() })
        val job = launch(Dispatchers.IO) { chat2.run(blocking, AgentRequest("hello", sessionId = "history"), noTools) }
        field(p, "activeGeneration", job)
        try {
            assertTrue(bEntered.await(3, TimeUnit.SECONDS)); p.destroy(); assertTrue(bCancelled.await(3, TimeUnit.SECONDS))
            verify(exactly = 0) { session.release() }; bExit.countDown(); job.join(); verify(timeout = 3000, exactly = 1) { session.release() }
        } finally { bExit.countDown(); job.cancelAndJoin() }
        val service = ChatService(); val oldRel = CountDownLatch(1); val stopped = CountDownLatch(1); val marker = CountDownLatch(1); val newRel = AtomicBoolean(false)
        val prev = FakeSession("previous", releaser = { oldRel.countDown() }); val next = FakeSession("new-resident", releaser = { newRel.set(true) })
        val stale = FakeSession("stale", loader = { s -> try { service.beforeLoad(s) { s.releaseRequested.get() } } finally { stopped.countDown() } },
            releaser = { marker.countDown(); service.onNativeReleased(it, true) })
        service.beforeLoad(prev)
        val p2 = ChatPresenter(presenterActivity(), "Qwen3.5-0.8B", "test", integration(Dispatchers.IO)).also { field(it, "chatSession", stale) }
        p2.load()
        try {
            assertTrue(oldRel.await(3, TimeUnit.SECONDS)); p2.destroy()
            assertEquals(0L, marker.count); assertTrue(stale.releaseRequested.get())
            service.onNativeReleased(prev, true); service.beforeLoad(next)
            assertTrue(stopped.await(3, TimeUnit.SECONDS)); assertFalse(newRel.get())
        } finally { service.onNativeReleased(prev, true); service.onNativeReleased(next, true) }
    }
    @Test
    fun textOnlyGateOrdinaryPathAndRuntimeRestoreSafety() = runTest {
        Dispatchers.setMain(UnconfinedTestDispatcher(testScheduler))
        val chat = integration(StandardTestDispatcher(testScheduler)).also { it.changeMode("history", true) }
        val act = mockk<ChatActivity>(relaxed = true)
        val lc = LifecycleRegistry.createUnsafe(act).also { every { act.lifecycle } returns it; it.currentState = Lifecycle.State.RESUMED }
        mockkObject(ChatDataManager.Companion)
        val data = mockk<ChatDataManager>(relaxed = true).also { every { ChatDataManager.getInstance(any()) } returns it }
        val p = ChatPresenter(act, "test", "test", chat); val listener = mockk<ChatPresenter.GenerateListener>(relaxed = true)
        listOf(user("i").apply { imageUris = listOf(Uri.parse("content://test/i")) }, user("a").apply { audioUri = Uri.parse("content://test/a") },
            user("v").apply { videoUri = Uri.parse("content://test/v") }, user("<img>/local/i</img>"), user("<audio>/local/a</audio>")
        ).forEach { assertEquals(R.string.agent_text_only, p.requestGenerate(it, listener)["agent_rejected"]) }
        chat.restore("history", emptyList())
        assertEquals(R.string.agent_consent_required, p.requestGenerate(user("unauth"), listener)["agent_rejected"])
        verify(exactly = 0) { data.addChatData(any(), any()); listener.onGenerateStart() }
        val ordinary = integration(StandardTestDispatcher(testScheduler))
        val ordP = ChatPresenter(act, "test", "test", ordinary)
        val session = mockk<ChatSession>(relaxed = true).also { every { it.generate(any(), any(), any()) } returns hashMapOf("response" to "normal") }
        field(ordP, "chatSession", session); field(ordP, "sessionId", "ordinary")
        assertNull(ordP.requestGenerate(user("normal"), mockk(relaxed = true))["agent"])
        verify(exactly = 1) { session.generate("normal", any(), any()) }
        assertTrue(!ordinary.mode.value.agent && ordinary.mode.value.locked)
        lc.currentState = Lifecycle.State.DESTROYED
        val rtHistory = listOf(user("existing"), assistant("answer"))
        val rt = FakeSession("rt-id", rtHistory); val c1 = integration(StandardTestDispatcher(testScheduler))
        val p1 = ChatPresenter(presenterActivity(), "Qwen3.5-0.8B", "test", c1, sessionFactory = { a, _, _, _ -> assertFalse(a); rt })
        p1.restoreAgentMode(); assertTrue(c1.mode.value.canChange); assertSame(rt, p1.createSession()); assertFalse(c1.mode.value.canChange)
        assertSame(rt, p1.restoreCreatedSessionMode()); assertEquals(rtHistory, p1.getChatHistory()); rejected { p1.changeAgentMode(true) }
        val c2 = integration(StandardTestDispatcher(testScheduler)).also { it.changeMode("agent-id", true) }
        val reused = FakeSession("agent-id", rtHistory)
        val p2 = ChatPresenter(presenterActivity(), "Qwen3.5-0.8B", "test", c2, sessionFactory = { a, id, items, _ -> if (a) FakeSession(id!!, items.orEmpty()) else reused })
        p2.restoreAgentMode(); p2.createSession()
        assertNotSame(reused, p2.restoreCreatedSessionMode()); assertTrue(reused.releaseRequested.get() && p2.isAgentMode)
        val c3 = integration(StandardTestDispatcher(testScheduler)).also { it.changeMode("s", true) }
        val old = FakeSession("s"); val act3 = presenterActivity().also { it.intent.putExtra("chatSessionId", "s") }
        val p3 = ChatPresenter(act3, "Qwen3.5-0.8B", "test", c3, sessionFactory = { a, _, _, _ -> if (!a) throw IllegalStateException("fail") else old })
        p3.createSession(); rejected { p3.changeAgentMode(false) }; assertTrue(old.releaseRequested.get() && !p3.isAgentMode)
        val l3 = mockk<ChatPresenter.GenerateListener>(relaxed = true)
        assertEquals(true, p3.requestGenerate(user("blocked"), l3)["session_unavailable"]); verify(exactly = 0) { l3.onGenerateStart() }
    }
    @Implements(LlmSession::class, isInAndroidSdk = false)
    class NativeFreeLlmSession { companion object { @JvmStatic @Implementation fun __staticInitializer__() {} } }
    @Test
    @Config(shadows = [NativeFreeLlmSession::class])
    fun oldPresenterDestroyCannotReleaseSharedSessionAfterRuntimeOwnerTransfer() = runBlocking {
        Dispatchers.setMain(UnconfinedTestDispatcher())
        val session = mockk<LlmSession>(relaxed = true); val ready = AtomicBoolean(true)
        val entered = CountDownLatch(1); val finish = CountDownLatch(1); val oldCleanup = CountDownLatch(1); val released = CountDownLatch(1)
        every { session.sessionId } returns "shared-session"; every { session.getHistory() } returns emptyList()
        every { session.isModelLoaded() } answers { ready.get() }
        every { session.load() } answers { entered.countDown(); assertTrue(finish.await(3, TimeUnit.SECONDS)) }
        every { session.release() } answers { released.countDown() }
        val runtime = DefaultLlmRuntimeController
        val fields = listOf("activeSession", "activeOwner", "activeModelId", "activeUseAppConfig").associateWith { runtime.javaClass.getDeclaredField(it).apply { isAccessible = true } }
        val saved = fields.mapValues { it.value.get(runtime) }
        mockkObject(ServiceLocator, DefaultLlmRuntimeController, ServerEventManager.Companion)
        every { ServiceLocator.getLlmRuntimeController() } returns runtime; every { ServerEventManager.getInstance() } returns ServerEventManager()
        fields.getValue("activeSession").set(runtime, session); fields.getValue("activeOwner").set(runtime, null)
        fields.getValue("activeModelId").set(runtime, "Qwen3.5-0.8B"); fields.getValue("activeUseAppConfig").set(runtime, true)
        val old = ChatPresenter(presenterActivity(), "Qwen3.5-0.8B", "test"); val next = ChatPresenter(presenterActivity(), "Qwen3.5-0.8B", "test")
        val oldOwner = ChatPresenter::class.java.getDeclaredField("sessionOwner").apply { isAccessible = true }.get(old)
        var loading: Job? = null
        every { runtime.releaseSession(any(), any()) } answers {
            callOriginal(); if (firstArg<LlmSession?>() === session && secondArg<Any?>() === oldOwner && loading?.isCompleted == true) oldCleanup.countDown()
        }
        try {
            assertSame(session, old.createSession()); ready.set(false); old.load()
            loading = ChatPresenter::class.java.getDeclaredField("loadJob").apply { isAccessible = true }.get(old) as Job
            assertTrue(entered.await(3, TimeUnit.SECONDS)); ready.set(true); assertSame(session, next.createSession())
            old.destroy(); verify { runtime.releaseSession(session, oldOwner) }; verify(exactly = 0) { session.release() }
            finish.countDown(); loading?.join(); assertTrue(oldCleanup.await(3, TimeUnit.SECONDS)); verify(exactly = 0) { session.release() }
            next.destroy(); assertTrue(released.await(3, TimeUnit.SECONDS)); verify(exactly = 1) { session.release() }
        } finally { finish.countDown(); loading?.join(); fields.forEach { (n, f) -> f.set(runtime, saved[n]) } }
    }
    @Test
    fun leavingAgentRestoresContextUsageFailureUiAndToolStepPersistence() = runTest {
        Dispatchers.setMain(UnconfinedTestDispatcher(testScheduler))
        val disp = StandardTestDispatcher(testScheduler)
        val chat = integration(disp); val (act, p) = ui(chat)
        every { p.isAgentMode } answers { chat.mode.value.agent }
        val usage = MutableStateFlow(ContextUsageState(tokens = 18, limit = 8192))
        every { p.contextUsage } returns usage
        val counter = act.findViewById<TextView>(R.id.tv_context_usage)
        listOf(ContextUsageState(), ContextUsageState(limit = 8192), ContextUsageState(compressing = true), ContextUsageState(tokens = 7000, limit = 8192)).forEach { st ->
            chat.changeMode("history", true); usage.value = st; act.onLoadingChanged(false); assertEquals(View.GONE, counter.visibility)
            chat.changeMode("history", false); act.onLoadingChanged(false)
            assertEquals(if (st.visible || st.compressing) View.VISIBLE else View.GONE, counter.visibility)
            if (st.nearlyFull) assertEquals(MaterialColors.getColor(counter, androidx.appcompat.R.attr.colorError, counter.currentTextColor), counter.currentTextColor)
        }
        val (normOrig, normP) = ui(integration(disp)); val normAct = spyk(normOrig)
        every { normP.isAgentMode } returns false; coEvery { normP.changeAgentMode(false) } throws IllegalStateException("fail")
        ChatActivity::class.java.getDeclaredMethod("changeAgentMode", java.lang.Boolean.TYPE).apply { isAccessible = true }.invoke(normAct, false)
        verify { normAct.finish() }; assertTrue(normAct.isLoading && !normAct.findViewById<View>(R.id.btn_send).isEnabled)
        val agentAct = spyk(ui(integration(disp)).first)
        agentAct.onModelLoadFailed("fail"); assertTrue(agentAct.isLoading && !agentAct.findViewById<View>(R.id.btn_send).isEnabled)
        val menu = MenuBuilder(agentAct).also { agentAct.menuInflater.inflate(R.menu.menu_chat, it); agentAct.onPrepareOptionsMenu(it) }
        assertTrue(menu.findItem(R.id.agent_retry).isVisible); verify(exactly = 0) { agentAct.finish() }
        val chat2 = integration(disp).also { it.changeMode("orig", true) }
        val pAct = presenterActivity()
        val data = mockk<ChatDataManager>(relaxed = true).also { every { ChatDataManager.getInstance(any()) } returns it; every { it.getChatDataBySession(any()) } returns emptyList() }
        val saved = slot<ChatDataItem>()
        every { data.addChatData("orig", capture(saved)) } answers { assertNotSame(Looper.getMainLooper().thread, Thread.currentThread()); saved.captured.dbId = 42 }
        val p2 = ChatPresenter(pAct, "Qwen3.5-0.8B", "test", chat2).also { field(it, "sessionId", "other") }
        val st = AgentRunState(phase = AgentPhase.COMPLETED, answer = "<answer><answer>literal</answer></answer>", thinking = "private",
            steps = listOf(AgentStep(0, AgentStepKind.SEARCH, "page", detail = "secret query", status = AgentStepStatus.DONE, result = "secret body")))
        val snap = AgentTurnSnapshot("orig", "2026-11-23T12:00:00Z", "12:00", chat2.consent.state.value.revision, st)
        assertEquals(42L, p2.persistAgentTurn(snap).assistantId); assertEquals(42L, p2.persistAgentTurn(snap).assistantId)
        verify(exactly = 1) { data.addChatData("orig", any()) }
        val rec = chat2.store.toolStepsForSession("orig").single()
        assertEquals(42L, rec.assistantId); assertFalse(rec.toString().contains("secret query") || rec.toString().contains("secret body"))
        val ctx = ApplicationProvider.getApplicationContext<Application>(); val dbName = "agent-mig-${UUID.randomUUID()}.sqlite3"
        object : SQLiteOpenHelper(ctx, dbName, null, 1) {
            override fun onCreate(db: SQLiteDatabase) {
                db.execSQL("CREATE TABLE agentSessions(historyId TEXT PRIMARY KEY NOT NULL)")
                db.execSQL("CREATE TABLE agentMemories(content TEXT PRIMARY KEY NOT NULL,category TEXT NOT NULL,updatedAt INTEGER NOT NULL)")
                db.execSQL("CREATE TABLE agentSkills(name TEXT PRIMARY KEY NOT NULL,triggers TEXT NOT NULL,actionTemplate TEXT NOT NULL,updatedAt INTEGER NOT NULL)")
                db.execSQL("INSERT INTO agentMemories VALUES('keep tea','test',1)")
            }
            override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {}
        }.apply { writableDatabase; close() }
        val consent = AgentConsentController(disp); val store = SqliteAgentStore(ctx, consent, dbName).also(stores::add)
        assertEquals("keep tea", store.allMemories().single().content)
        val grant = consent.confirmEnable(networkAllowed = false, persistenceAllowed = false)
        store.setAgentSession("conv", true, grant.revision)
        assertTrue(store.saveToolSteps("conv", AgentToolStepRecord(7, "2026-11-23T12:00:00Z", AgentPhase.COMPLETED,
            listOf(AgentStoredStep(AgentStepKind.READ_PAGE, "raw", "private", AgentStepStatus.DONE))), grant.revision))
        assertFalse(store.saveMemory("blocked", "test", grant.revision)); store.close()
        val reopened = SqliteAgentStore(ctx, AgentConsentController(disp), dbName).also(stores::add)
        val restored = reopened.toolStepsForSession("conv").single()
        assertEquals("read_webpage", restored.steps.single().tool); assertFalse(restored.toString().contains("private"))
        reopened.clearToolSteps("conv"); assertTrue(reopened.toolStepsForSession("conv").isEmpty())
        assertEquals("keep tea", reopened.allMemories().single().content)
    }
    @Test
    fun sqliteStorePersistenceLimitsEvictionSqlSafetyAndConsent() = runTest {
        val ctx = ApplicationProvider.getApplicationContext<Application>()
        val consent = AgentConsentController(); val rev = consent.confirmEnable().revision
        val name = "agent-test-${UUID.randomUUID()}.sqlite3"; val disp = StandardTestDispatcher(testScheduler)
        var store = SqliteAgentStore(ctx, consent, name, disp, now = { 1234L })
        assertFalse(store.isAgentSession("first")); assertTrue(store.setAgentSession("first", true, rev)); assertFalse(store.isAgentSession("second"))
        assertTrue(store.saveMemory("我喜欢茶", "preference", rev))
        assertTrue(store.saveSkill(AgentSkill("发布", listOf("发布"), "先测试再发布"), rev)); store.close()
        store = SqliteAgentStore(ctx, consent, name, disp)
        assertTrue(store.isAgentSession("first")); assertEquals(AgentMemory("我喜欢茶", "preference", 1234), store.allMemories().single())
        assertEquals("先测试再发布", store.allSkills().single().actionTemplate)
        store.deleteMemory("我喜欢茶"); assertTrue(store.allMemories().isEmpty()); assertEquals(1, store.allSkills().size)
        store.deleteSkill("发布"); assertTrue(store.allSkills().isEmpty())
        store.setAgentSession("first", false, rev); assertFalse(store.isAgentSession("first")); store.close()
        var time = 0L
        val s2 = SqliteAgentStore(ctx, consent, "agent-test-${UUID.randomUUID()}.sqlite3", disp, now = { ++time })
        for (i in 0..34) { s2.saveMemory("memory $i", "fact", rev); s2.saveSkill(AgentSkill("skill $i", listOf("trigger"), "action $i"), rev) }
        assertEquals(30, s2.allMemories().size); assertEquals(30, s2.allSkills().size)
        assertFalse(s2.allMemories().any { it.content == "memory 0" }); assertFalse(s2.allSkills().any { it.name == "skill 0" })
        s2.saveMemory("memory 20", "preference", rev)
        assertEquals("memory 20", s2.allMemories().first().content); assertEquals("preference", s2.allMemories().first().category); assertEquals(30, s2.allMemories().size)
        s2.saveMemory("x".repeat(500), "", rev)
        s2.saveSkill(AgentSkill("y".repeat(100), (1..20).map { "trigger $it" }, "z".repeat(600)), rev)
        assertEquals(168, s2.allMemories().first().content.length); assertEquals(64, s2.allSkills().first().name.length)
        assertEquals(350, s2.allSkills().first().actionTemplate.length); assertEquals(8, s2.allSkills().first().triggers.size)
        s2.clearMemories(); assertTrue(s2.allMemories().isEmpty()); assertFalse(s2.allSkills().isEmpty())
        s2.clearSkills(); assertTrue(s2.allSkills().isEmpty())
        val inject = "'); DROP TABLE agentSkills; --"
        assertTrue(s2.saveMemory(inject, "fact", rev)); assertTrue(s2.saveSkill(AgentSkill("name'", listOf("a\nb", "a\nb"), "action"), rev))
        assertEquals(inject, s2.allMemories().single().content); assertEquals(listOf("a b"), s2.allSkills().single().triggers)
        s2.deleteMemory(inject); assertTrue(s2.allMemories().isEmpty()); assertEquals(1, s2.allSkills().size); s2.close()
        val c2 = AgentConsentController()
        val s3 = SqliteAgentStore(ctx, c2, "agent-test-${UUID.randomUUID()}.sqlite3", disp)
        val skill = AgentSkill("name", listOf("trigger"), "action")
        assertFalse(s3.saveMemory("no", "fact", 0)); assertFalse(s3.saveSkill(skill, 0)); assertFalse(s3.setAgentSession("first", true, 0))
        val noPersist = c2.confirmEnable(persistenceAllowed = false).revision
        assertFalse(s3.saveMemory("no", "fact", noPersist)); assertFalse(s3.saveSkill(skill, noPersist))
        val r2 = c2.confirmEnable().revision
        assertTrue(s3.saveMemory("saved", "fact", r2)); assertTrue(s3.saveSkill(skill, r2))
        c2.disable(); assertFalse(s3.saveMemory("no", "fact", r2)); assertFalse(s3.saveSkill(skill, r2))
        c2.confirmEnable(); assertFalse(s3.saveMemory("stale", "fact", r2))
        assertEquals(listOf("saved"), s3.allMemories().map { it.content })
        s3.clearAll(); assertTrue(s3.allMemories().isEmpty() && s3.allSkills().isEmpty()); s3.close()
    }
}
