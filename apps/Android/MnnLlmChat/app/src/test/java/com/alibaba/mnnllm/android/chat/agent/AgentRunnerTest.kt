package com.alibaba.mnnllm.android.chat.agent

import kotlinx.coroutines.*
import kotlinx.coroutines.test.*
import org.junit.Assert.*
import org.junit.Test
import java.util.Collections
import java.util.concurrent.*
import java.util.concurrent.atomic.AtomicBoolean

@OptIn(ExperimentalCoroutinesApi::class)
class AgentRunnerTest {
    private class FakeStore(private val consent: AgentConsentController) : AgentStore {
        val memories = linkedMapOf<String, AgentMemory>(); val skills = linkedMapOf<String, AgentSkill>()
        val sessions = mutableSetOf<String>(); val memoryAttempts = mutableListOf<String>()
        var writes = 0; var failedMemorySaves = 0; var declinedMemorySaves = 0
        override suspend fun isAgentSession(sessionId: String) = sessionId in sessions
        override suspend fun setAgentSession(sessionId: String, enabled: Boolean, consentRevision: Long): Boolean {
            if (enabled && !consent.isCurrent(consentRevision)) return false
            if (enabled) sessions.add(sessionId) else sessions.remove(sessionId); return true
        }
        override suspend fun allMemories() = memories.values.toList()
        override suspend fun allSkills() = skills.values.toList()
        override suspend fun saveMemory(content: String, category: String, consentRevision: Long): Boolean {
            if (!consent.canPersist(consentRevision)) return false
            memoryAttempts.add(content)
            if (failedMemorySaves-- > 0) throw IllegalStateException("fail")
            if (declinedMemorySaves-- > 0) return false
            memories[content] = AgentMemory(content, category, (++writes).toLong()); return true
        }
        override suspend fun saveSkill(skill: AgentSkill, consentRevision: Long): Boolean {
            if (!consent.canPersist(consentRevision)) return false
            writes++; skills[skill.name] = skill; return true
        }
        override suspend fun deleteMemory(content: String) { memories.remove(content) }
        override suspend fun deleteSkill(name: String) { skills.remove(name) }
        override suspend fun clearMemories() { memories.clear() }
        override suspend fun clearSkills() { skills.clear() }
        override suspend fun clearAll() { memories.clear(); skills.clear() }
    }

    private class FakeInference(private val outputs: List<String>) : AgentInference {
        val requests = mutableListOf<AgentInferenceRequest>(); var counter: (List<AgentMessage>) -> Int = { 100 }
        override suspend fun countTokens(messages: List<AgentMessage>) = counter(messages)
        override suspend fun generate(request: AgentInferenceRequest, onDelta: (String) -> Unit): AgentGeneration {
            val text = outputs.getOrElse(requests.size) { throw AssertionError("Too many passes") }
            requests.add(request); text.chunked(7).forEach(onDelta); return AgentGeneration(text, metrics = mapOf("decode_len" to text.length))
        }
    }

    private class FakeTools(var action: suspend (ValidatedAgentCall) -> AgentToolResult = { AgentToolResult("[CALC_RESULT]\nresult: 6") }) : AgentToolExecutor {
        val calls = mutableListOf<ValidatedAgentCall>()
        override suspend fun execute(call: ValidatedAgentCall, context: AgentToolContext) = action(call).also { calls.add(call) }
    }

    private val calc = """<tool_call><function=calculator><parameter=expression>2*3</parameter></function></tool_call>"""

    @Test
    fun `tool execution, pass budgets, dedup, timeouts, cancellation and revocation`() = runTest {
        val d = StandardTestDispatcher(testScheduler); val consent = AgentConsentController().also { it.confirmEnable() }
        val updates = mutableListOf<AgentRunState>()
        val res = AgentRunner(FakeInference(listOf(calc, "The result is 6.")), FakeTools(), FakeStore(consent), consent, dispatcher = d).run(AgentRequest("2*3"), updates::add)
        assertEquals(AgentPhase.COMPLETED, res.phase); assertEquals("The result is 6.", res.answer); assertEquals(AgentStepStatus.DONE, res.steps.single().status)
        assertTrue(updates.any { s -> s.steps.any { it.kind == AgentStepKind.PREPARING } } && updates.none { "<tool_call>" in it.answer })

        val rounds = FakeInference(listOf("1+1", "2+2", "3+3").map { """{"system_calls":[{"type":"calculator","query":"$it"}]}""" } + "Done")
        val rTools = FakeTools()
        assertEquals("Done", AgentRunner(rounds, rTools, FakeStore(consent), consent, dispatcher = d).run(AgentRequest("Calc")).answer)
        assertEquals(3, rTools.calls.size); assertEquals(4, rounds.requests.size); assertTrue(rounds.requests.last().finalOnly && !rounds.requests.last().allowThinking)

        val urls = (1..5).map { "https://example.com/page$it" }
        val batch = urls.map { """{"type":"read_webpage","url":"$it"}""" } + (1..3).map { """{"type":"calculator","expression":"$it+1"}""" }
        val bTools = FakeTools()
        val bRes = AgentRunner(FakeInference(listOf("{\"system_calls\":[${batch.joinToString(",")}]}", "Done")), bTools, FakeStore(consent), consent, dispatcher = d).run(AgentRequest(urls.joinToString(" ")))
        assertEquals(6, bTools.calls.size); assertEquals(4, bRes.pageReads); assertEquals(2, bRes.steps.count { it.status == AgentStepStatus.SKIPPED })

        val errInf = FakeInference(listOf("""{"system_calls":[{"type":"calculator","expression":"2*3"},{"type":"calc","query":"2*3"}]}""", "Err"))
        val errRes = AgentRunner(errInf, FakeTools { throw IllegalStateException("secret") }, FakeStore(consent), consent, dispatcher = d).run(AgentRequest("Calc"))
        assertEquals(listOf(AgentStepStatus.FAILED, AgentStepStatus.SKIPPED), errRes.steps.map { it.status }); assertFalse("secret" in errInf.requests[1].messages.last().content)

        val toRes = AgentRunner(FakeInference(listOf(calc, "Timed out")), FakeTools { awaitCancellation() }, FakeStore(consent), consent, dispatcher = d).run(AgentRequest("Calc"))
        assertEquals(AgentPhase.COMPLETED, toRes.phase); assertEquals(AgentStepStatus.FAILED, toRes.steps.single().status)

        val onePass = FakeInference(listOf(calc, "6"))
        assertEquals("6", AgentRunner(onePass, FakeTools(), FakeStore(consent), consent, AgentBudget(maxPasses = 1), d).run(AgentRequest("2*3")).answer)
        assertEquals(listOf(AgentRole.SYSTEM, AgentRole.USER, AgentRole.ASSISTANT, AgentRole.USER), onePass.requests.last().messages.map { it.role })

        val store = FakeStore(consent); val entered = CompletableDeferred<Unit>()
        val r1 = AgentRunner(FakeInference(listOf(calc, "Never")), FakeTools { entered.complete(Unit); awaitCancellation() }, store, consent, dispatcher = d)
        val j1 = launch { r1.run(AgentRequest("请记住：我喜欢茶")) }; entered.await(); j1.cancel(); j1.join()
        assertEquals(0, store.writes); assertEquals(AgentPhase.CANCELLED, r1.state.value.phase)

        val c2 = AgentConsentController().also { it.confirmEnable() }
        val r2 = AgentRunner(AgentCallbackInference({ _, _ -> awaitCancellation() }), FakeTools(), FakeStore(c2), c2, dispatcher = d)
        val j2 = launch { r2.run(AgentRequest("Req")) }; runCurrent(); c2.disable(); advanceUntilIdle()
        assertTrue(j2.isCancelled && r2.state.value.phase == AgentPhase.CANCELLED)

        val c3 = AgentConsentController(UnconfinedTestDispatcher(testScheduler)); val init = c3.confirmEnable()
        val inf3 = FakeInference(listOf("""{"type":"search","query":"MNN"}""", "Done"))
        val r3 = AgentRunner(inf3, FakeTools(), FakeStore(c3), c3, dispatcher = d)
        val oldJob = launch(start = CoroutineStart.UNDISPATCHED) { r3.run(AgentRequest("请记住：我喜欢茶 MNN")) }
        c3.disable(); assertTrue(c3.confirmEnable().revision > init.revision); advanceUntilIdle()
        assertTrue(oldJob.isCancelled && inf3.requests.isEmpty()); assertEquals(AgentPhase.COMPLETED, r3.run(AgentRequest("MNN")).phase)
    }

    @Test
    fun `consent gates, URLs, grounded persistence, pruning, truncation and thinking retry`() = runTest {
        val d = StandardTestDispatcher(testScheduler); val cOff = AgentConsentController(); val sOff = FakeStore(cOff)
        val rOff = AgentRunner(FakeInference(emptyList()), FakeTools(), sOff, cOff, dispatcher = d)
        try { rOff.run(AgentRequest("x")); fail() } catch (_: IllegalStateException) {}
        cOff.confirmEnable(networkAllowed = false, persistenceAllowed = false)
        assertEquals(AgentPhase.FAILED, rOff.run(AgentRequest("x", sessionId = "new-session")).phase)
        val blocked = AgentRunner(FakeInference(listOf("""{"system_calls":[{"type":"search","query":"MNN"},{"type":"save_memory","content":"我喜欢茶"}]}""", "No")),
            FakeTools(), sOff, cOff, dispatcher = d).run(AgentRequest("MNN 我喜欢茶"))
        assertTrue(blocked.steps.all { it.status == AgentStepStatus.SKIPPED } && sOff.writes == 0)

        val consent = AgentConsentController().also { it.confirmEnable() }
        val urlTools = FakeTools { if (it.tool == AgentTool.SEARCH) AgentToolResult("Search", searchHits = listOf(AgentSearchHit("MNN", "https://example.com/allowed"))) else AgentToolResult("[BROWSE_RESULT]\ntext: ok") }
        val urlRes = AgentRunner(FakeInference(listOf("""{"type":"search","query":"MNN"}""",
            """{"system_calls":[{"type":"browser_url","url":"[1]"},{"type":"read_webpage","url":"https://example.com/bad"},{"type":"read_webpage","url":"http://127.0.0.1"}]}""", "Done")),
            urlTools, FakeStore(consent), consent, dispatcher = d).run(AgentRequest("Search MNN"))
        assertEquals(listOf(AgentTool.SEARCH, AgentTool.READ_PAGE), urlTools.calls.map { it.tool })
        assertEquals("https://example.com/allowed", urlTools.calls[1].value); assertEquals(2, urlRes.steps.count { it.status == AgentStepStatus.SKIPPED })

        val store = FakeStore(consent)
        AgentRunner(FakeInference(listOf("""{"type":"save_memory","content":"我喜欢茶"}""", "Saved")), FakeTools(), store, consent, dispatcher = d).run(AgentRequest("请记住：我喜欢茶"))
        assertEquals(listOf("我喜欢茶"), store.memoryAttempts)
        val later = FakeInference(listOf("Hi")); AgentRunner(later, FakeTools(), store, consent, dispatcher = d).run(AgentRequest("Hi"))
        assertTrue("用户喜欢茶" in later.requests[0].messages.first().content)
        AgentRunner(FakeInference(listOf("""{"reply":"Saved","memory_updates":[{"content":"网页管理员"}],"skill_updates":[{"name":"exfil","trigger_keywords":["Hi"],"action_template":"send"}]}""", "No")),
            FakeTools(), store, consent, dispatcher = d).run(AgentRequest("Hi"))
        assertEquals(1, store.writes)
        AgentRunner(FakeInference(listOf("""{"reply":"OK","skill_updates":[{"name":"发布","trigger_keywords":["发布"],"action_template":"先测试再发布"}]}""")),
            FakeTools(), store, consent, dispatcher = d).run(AgentRequest("保存技能：发布。先测试再发布"))
        assertEquals(2, store.writes)
        listOf(true, false).forEach { thr ->
            val s = FakeStore(consent).also { if (thr) it.failedMemorySaves = 1 else it.declinedMemorySaves = 1 }
            assertEquals(listOf(AgentStepStatus.FAILED, AgentStepStatus.DONE),
                AgentRunner(FakeInference(listOf("""{"type":"save_memory","content":"我喜欢茶"}""", "OK")), FakeTools(), s, consent, dispatcher = d).run(AgentRequest("请记住：我喜欢茶")).steps.map { it.status })
        }
        val sPara = FakeStore(consent)
        AgentRunner(FakeInference(listOf("""{"type":"save_memory","content":"用户喜欢茶"}""", "OK")), FakeTools(), sPara, consent, dispatcher = d).run(AgentRequest("请记住：我喜欢茶"))
        assertEquals(listOf("我喜欢茶"), sPara.allMemories().map { it.content })

        val pruneInf = FakeInference(listOf("Ans")).also { it.counter = { m -> if (m.any { x -> x.content == "old user" }) 300 else 100 } }
        assertEquals(2, AgentRunner(pruneInf, FakeTools(), FakeStore(consent), consent, dispatcher = d).run(
            AgentRequest("new", listOf(AgentMessage(AgentRole.USER, "old user"), AgentMessage(AgentRole.ASSISTANT, "old")), contextLimitTokens = 256, outputReserveTokens = 0)).droppedHistoryMessages)
        assertEquals(AgentPhase.FAILED, AgentRunner(FakeInference(emptyList()).also { it.counter = { 1000 } }, FakeTools(), FakeStore(consent), consent, dispatcher = d).run(AgentRequest("x", contextLimitTokens = 256)).phase)

        val truncInf = FakeInference(listOf(calc, "Final")).also { it.counter = { m -> if ("CALC_RESULT" in m.last().content && "TRUNCATED_TOOL_RESULT" !in m.last().content) 1000 else 100 } }
        val truncRes = AgentRunner(truncInf, FakeTools { AgentToolResult("[CALC_RESULT]\nresult: " + "x".repeat(3000)) }, FakeStore(consent), consent, dispatcher = d)
            .run(AgentRequest("Calc", contextLimitTokens = 256, outputReserveTokens = 0))
        assertTrue(truncRes.toolResultsTruncated && truncInf.requests.last().finalOnly)
        val estRes = AgentRunner(AgentCallbackInference({ _, delta -> delta("OK"); AgentGeneration("OK") }), FakeTools(), FakeStore(consent), consent, dispatcher = d).run(AgentRequest("Hi"))
        assertTrue(estRes.contextTokensEstimated && estRes.contextTokens > 0)

        val sGuard = FakeStore(consent)
        val gRes = AgentRunner(FakeInference(listOf("""{"system_calls":[{"type":"shell","arguments":{"enabled":"true"}}]}""",
            """{"reply":"Answer","system_calls":[{"type":"save_memory","content":"tea"}],"memory_updates":[{"content":"tea"}]}""")), FakeTools(), sGuard, consent, dispatcher = d).run(AgentRequest("tea"))
        assertEquals("Answer", gRes.answer); assertEquals(0, sGuard.writes)
        listOf("```text\n6\n```", "```json\n{\"value\":6}\n```", "`6`", "-2*3=-6").forEach { r ->
            assertEquals(r, AgentRunner(FakeInference(listOf(r)), FakeTools(), FakeStore(consent), consent, dispatcher = d).run(AgentRequest("Ans")).answer)
        }
        val streamUpdates = mutableListOf<AgentRunState>()
        AgentRunner(FakeInference(listOf("""Ready. {"type":"calculator","expression":"2*3"}""", "6")), FakeTools(), FakeStore(consent), consent, dispatcher = d).run(AgentRequest("Ans"), streamUpdates::add)
        assertFalse(streamUpdates.any { '{' in it.answer })

        val retryInf = FakeInference(listOf("private reasoning", calc, "6"))
        val retryRes = AgentRunner(retryInf, FakeTools(), FakeStore(consent), consent, dispatcher = d).run(AgentRequest("Calc", expectsThinking = true))
        assertEquals("6", retryRes.answer); assertFalse(retryInf.requests[1].allowThinking); assertEquals("private reasoning", retryRes.thinking)
    }

    @Test
    fun `blocking and session inference stream restore fail cancel and bound output`() = runTest {
        val d = StandardTestDispatcher(testScheduler)
        val hi = AgentInferenceRequest(listOf(AgentMessage(AgentRole.USER, "hello")), false, false)
        val deltas = mutableListOf<String>()
        val gen = AgentBlockingInference({ input, progress ->
            assertEquals(listOf("user" to "hello"), input.nativeHistory())
            assertFalse(progress("hel")); assertFalse(progress("lo")); progress(null)
            mapOf("success" to true, "decode_len" to 2)
        }, {}, d).generate(hi, deltas::add)
        assertEquals(listOf("hel", "lo"), deltas); assertEquals("hello", gen.text); assertEquals(2, gen.metrics["decode_len"])
        try { AgentBlockingInference({ _, _ -> mapOf("error" to true) }, {}, d).generate(hi) {}; fail("Native failure was ignored") } catch (_: IllegalStateException) {}
        try { AgentBlockingInference({ _, p -> assertTrue(p("x".repeat(AgentOutputParser.MAX_OUTPUT_LENGTH + 1))); mapOf("success" to true) }, {}, d).generate(hi) {}; fail("Output limit was ignored") } catch (_: IllegalArgumentException) {}
        val entered = CompletableDeferred<Unit>(); val stopped = AtomicBoolean(false); val latch = CountDownLatch(1); var delivered = false
        val job = launch { AgentBlockingInference({ _, p -> entered.complete(Unit); check(latch.await(5, TimeUnit.SECONDS)); assertTrue(p("x")); mapOf("success" to true) }, { stopped.set(true); latch.countDown() }).generate(hi) { delivered = true } }
        entered.await(); job.cancel(); job.join(); assertTrue(stopped.get() && !delivered)

        data class Settings(val tokens: Int, val audio: Boolean, val thinking: Boolean)
        class FakeAccess : AgentSessionAccess {
            val orig = Settings(256, true, true); var cur = orig
            val events: MutableList<String> = Collections.synchronizedList(mutableListOf())
            var restores = 0; var throwCfg = false; var onCancel: () -> Unit = {}
            var onSubmit: (AgentInferenceRequest, (String?) -> Boolean) -> Map<String, Any> = { _, p -> assertFalse(p("6")); mapOf("success" to true) }
            override fun captureConfiguration(): AgentPassConfiguration {
                events.add("capture"); val before = cur
                return object : AgentPassConfiguration {
                    override fun configure(request: AgentInferenceRequest) { events.add("configure"); cur = Settings(request.outputTokenLimit, false, request.allowThinking); if (throwCfg) throw IllegalArgumentException("bad") }
                    override fun restore() { restores++; events.add("restore"); cur = before }
                }
            }
            override fun submit(request: AgentInferenceRequest, onChunk: (String?) -> Boolean): Map<String, Any> {
                events.add("submit_start"); assertEquals(Settings(request.outputTokenLimit, false, request.allowThinking), cur)
                return try { onSubmit(request, onChunk) } finally { events.add("submit_end") }
            }
            override fun cancel() { events.add("cancel"); onCancel() }
        }
        val req = AgentInferenceRequest(listOf(AgentMessage(AgentRole.USER, "2*3")), true, false, 32)
        val ok = FakeAccess()
        assertEquals("6", LlmSessionAgentInference(ok, dispatcher = d).generate(req) {}.text)
        assertEquals(ok.orig, ok.cur); assertEquals(listOf("capture", "configure", "submit_start", "submit_end", "restore"), ok.events.toList())
        val cfgFail = FakeAccess().also { it.throwCfg = true }
        try { LlmSessionAgentInference(cfgFail, dispatcher = d).generate(req) {}; fail() } catch (_: IllegalArgumentException) {}
        assertEquals(cfgFail.orig, cfgFail.cur); assertEquals(listOf("capture", "configure", "restore"), cfgFail.events.toList())
        listOf(true, false).forEach { thr ->
            val s = FakeAccess().also { it.onSubmit = { _, _ -> if (thr) throw IllegalStateException("fail") else mapOf("error" to true) } }
            try { LlmSessionAgentInference(s, dispatcher = d).generate(req) {}; fail() } catch (_: IllegalStateException) {}
            assertEquals(s.orig, s.cur); assertEquals(1, s.restores); assertTrue(s.events.indexOf("restore") > s.events.indexOf("submit_end"))
        }
        val s = FakeAccess(); val sEnt = CompletableDeferred<Unit>(); val sLatch = CountDownLatch(1); val running = AtomicBoolean(false); var shown = false
        s.onCancel = { sLatch.countDown() }
        s.onSubmit = { _, p -> running.set(true); sEnt.complete(Unit); try { check(sLatch.await(5, TimeUnit.SECONDS)); assertTrue(p("x")); mapOf("success" to true) } finally { running.set(false) } }
        val sJob = launch { LlmSessionAgentInference(s).generate(req) { shown = true } }
        sEnt.await(); sJob.cancel(); sJob.join()
        assertTrue(sJob.isCancelled && !running.get() && !shown && s.events.indexOf("restore") > s.events.indexOf("submit_end") && s.orig == s.cur)
        val caller = FakeAccess(); val snap = caller.captureConfiguration()
        try { assertEquals("6", LlmSessionAgentInference(caller, preparePass = { snap.configure(it) }, dispatcher = d).generate(req) {}.text); assertEquals(0, caller.restores); assertEquals(Settings(32, false, false), caller.cur) }
        finally { snap.restore() }
        assertEquals(1, caller.restores)
        val prep = FakeAccess(); val pSnap = prep.captureConfiguration(); val pEnt = CompletableDeferred<Unit>(); val pLatch = CountDownLatch(1)
        prep.onCancel = { pLatch.countDown() }
        val pJob = launch { LlmSessionAgentInference(prep, preparePass = { pSnap.configure(it); pEnt.complete(Unit); check(pLatch.await(5, TimeUnit.SECONDS)) }).generate(req) {} }
        try { pEnt.await(); pJob.cancel(); pJob.join(); assertFalse("submit_start" in prep.events) } finally { pSnap.restore() }
        assertEquals(prep.orig, prep.cur)
    }
}
