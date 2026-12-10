package com.alibaba.mnnllm.android.chat.agent

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.*
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.util.UUID

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [26], application = android.app.Application::class)
@OptIn(ExperimentalCoroutinesApi::class)
class SqliteAgentStoreTest {
    private val ctx: Context get() = ApplicationProvider.getApplicationContext()

    @Test
    fun `reopening persistence limits eviction and SQL parameter safety`() = runTest {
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
    }

    @Test
    fun `no memory or skill write is possible without current persistence consent`() = runTest {
        val consent = AgentConsentController()
        val store = SqliteAgentStore(ctx, consent, "agent-test-${UUID.randomUUID()}.sqlite3", StandardTestDispatcher(testScheduler))
        val skill = AgentSkill("name", listOf("trigger"), "action")
        assertFalse(store.saveMemory("not saved", "fact", 0)); assertFalse(store.saveSkill(skill, 0)); assertFalse(store.setAgentSession("first", true, 0))
        val noPersist = consent.confirmEnable(persistenceAllowed = false).revision
        assertFalse(store.saveMemory("not saved", "fact", noPersist)); assertFalse(store.saveSkill(skill, noPersist))
        val rev = consent.confirmEnable().revision
        assertTrue(store.saveMemory("saved", "fact", rev)); assertTrue(store.saveSkill(skill, rev))
        consent.disable(); assertFalse(store.saveMemory("not saved", "fact", rev)); assertFalse(store.saveSkill(skill, rev))
        consent.confirmEnable(); assertFalse(store.saveMemory("stale consent", "fact", rev))
        assertEquals(listOf("saved"), store.allMemories().map { it.content })
        store.clearAll(); assertTrue(store.allMemories().isEmpty()); assertTrue(store.allSkills().isEmpty()); store.close()
    }
}
