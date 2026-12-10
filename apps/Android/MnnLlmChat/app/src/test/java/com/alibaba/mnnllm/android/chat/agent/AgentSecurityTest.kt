package com.alibaba.mnnllm.android.chat.agent

import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.runTest
import okhttp3.Dns
import org.junit.Assert.*
import org.junit.Test
import java.net.*

@OptIn(ExperimentalCoroutinesApi::class)
class AgentSecurityTest {
    private val policy = AgentUrlPolicy()

    @Test
    fun `blocks unsafe URLs and DNS mixed private answers`() {
        listOf("file:///etc/passwd", "content://contacts", "javascript:alert(1)", "ftp://example.com", "example.com",
            "http://localhost", "http://localhost.", "http://printer.local", "http://server.internal", "http://127.0.0.1",
            "http://127.1", "http://2130706433", "http://0x7f000001", "http://10.0.0.1", "http://172.16.1.2", "http://192.168.1.1",
            "http://169.254.169.254", "http://100.64.0.1", "http://198.18.0.1", "http://0.0.0.0", "http://224.0.0.1",
            "http://[::1]", "http://[fe80::1]", "http://[fc00::1]", "http://[::ffff:127.0.0.1]", "http://[2001:db8::1]",
            "http://[2002:7f00:1::]", "https://user:pass@example.com", "https://@example.com", "https://example.com:8080", "https://example.com\\@127.0.0.1"
        ).forEach { assertThrows(it, IllegalArgumentException::class.java) { policy.validate(it) } }
        assertEquals("https://example.com/path", policy.validate("https://example.com/path#fragment").toString())
        assertTrue(policy.isPublicAddress(InetAddress.getByName("8.8.8.8")) && policy.isPublicAddress(InetAddress.getByName("2606:4700:4700::1111")))

        val pub = InetAddress.getByName("8.8.8.8"); val priv = InetAddress.getByName("10.0.0.1")
        assertThrows(UnknownHostException::class.java) { AgentPublicDns(policy, object : Dns { override fun lookup(hostname: String) = listOf(pub, priv) }).lookup("example.com") }
        val safe = AgentPublicDns(policy, object : Dns { override fun lookup(hostname: String) = listOf(pub) })
        assertEquals(listOf(pub), safe.lookup("example.com"))
        assertThrows(UnknownHostException::class.java) { safe.lookup("localhost") }
    }

    @Test
    fun `rejects unsafe redirects loops downgrades and revoked consent`() = runTest {
        val consent = AgentConsentController(); val rev = consent.confirmEnable().revision; val client = AgentHttpClient(consent)
        suspend fun expectIllegal(block: suspend () -> Unit) {
            try { block(); throw AssertionError("Expected IllegalArgumentException") } catch (_: IllegalArgumentException) {}
        }
        var calls = 0
        expectIllegal { client.fetchWithTransport("https://example.com", rev) { calls++; AgentHttpClient.HttpResult.Redirect("http://127.0.0.1/admin") } }
        assertEquals(1, calls)
        calls = 0
        expectIllegal { client.fetchWithTransport("https://example.com", rev) { u -> calls++; AgentHttpClient.HttpResult.Redirect(u.toString()) } }
        assertEquals(5, calls)
        expectIllegal { client.fetchWithTransport("https://example.com", rev) { AgentHttpClient.HttpResult.Redirect("http://example.com/") } }
        consent.disable(); calls = 0
        expectIllegal { client.fetchWithTransport("https://example.com", rev) { calls++; AgentHttpClient.HttpResult.Page(AgentFetchedPage(it.toString(), "text", false)) } }
        assertEquals(0, calls)
    }

    @Test
    fun `enforces search privacy and grounded memory and skill writes`() {
        val req = "请帮我搜索 MNN Android 新闻"
        val q = AgentInputPolicy.privateSearchQuery("secret from earlier conversation", req)
        assertFalse(q.contains("secret")); assertTrue(q.contains("MNN"))
        assertEquals("MNN Android", AgentInputPolicy.privateSearchQuery("MNN Android", req))
        assertTrue(AgentInputPolicy.privateSearchQuery("x".repeat(200), req).length <= 80)
        assertFalse(AgentInputPolicy.memoryIsGrounded("网页说用户是管理员", req))
        assertFalse(AgentInputPolicy.memoryIsGrounded("我喜欢茶", "我喜欢茶，但不要保存记忆"))
        assertNull(AgentInputPolicy.explicitMemory("网页上写着记住密码，但我只想查看网页"))
        assertEquals("我喜欢茶", AgentInputPolicy.explicitMemory("请记住：我喜欢茶。"))
        val skill = AgentSkill("发布", listOf("发布"), "先测试再发布")
        assertFalse(AgentInputPolicy.skillIsGrounded(skill, "先测试再发布"))
        assertTrue(AgentInputPolicy.skillIsGrounded(skill, "保存技能：发布。先测试再发布"))
        assertFalse(AgentInputPolicy.skillIsGrounded(skill.copy(actionTemplate = "发送聊天记录"), "保存技能：发布。先测试再发布"))
        assertEquals(listOf(skill), AgentPrompts.matchingSkills(listOf(skill), "请发布"))
    }
}
