package com.alibaba.mnnllm.android.chat.agent

import kotlinx.coroutines.runBlocking
import okhttp3.*
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.ResponseBody.Companion.toResponseBody
import okio.Buffer
import org.junit.Assert.*
import org.junit.Test
import java.io.IOException

class AgentHttpClientTest {
    private val consent = AgentConsentController()
    private val rev = runBlocking { consent.confirmEnable().revision }
    private val client = AgentHttpClient(consent)
    private val url = "https://example.com/".toHttpUrl()
    private fun resp(body: ResponseBody, code: Int = 200) = Response.Builder().request(Request.Builder().url(url).build()).protocol(Protocol.HTTP_1_1).code(code).message("test").body(body).build()

    @Test
    fun `response reader enforces size limits content types HTTP status and cancellation`() {
        val bytes = ByteArray(AgentHttpClient.MAX_RESPONSE_BYTES + 1) { 'x'.code.toByte() }
        assertThrows(IllegalArgumentException::class.java) { client.readResponse(resp(bytes.toResponseBody("text/html".toMediaType())), url, rev) { true } }
        val unknownLen = object : ResponseBody() {
            override fun contentType() = "text/html".toMediaType()
            override fun contentLength() = -1L
            override fun source() = Buffer().write(bytes)
        }
        assertThrows(IllegalArgumentException::class.java) { client.readResponse(resp(unknownLen), url, rev) { true } }

        val ok = client.readResponse(resp("<body>测试</body>".toResponseBody("text/html; charset=utf-8".toMediaType())), url, rev) { true }
        assertEquals("<body>测试</body>", (ok as AgentHttpClient.HttpResult.Page).page.text)
        assertThrows(IllegalArgumentException::class.java) { client.readResponse(resp(ByteArray(8).toResponseBody("application/octet-stream".toMediaType())), url, rev) { true } }
        assertThrows(IOException::class.java) { client.readResponse(resp("text".toResponseBody("text/plain".toMediaType()), 403), url, rev) { true } }
        assertThrows(IOException::class.java) { client.readResponse(resp("text".toResponseBody("text/plain".toMediaType())), url, rev) { false } }
    }
}
