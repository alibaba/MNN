package com.alibaba.mnnllm.android.chat

import com.alibaba.mnnllm.android.chat.model.ChatDataItem
import com.alibaba.mnnllm.android.chat.chatlist.ChatViewHolders
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

@RunWith(RobolectricTestRunner::class)
class ChatSimpleTest {

    @Test
    fun `test ChatDataItem basic creation`() {
        // Given
        val time = "2024-01-01 10:00:00"
        val type = ChatViewHolders.USER
        val text = "Hello, world!"
        
        // When
        val chatDataItem = ChatDataItem(time, type, text)
        
        // Then
        assertEquals(time, chatDataItem.time)
        assertEquals(type, chatDataItem.type)
        assertEquals(text, chatDataItem.text)
        assertEquals(text, chatDataItem.displayText)
        assertFalse(chatDataItem.loading)
        assertTrue(chatDataItem.showThinking)
    }

    @Test
    fun `test assistant answer streaming legacy history and normalization`() {
        val body = "完整回答\n保留正文。"; val input = "<answer>$body</answer>"
        for (split in 0..input.length) {
            val p = GenerateResultProcessor().apply { generateBegin() }
            val item = ChatDataItem(ChatViewHolders.ASSISTANT).apply { loading = true }
            var prev = 0
            for (end in listOf(split, input.length)) {
                p.process(input.substring(prev, end))
                item.thinkingText = p.getThinkingContent(); item.displayText = p.getNormalOutput(); item.text = p.getRawResult()
                assertEquals("split=$split end=$end", body.take((end - "<answer>".length).coerceIn(0, body.length)), item.displayText)
                assertEquals(input.substring(0, end), item.text); prev = end
            }
            p.process(null); item.displayText = p.getNormalOutput(); item.loading = false
            assertEquals(body, item.displayText); assertEquals(input, item.text)
            val h = ChatDataItem(item.time, item.type, item.text).apply { displayText = item.displayText }
            assertEquals(body, h.displayText); assertEquals(input, h.text)
        }
        val nested = "\n正文 <answer>字面标签</answer> 保留\n`<answer>代码</answer>`\n"
        val raw = " \t<answer>$nested</answer>\r\n"; val exp = " \t$nested\r\n"
        val legacy = ChatDataItem("2024-01-01 10:00:00", ChatViewHolders.ASSISTANT, raw)
        assertEquals(exp, legacy.displayText); assertEquals(raw, legacy.text)
        legacy.displayText = raw; assertEquals(exp, legacy.displayText)
        val inner = "<answer>字面内层标签</answer>"
        for (prefix in listOf("", "<think>已有思考内容</think>")) for (normal in listOf("<answer>$inner</answer>", " \t<answer>$inner</answer>\r\n")) {
            val r = prefix + normal; val e = if (normal.startsWith(" \t")) " \t$inner\r\n" else inner
            val it = ChatDataItem("2024-01-01 10:00:00", ChatViewHolders.ASSISTANT, r).apply { displayText = normal }
            val restored = ChatDataItem(it.time, it.type, it.text).apply { displayText = it.displayText }
            repeat(3) { assertEquals(e, restored.displayText); assertEquals(r, restored.text) }
        }
    }

    @Test
    fun `test partial answer literals user header and qwen thinking preservation`() {
        for (raw in listOf("<", "<a", "<ans", "<answer", "<answer>正文</ans")) {
            val item = ChatDataItem(ChatViewHolders.ASSISTANT).apply { loading = true; text = raw; displayText = raw }
            assertEquals(if (raw.startsWith("<answer>")) "正文" else "", item.displayText)
            item.loading = false
            assertEquals(if (raw.startsWith("<answer>")) "正文</ans" else raw, item.displayText); assertEquals(raw, item.text)
        }
        val literal = "<answer>用户字面示例</answer>"
        for (type in listOf(ChatViewHolders.USER, ChatViewHolders.HEADER)) {
            val item = ChatDataItem("2024-01-01 10:00:00", type, literal)
            for (l in listOf(true, false)) {
                item.loading = l; assertEquals(literal, item.displayText)
                item.displayText = "<ans"; assertEquals("<ans", item.displayText); item.displayText = literal; assertEquals(literal, item.text)
            }
        }
        for (code in listOf("`<answer>字面示例</answer>`", "```xml\n<answer>字面示例</answer>\n```", "~~~xml\n<answer>字面示例</answer>\n~~~", "正文 <answer>字面示例</answer>")) {
            val item = ChatDataItem("2024-01-01 10:00:00", ChatViewHolders.ASSISTANT, code)
            for (l in listOf(true, false)) { item.loading = l; assertEquals(code, item.displayText); assertEquals(code, item.text) }
        }
        val qwen = "<think>Qwen3思考</think>正常回答 `标签 <answer>示例</answer>`"
        val full = GenerateResultProcessor().apply { generateBegin(); process(qwen); process(null) }
        val fullItem = ChatDataItem(ChatViewHolders.ASSISTANT).apply { thinkingText = full.getThinkingContent(); displayText = full.getNormalOutput(); text = full.getRawResult() }
        assertEquals("Qwen3思考\n", fullItem.thinkingText); assertEquals("正常回答 `标签 <answer>示例</answer>`", fullItem.displayText); assertEquals(qwen, fullItem.text)
        for (split in 0..qwen.length) {
            val p = GenerateResultProcessor().apply { generateBegin(); process(qwen.substring(0, split)); process(qwen.substring(split)); process(null) }
            val item = ChatDataItem(ChatViewHolders.ASSISTANT).apply { thinkingText = p.getThinkingContent(); displayText = p.getNormalOutput(); text = p.getRawResult() }
            assertEquals(p.getThinkingContent(), item.thinkingText); assertEquals(p.getNormalOutput(), item.displayText); assertEquals(qwen, item.text)
        }
    }

    @Test
    fun `test ChatDataItem with type only`() {
        // Given
        val type = ChatViewHolders.ASSISTANT
        
        // When
        val chatDataItem = ChatDataItem(type)
        
        // Then
        assertEquals(type, chatDataItem.type)
        assertNull(chatDataItem.time)
        assertNull(chatDataItem.text)
        assertEquals("", chatDataItem.displayText)
    }

    @Test
    fun `test ChatDataItem properties`() {
        // Given
        val chatDataItem = ChatDataItem(ChatViewHolders.USER)
        
        // When - set displayText
        chatDataItem.displayText = "Custom display text"
        
        // Then
        assertEquals("Custom display text", chatDataItem.displayText)
        
        // When - set loading
        chatDataItem.loading = true
        
        // Then
        assertTrue(chatDataItem.loading)
    }

    @Test
    fun `test ChatDataItem toggleThinking`() {
        // Given
        val chatDataItem = ChatDataItem(ChatViewHolders.USER)
        chatDataItem.showThinking = true
        
        // When
        chatDataItem.toggleThinking()
        
        // Then
        assertFalse(chatDataItem.showThinking)
        
        // When - toggle again
        chatDataItem.toggleThinking()
        
        // Then
        assertTrue(chatDataItem.showThinking)
    }

    @Test
    fun `test ChatDataItem createImageInputData`() {
        // Given
        val timeString = "2024-01-01 10:00:00"
        val text = "Check out this image"
        val imageUri = android.net.Uri.parse("file:///test/image.jpg")
        
        // When
        val result = ChatDataItem.createImageInputData(timeString, text, imageUri)
        
        // Then
        assertEquals(timeString, result.time)
        assertEquals(ChatViewHolders.USER, result.type)
        assertEquals(text, result.text)
        assertEquals(imageUri, result.imageUri)
    }

    @Test
    fun `test ChatDataItem createAudioInputData`() {
        // Given
        val timeString = "2024-01-01 10:00:00"
        val text = "Voice message"
        val audioPath = "/test/audio.mp3"
        val duration = 5.5f
        
        // When
        val result = ChatDataItem.createAudioInputData(timeString, text, audioPath, duration)
        
        // Then
        assertEquals(timeString, result.time)
        assertEquals(ChatViewHolders.USER, result.type)
        assertEquals(text, result.text)
        assertEquals(duration, result.audioDuration, 0.01f)
    }

    @Test
    fun `test ChatViewHolders constants`() {
        // Then
        assertEquals(0, ChatViewHolders.HEADER)
        assertEquals(1, ChatViewHolders.ASSISTANT)
        assertEquals(2, ChatViewHolders.USER)
    }

    @Test
    fun `test ChatTestUtils createUserMessage`() {
        // When
        val userMessage = ChatTestUtils.createUserMessage("Hello")
        
        // Then
        assertEquals(ChatViewHolders.USER, userMessage.type)
        assertEquals("Hello", userMessage.text)
        assertEquals("2024-01-01 10:00:00", userMessage.time)
    }

    @Test
    fun `test ChatTestUtils createAssistantMessage`() {
        // When
        val assistantMessage = ChatTestUtils.createAssistantMessage("Hi there!")
        
        // Then
        assertEquals(ChatViewHolders.ASSISTANT, assistantMessage.type)
        assertEquals("Hi there!", assistantMessage.text)
        assertEquals("2024-01-01 10:01:00", assistantMessage.time)
    }

    @Test
    fun `test ChatTestUtils createTestChatHistory`() {
        // When
        val chatHistory = ChatTestUtils.createTestChatHistory()
        
        // Then
        assertEquals(4, chatHistory.size)
        assertEquals(ChatViewHolders.USER, chatHistory[0].type)
        assertEquals(ChatViewHolders.ASSISTANT, chatHistory[1].type)
        assertEquals(ChatViewHolders.USER, chatHistory[2].type)
        assertEquals(ChatViewHolders.ASSISTANT, chatHistory[3].type)
    }

    @Test
    fun `test ChatTestUtils createTestGenerateResult`() {
        // When
        val result = ChatTestUtils.createTestGenerateResult("Test response", "Generated in 2.5 seconds")
        
        // Then
        assertEquals("Test response", result["response"])
        assertEquals("Generated in 2.5 seconds", result["benchmark"])
        assertEquals(150, result["tokens"])
        assertEquals(2.5, result["time"])
    }

    @Test
    fun `test ChatTestUtils assertChatDataItemValid`() {
        // Given
        val chatDataItem = ChatDataItem("2024-01-01 10:00:00", ChatViewHolders.USER, "Hello")
        
        // When & Then - should not throw exception
        ChatTestUtils.assertChatDataItemValid(
            chatDataItem,
            ChatViewHolders.USER,
            "Hello",
            "2024-01-01 10:00:00"
        )
    }

    @Test
    fun `test ChatTestUtils assertGenerateResultValid`() {
        // Given
        val result = ChatTestUtils.createTestGenerateResult("Test response", "Generated in 2.5 seconds")

        // When & Then - should not throw exception
        ChatTestUtils.assertGenerateResultValid(result, "Test response")
    }

    @Test
    fun `test ChatTestUtils createTestSessionId`() {
        // When
        val sessionId1 = ChatTestUtils.createTestSessionId()
        val sessionId2 = ChatTestUtils.createTestSessionId()
        
        // Then
        assertTrue(sessionId1.startsWith("test-session-"))
        assertTrue(sessionId2.startsWith("test-session-"))
        assertNotEquals(sessionId1, sessionId2)
    }

    @Test
    fun `test ChatTestUtils createTestModelId`() {
        // When
        val modelId1 = ChatTestUtils.createTestModelId("huggingface")
        val modelId2 = ChatTestUtils.createTestModelId("openai")
        
        // Then
        assertTrue(modelId1.startsWith("huggingface/test-model-"))
        assertTrue(modelId2.startsWith("openai/test-model-"))
        assertNotEquals(modelId1, modelId2)
    }

    @Test
    fun `test ChatDataItem with different types`() {
        // Test USER type
        val userItem = ChatDataItem(ChatViewHolders.USER)
        assertEquals(ChatViewHolders.USER, userItem.type)
        
        // Test ASSISTANT type
        val assistantItem = ChatDataItem(ChatViewHolders.ASSISTANT)
        assertEquals(ChatViewHolders.ASSISTANT, assistantItem.type)
        
        // Test HEADER type
        val headerItem = ChatDataItem(ChatViewHolders.HEADER)
        assertEquals(ChatViewHolders.HEADER, headerItem.type)
    }

    @Test
    fun `test ChatDataItem with null values`() {
        // Given
        val chatDataItem = ChatDataItem("2024-01-01 10:00:00", ChatViewHolders.USER, null)
        
        // Then
        assertEquals("2024-01-01 10:00:00", chatDataItem.time)
        assertEquals(ChatViewHolders.USER, chatDataItem.type)
        assertNull(chatDataItem.text)
        assertEquals("", chatDataItem.displayText)
    }

    @Test
    fun `test ChatDataItem displayText with null`() {
        // Given
        val chatDataItem = ChatDataItem(ChatViewHolders.USER)
        
        // When
        chatDataItem.displayText = null
        
        // Then
        assertEquals("", chatDataItem.displayText)
    }

    @Test
    fun `test ChatDataItem audioDuration property`() {
        // Given
        val chatDataItem = ChatDataItem(ChatViewHolders.USER)
        val duration = 10.5f
        
        // When
        chatDataItem.audioDuration = duration
        
        // Then
        assertEquals(duration, chatDataItem.audioDuration, 0.01f)
    }

    @Test
    fun `test ChatDataItem benchmarkInfo property`() {
        // Given
        val chatDataItem = ChatDataItem(ChatViewHolders.USER)
        val benchmarkInfo = "Generated in 2.5 seconds"
        
        // When
        chatDataItem.benchmarkInfo = benchmarkInfo
        
        // Then
        assertEquals(benchmarkInfo, chatDataItem.benchmarkInfo)
    }

    @Test
    fun `test ChatDataItem thinkingFinishedTime property`() {
        // Given
        val chatDataItem = ChatDataItem(ChatViewHolders.USER)
        val thinkingTime = 1640995200000L
        
        // When
        chatDataItem.thinkingFinishedTime = thinkingTime
        
        // Then
        assertEquals(thinkingTime, chatDataItem.thinkingFinishedTime)
    }

    @Test
    fun `test ChatDataItem thinkingText property`() {
        // Given
        val chatDataItem = ChatDataItem(ChatViewHolders.USER)
        val thinkingText = "I'm thinking about this..."
        
        // When
        chatDataItem.thinkingText = thinkingText
        
        // Then
        assertEquals(thinkingText, chatDataItem.thinkingText)
    }

    @Test
    fun `test ChatDataItem hasOmniAudio property`() {
        // Given
        val chatDataItem = ChatDataItem(ChatViewHolders.USER)
        
        // When
        chatDataItem.hasOmniAudio = true
        
        // Then
        assertTrue(chatDataItem.hasOmniAudio)
        
        // When
        chatDataItem.hasOmniAudio = false
        
        // Then
        assertFalse(chatDataItem.hasOmniAudio)
    }
} 