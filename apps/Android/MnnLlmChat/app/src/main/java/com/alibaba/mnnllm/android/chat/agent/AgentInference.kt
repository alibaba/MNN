package com.alibaba.mnnllm.android.chat.agent

import com.alibaba.mnnllm.android.llm.*
import kotlinx.coroutines.*
import kotlinx.coroutines.sync.*
import java.util.concurrent.atomic.AtomicReference

data class AgentInferenceRequest(
    val messages: List<AgentMessage>, val finalOnly: Boolean, val allowThinking: Boolean, val outputTokenLimit: Int = 1024,
) {
    fun nativeHistory(): List<Pair<String, String>> = messages.map { it.role.wireName to it.content }
}

data class AgentGeneration(val text: String, val stopped: Boolean = false, val metrics: Map<String, Any> = emptyMap())
class AgentInferenceException(val metrics: Map<String, Any>) : IllegalStateException("Local inference failed")

interface AgentInference {
    suspend fun generate(request: AgentInferenceRequest, onDelta: (String) -> Unit): AgentGeneration
    suspend fun countTokens(messages: List<AgentMessage>): Int? = null
}

class AgentCallbackInference(
    private val generateCallback: suspend (AgentInferenceRequest, (String) -> Unit) -> AgentGeneration,
    private val tokenCounter: (suspend (List<AgentMessage>) -> Int)? = null,
) : AgentInference {
    override suspend fun generate(request: AgentInferenceRequest, onDelta: (String) -> Unit) = generateCallback(request, onDelta)
    override suspend fun countTokens(messages: List<AgentMessage>) = tokenCounter?.invoke(messages)
}

data class AgentStreamSnapshot(val answer: String, val thinking: String, val unclosedThinking: Boolean)

object AgentStreamDecoder {
    fun decode(raw: String, expectsThinking: Boolean): AgentStreamSnapshot {
        if ("<|channel|>" in raw || "<|message|>" in raw) {
            val finalIdx = raw.indexOf("final<|message|>")
            val thinking = raw.substringBefore("final<|message|>").substringAfter("<|message|>", "").substringBefore("<|end|>").trim()
            val answer = if (finalIdx >= 0) raw.substring(finalIdx + "final<|message|>".length).substringBefore("<|im_end|>").substringBefore("<|end|>").trim() else ""
            return AgentStreamSnapshot(answer, thinking, finalIdx < 0)
        }
        val implicitClose = raw.indexOf("</think>")
        if (expectsThinking && "<think>" !in raw) {
            return if (implicitClose < 0) AgentStreamSnapshot("", hidePartialTag(raw), raw.isNotBlank())
            else AgentStreamSnapshot(hidePartialTag(raw.substring(implicitClose + 8)).trim(), raw.substring(0, implicitClose).trim(), false)
        }
        val thinking = mutableListOf<String>(); val answer = StringBuilder(); var pos = 0; var unclosed = false
        while (pos < raw.length) {
            val open = raw.indexOf("<think>", pos)
            if (open < 0) {
                val rem = raw.substring(pos)
                if ("</think>" in rem) { thinking.add(rem.substringBefore("</think>")); answer.append(rem.substringAfter("</think>")) }
                else answer.append(rem)
                break
            }
            answer.append(raw.substring(pos, open))
            val close = raw.indexOf("</think>", open + 7)
            if (close < 0) { thinking.add(hidePartialTag(raw.substring(open + 7))); unclosed = true; break }
            thinking.add(raw.substring(open + 7, close)); pos = close + 8
        }
        return AgentStreamSnapshot(hidePartialTag(answer.toString()).substringBefore("<|im_end|>").trim(), thinking.joinToString("\n\n").trim(), unclosed)
    }

    private fun hidePartialTag(text: String): String {
        val i = text.lastIndexOf('<'); if (i < 0) return text
        val tail = text.substring(i)
        return if (listOf("<think>", "</think>", "<tool_call>", "<function=", "<|im_end|>").any { it.startsWith(tail) }) text.substring(0, i) else text
    }
}

internal interface AgentPassConfiguration { fun configure(request: AgentInferenceRequest); fun restore() }
internal interface AgentSessionAccess {
    fun captureConfiguration(): AgentPassConfiguration
    fun submit(request: AgentInferenceRequest, onChunk: (String?) -> Boolean): Map<String, Any>
    fun cancel()
}

class LlmSessionAgentInference internal constructor(
    private val sessionAccess: AgentSessionAccess,
    private val preparePass: ((AgentInferenceRequest) -> Unit)? = null,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO,
    tokenCounter: (suspend (List<AgentMessage>) -> Int)? = null,
) : AgentInference {
    constructor(session: LlmSession, preparePass: ((AgentInferenceRequest) -> Unit)? = null,
        dispatcher: CoroutineDispatcher = Dispatchers.IO, tokenCounter: (suspend (List<AgentMessage>) -> Int)? = null,
    ) : this(NativeSessionAccess(session), preparePass, dispatcher, tokenCounter)

    private val mutex = Mutex()
    private val delegate = AgentBlockingInference(
        submit = { req, onChunk ->
            preparePass?.invoke(req)
            if (onChunk(null)) throw CancellationException("Agent pass cancelled before native submit")
            sessionAccess.submit(req, onChunk)
        },
        cancel = sessionAccess::cancel, dispatcher = dispatcher, tokenCounter = tokenCounter,
    )

    override suspend fun generate(request: AgentInferenceRequest, onDelta: (String) -> Unit): AgentGeneration = mutex.withLock {
        if (preparePass != null) return@withLock delegate.generate(request, onDelta)
        withContext(dispatcher) {
            val cfg = sessionAccess.captureConfiguration()
            try {
                currentCoroutineContext().ensureActive(); cfg.configure(request)
                currentCoroutineContext().ensureActive(); delegate.generate(request, onDelta)
            } finally { withContext(NonCancellable + dispatcher) { cfg.restore() } }
        }
    }

    override suspend fun countTokens(messages: List<AgentMessage>) = mutex.withLock { delegate.countTokens(messages) }

    private class NativeSessionAccess(private val session: LlmSession) : AgentSessionAccess {
        override fun captureConfiguration(): AgentPassConfiguration {
            val snapshot = session.captureAgentConfig()
            return object : AgentPassConfiguration {
                override fun configure(request: AgentInferenceRequest) = session.configureAgentPass(snapshot, request.outputTokenLimit, request.allowThinking)
                override fun restore() = session.restoreAgentConfig(snapshot)
            }
        }
        override fun submit(request: AgentInferenceRequest, onChunk: (String?) -> Boolean) =
            session.submitFullHistory(request.messages.map { android.util.Pair(it.role.wireName, it.content) },
                object : GenerateProgressListener { override fun onProgress(progress: String?) = onChunk(progress) })
        override fun cancel() = session.cancelContextWork()
    }
}

class AgentBlockingInference(
    private val submit: (AgentInferenceRequest, (String?) -> Boolean) -> Map<String, Any>,
    private val cancel: () -> Unit,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val tokenCounter: (suspend (List<AgentMessage>) -> Int)? = null,
) : AgentInference {
    private val mutex = Mutex()
    override suspend fun generate(request: AgentInferenceRequest, onDelta: (String) -> Unit): AgentGeneration = mutex.withLock {
        coroutineScope {
            val ctx = currentCoroutineContext(); val cbError = AtomicReference<Throwable?>()
            val sub = async(dispatcher) {
                currentCoroutineContext().ensureActive(); val text = StringBuilder()
                val metrics = submit(request) { delta ->
                    if (!ctx.isActive || cbError.get() != null) true
                    else if (delta == null) false
                    else if (delta.length > AgentOutputParser.MAX_OUTPUT_LENGTH - text.length) { cbError.set(IllegalArgumentException("Model output exceeds agent limit")); true }
                    else { text.append(delta); try { onDelta(delta); !ctx.isActive } catch (t: Throwable) { cbError.set(t); true } }
                }
                currentCoroutineContext().ensureActive(); cbError.get()?.let { throw it }
                if (metrics["error"] == true || metrics["session_invalid"] == true || metrics["success"] == false) throw AgentInferenceException(metrics)
                AgentGeneration(text.toString(), metrics = metrics)
            }
            try { sub.await() } catch (e: CancellationException) { this@AgentBlockingInference.cancel(); throw e }
        }
    }
    override suspend fun countTokens(messages: List<AgentMessage>) = mutex.withLock { withContext(dispatcher) { tokenCounter?.invoke(messages) } }
}
