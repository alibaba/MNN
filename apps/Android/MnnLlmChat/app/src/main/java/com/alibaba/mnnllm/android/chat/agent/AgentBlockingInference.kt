package com.alibaba.mnnllm.android.chat.agent

import kotlinx.coroutines.*
import kotlinx.coroutines.sync.*
import java.util.concurrent.atomic.AtomicReference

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
                currentCoroutineContext().ensureActive()
                val text = StringBuilder()
                val metrics = submit(request) { delta ->
                    if (!ctx.isActive || cbError.get() != null) true
                    else if (delta == null) false
                    else if (delta.length > AgentOutputParser.MAX_OUTPUT_LENGTH - text.length) {
                        cbError.set(IllegalArgumentException("Model output exceeds agent limit")); true
                    } else {
                        text.append(delta)
                        try { onDelta(delta); !ctx.isActive } catch (t: Throwable) { cbError.set(t); true }
                    }
                }
                currentCoroutineContext().ensureActive()
                cbError.get()?.let { throw it }
                if (metrics["error"] == true || metrics["session_invalid"] == true || metrics["success"] == false) throw AgentInferenceException(metrics)
                AgentGeneration(text.toString(), metrics = metrics)
            }
            try { sub.await() } catch (e: CancellationException) { this@AgentBlockingInference.cancel(); throw e }
        }
    }

    override suspend fun countTokens(messages: List<AgentMessage>) = mutex.withLock { withContext(dispatcher) { tokenCounter?.invoke(messages) } }
}
