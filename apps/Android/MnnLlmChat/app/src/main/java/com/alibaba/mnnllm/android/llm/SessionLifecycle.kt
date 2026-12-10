package com.alibaba.mnnllm.android.llm

import kotlinx.coroutines.CancellationException
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.write

// Shared load / operation / deferred-release state machine for native sessions.
internal class SessionLifecycle(
    private val owner: ChatSession,
    private val service: () -> ChatService = { ChatService.provide() }
) {
    private val nativeLock = ReentrantReadWriteLock()
    @Volatile internal var nativePtr: Long = 0L
    @Volatile private var modelLoading = false
    @Volatile private var generating = false
    @Volatile private var releaseRequested = false
    private var releaseStarted = false

    val isLoaded: Boolean get() = nativePtr != 0L && !modelLoading && !releaseRequested

    inline fun <T> withNativeRead(fallback: T, block: (Long) -> T): T {
        val lock = nativeLock.readLock()
        if (!lock.tryLock()) return fallback
        return try {
            val ptr = nativePtr
            if (ptr == 0L || releaseRequested || modelLoading) fallback else block(ptr)
        } finally { lock.unlock() }
    }

    fun load(onInit: () -> Long, releaseNative: (Long) -> Unit) {
        synchronized(this) {
            check(!releaseRequested) { "Session has been released" }
            check(!modelLoading && !generating) { "Session is busy" }
            if (nativePtr != 0L) return
            modelLoading = true
        }
        try {
            service().beforeLoad(owner) { releaseRequested }
            check(!releaseRequested) { "Session has been released" }
            val ptr = onInit()
            check(ptr != 0L) { "Model load failed - the model module could not be loaded" }
            nativePtr = ptr
        } catch (t: Throwable) {
            releaseRequested = true; throw t
        } finally {
            synchronized(this) { modelLoading = false; (this as Object).notifyAll() }
            if (releaseRequested) release(releaseNative)
        }
    }

    fun <T> withOperation(releaseNative: (Long) -> Unit, block: (Long) -> T): T {
        val ptr = synchronized(this) {
            check(!releaseRequested && nativePtr != 0L) { "Session is not available; reload the model" }
            check(!modelLoading && !generating) { "Session is busy" }
            generating = true; nativePtr
        }
        try {
            return block(ptr)
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            releaseRequested = true; throw t
        } finally {
            synchronized(this) { generating = false; (this as Object).notifyAll() }
            if (releaseRequested) release(releaseNative)
        }
    }

    fun markReleaseRequested() { releaseRequested = true }

    fun <T> synchronizedIdle(block: () -> T): T = synchronized(this) {
        check(!releaseRequested && !generating && !modelLoading) { "Session is not available" }
        block()
    }

    fun release(releaseNative: (Long) -> Unit) {
        val ptr = synchronized(this) {
            releaseRequested = true
            if (generating || modelLoading || releaseStarted) return
            releaseStarted = true; nativePtr.also { nativePtr = 0L }
        }
        var succeeded = false
        try {
            if (ptr != 0L) nativeLock.write { releaseNative(ptr) }
            succeeded = true
        } finally {
            val svc = service()
            try { svc.removeSession(owner) } finally {
                svc.onNativeReleased(owner, succeeded)
                synchronized(this) { (this as Object).notifyAll() }
            }
        }
    }
}
