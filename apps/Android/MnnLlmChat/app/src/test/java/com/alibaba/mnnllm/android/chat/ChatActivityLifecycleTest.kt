package com.alibaba.mnnllm.android.chat

import android.content.Intent
import androidx.test.core.app.ApplicationProvider
import androidx.lifecycle.*
import com.alibaba.mnnllm.android.chat.model.*
import com.alibaba.mnnllm.android.llm.*
import io.mockk.*
import kotlinx.coroutines.*
import kotlinx.coroutines.test.*
import org.junit.After
import org.junit.Assert.*
import java.util.concurrent.*
import java.util.concurrent.atomic.AtomicBoolean
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28])
@OptIn(ExperimentalCoroutinesApi::class)
class ChatActivityLifecycleTest {
    @After fun tearDown() { unmockkAll(); Dispatchers.resetMain() }

    private fun presenter(session: ChatSession): Pair<ChatPresenter, ChatActivity> {
        Dispatchers.setMain(UnconfinedTestDispatcher())
        val activity = mockk<ChatActivity>(relaxed = true)
        val lifecycle = LifecycleRegistry.createUnsafe(activity).apply { currentState = Lifecycle.State.RESUMED }
        every { activity.lifecycle } returns lifecycle
        mockkObject(ChatDataManager.Companion)
        every { ChatDataManager.getInstance(any()) } returns mockk(relaxed = true)
        val presenter = ChatPresenter(activity, "test-model", "test-model")
        ChatPresenter::class.java.getDeclaredField("chatSession").apply { isAccessible = true }.set(presenter, session)
        ChatPresenter::class.java.getDeclaredField("sessionId").apply { isAccessible = true }.set(presenter, "test-session")
        return presenter to activity
    }

    @Test
    fun loadFailureAndOom_dispatchErrorAndReleaseWithoutSuccessCallback() {
        listOf(
            IllegalStateException("injected load failure") to "injected load failure",
            OutOfMemoryError("injected load OOM") to "Not enough memory to load the model"
        ).forEach { (err, expected) ->
            val session = mockk<ChatSession>(relaxed = true)
            every { session.load() } throws err
            val (p, activity) = presenter(session)
            p.load()
            verify(timeout = 3000) { activity.onModelLoadFailed(expected) }
            verify(timeout = 3000) { session.release() }
            verify(exactly = 0) { activity.onLoadingChanged(false, true) }
            p.destroy()
            unmockkAll(); Dispatchers.resetMain()
        }
    }

    @Test
    fun generateOOM_preservesErrorResult_andNotifiesListener() = runBlocking {
        val session = mockk<ChatSession>(relaxed = true)
        every { session.generate(any(), any(), any()) } throws OutOfMemoryError("injected generation OOM")
        val (p, _) = presenter(session)
        val listener = mockk<ChatPresenter.GenerateListener>(relaxed = true)
        val result = p.requestGenerate(ChatDataItem(2).apply { text = "hello" }, listener)
        assertEquals(true, result["error"]); assertEquals(true, result["session_invalid"])
        assertTrue((result["message"] as String).contains("Not enough memory"))
        verify { session.release() }; verify(exactly = 1) { listener.onGenerateFinished(result) }
        p.destroy()
    }

    @Test
    fun cancelledGeneration_retainsOwnershipUntilNativeReturns() = runBlocking {
        val entered = CountDownLatch(1); val finish = CountDownLatch(1)
        val session = mockk<ChatSession>(relaxed = true)
        every { session.generate(any(), any(), any()) } answers {
            entered.countDown(); assertTrue(finish.await(3, TimeUnit.SECONDS))
            assertTrue(thirdArg<GenerateProgressListener>().onProgress("done"))
            hashMapOf("response" to "done")
        }
        val (p, _) = presenter(session)
        val secondListener = mockk<ChatPresenter.GenerateListener>(relaxed = true)
        val first = launch(Dispatchers.IO) { p.requestGenerate(ChatDataItem(2).apply { text = "first" }, mockk(relaxed = true)) }
        try {
            assertTrue(entered.await(2, TimeUnit.SECONDS)); first.cancel()
            val second = p.requestGenerate(ChatDataItem(2).apply { text = "second" }, secondListener)
            assertEquals("Generation already in progress", second["message"])
            verify(exactly = 0) { secondListener.onGenerateStart() }; verify(exactly = 0) { session.release() }
            finish.countDown(); first.join(); assertTrue(first.isCancelled)
            verify(exactly = 1) { session.generate(any(), any(), any()) }
        } finally { finish.countDown(); first.cancelAndJoin(); p.destroy() }
    }

    @Test
    fun chatServiceReplacement_waitsForRelease_handlesCancellationAndFailure() {
        val exec = Executors.newSingleThreadExecutor()
        try {
            val s1 = ChatService(); val prev = mockk<ChatSession>(relaxed = true); val next = mockk<ChatSession>(relaxed = true)
            val started = CountDownLatch(1); every { prev.release() } answers { started.countDown() }
            s1.beforeLoad(prev)
            val rep = exec.submit<Unit> { s1.beforeLoad(next) }
            assertTrue(started.await(3, TimeUnit.SECONDS))
            s1.onNativeReleased(mockk(relaxed = true), true); assertFalse(rep.isDone)
            s1.onNativeReleased(prev, true); rep.get(3, TimeUnit.SECONDS)
            verify(exactly = 1) { prev.release() }; verify(exactly = 0) { next.release() }

            val s2 = ChatService(); val p2 = mockk<ChatSession>(relaxed = true); val stale = mockk<ChatSession>(relaxed = true); val n2 = mockk<ChatSession>(relaxed = true)
            val relReq = AtomicBoolean(false); s2.beforeLoad(p2)
            every { p2.release() } answers { relReq.set(true); s2.onNativeReleased(p2, true); s2.beforeLoad(n2) }
            every { n2.release() } answers { s2.onNativeReleased(n2, true) }
            assertTrue(assertThrows(ExecutionException::class.java) { exec.submit<Unit> { s2.beforeLoad(stale) { relReq.get() } }.get(3, TimeUnit.SECONDS) }.cause is kotlinx.coroutines.CancellationException)
            s2.onNativeReleased(stale, false); s2.onNativeReleased(stale, true); verify(exactly = 0) { n2.release() }; s2.beforeLoad(n2)

            val s3 = ChatService(); val p3 = mockk<ChatSession>(relaxed = true); val n3 = mockk<ChatSession>(relaxed = true)
            s3.beforeLoad(p3); every { p3.release() } answers { s3.onNativeReleased(p3, false) }
            assertEquals("Previous model could not be released",
                assertThrows(ExecutionException::class.java) { exec.submit<Unit> { s3.beforeLoad(n3) }.get(3, TimeUnit.SECONDS) }.cause?.message)
            s3.onNativeReleased(n3, true); verify(exactly = 0) { n3.release() }
        } finally { exec.shutdownNow() }
    }

    @Test
    fun sessionLifecycle_clearsResidentOnErrorAndPreservesHealthySessionOnCancel() {
        val service = ChatService(); val owner = mockk<ChatSession>(relaxed = true); var releasedPtr = 0L
        val lc = SessionLifecycle(owner) { service }
        assertThrows(UnsatisfiedLinkError::class.java) { lc.load({ throw UnsatisfiedLinkError("missing so") }) { releasedPtr = it } }
        assertFalse(lc.isLoaded); assertEquals(0L, releasedPtr)
        val ok = mockk<ChatSession>(relaxed = true); service.beforeLoad(ok); service.onNativeReleased(ok, true)

        val lc2 = SessionLifecycle(owner) { service }
        lc2.load({ 42L }) { releasedPtr = it }; assertTrue(lc2.isLoaded)
        assertThrows(kotlinx.coroutines.CancellationException::class.java) { lc2.withOperation({ releasedPtr = it }) { throw kotlinx.coroutines.CancellationException("stop") } }
        assertTrue(lc2.isLoaded); assertEquals(42L, lc2.nativePtr)
        assertThrows(OutOfMemoryError::class.java) { lc2.withOperation({ releasedPtr = it }) { throw OutOfMemoryError("oom") } }
        assertFalse(lc2.isLoaded); assertEquals(42L, releasedPtr); assertEquals(0L, lc2.nativePtr)
    }

    @Test
    fun synchronousCreateFailure_andStopRequest_updateStateSafely() {
        Dispatchers.setMain(UnconfinedTestDispatcher())
        val activity = spyk(ChatActivity())
        val lifecycle = LifecycleRegistry.createUnsafe(activity).apply { currentState = Lifecycle.State.RESUMED }
        every { activity.lifecycle } returns lifecycle
        every { activity.onLoadingChanged(any(), any()) } just Runs
        every { activity.onModelLoadFailed(any()) } just Runs
        val p = mockk<ChatPresenter>(relaxed = true)
        every { p.createSession() } throws IllegalStateException("synchronous create failure")
        ChatActivity::class.java.getDeclaredField("chatPresenter").apply { isAccessible = true }.set(activity, p)
        ChatActivity::class.java.getDeclaredMethod("setupSession").apply { isAccessible = true }.invoke(activity)
        verify(timeout = 3000) { activity.onModelLoadFailed("synchronous create failure") }
        verify { p.destroy() }; verify(exactly = 0) { p.load() }
        activity.isGenerating = true; activity.onStopGenerationRequested()
        assertTrue(activity.isGenerating); verify(exactly = 1) { p.stopGenerate() }
        lifecycle.currentState = Lifecycle.State.DESTROYED
    }

    @Test
    fun destroy_withoutModelExtras_doesNotCrash() {
        val intent = Intent(ApplicationProvider.getApplicationContext(), ChatActivity::class.java)

        Robolectric.buildActivity(ChatActivity::class.java, intent)
            .create()
            .destroy()
    }
}
