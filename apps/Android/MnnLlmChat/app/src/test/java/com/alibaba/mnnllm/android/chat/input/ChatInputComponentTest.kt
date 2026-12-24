package com.alibaba.mnnllm.android.chat.input

import android.app.Application
import android.view.*
import android.widget.HorizontalScrollView
import com.alibaba.mnnllm.android.R
import com.alibaba.mnnllm.android.chat.*
import com.alibaba.mnnllm.android.databinding.ActivityChatBinding
import com.alibaba.mnnllm.android.model.ModelTypeUtils
import com.alibaba.mnnllm.android.modelist.ModelListManager
import io.mockk.*
import org.junit.After
import org.junit.Assert.assertFalse
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.*
import org.robolectric.android.controller.ActivityController
import org.robolectric.annotation.*

@RunWith(RobolectricTestRunner::class)
@Config(application = Application::class, sdk = [28], qualifiers = "en-rUS-mdpi")
class ChatInputComponentTest {
    private val activities = mutableListOf<ActivityController<ChatActivity>>()
    @After fun tearDown() { activities.forEach { it.destroy() }; unmockkAll() }

    private fun inputUi(): Pair<ChatActivity, ActivityChatBinding> {
        val controller = Robolectric.buildActivity(ChatActivity::class.java).create().also(activities::add)
        val activity = controller.get()
        return activity to ActivityChatBinding.bind(activity.findViewById<ViewGroup>(android.R.id.content).getChildAt(0))
    }

    private fun layoutInput(binding: ActivityChatBinding, widthDp: Int) {
        val d = binding.root.resources.displayMetrics.density
        val w = (widthDp * d).toInt(); val h = (640 * d).toInt()
        binding.root.measure(View.MeasureSpec.makeMeasureSpec(w, View.MeasureSpec.EXACTLY), View.MeasureSpec.makeMeasureSpec(h, View.MeasureSpec.EXACTLY))
        binding.root.layout(0, 0, w, h)
    }

    private fun showAllControls(binding: ActivityChatBinding) {
        listOf(binding.btPlus, binding.btSwitchAudio, binding.btnAgentMode, binding.btnToggleThinking, binding.tvContextUsage).forEach { it.visibility = View.VISIBLE }
    }

    private fun assertCompactInputFits() {
        val (activity, binding) = inputUi(); showAllControls(binding)
        val controls = binding.tvContextUsage.parent as ViewGroup
        val viewport = controls.parent as HorizontalScrollView
        val touch = (48 * activity.resources.displayMetrics.density).toInt()
        for (tokens in listOf(18, 1234)) {
            binding.tvContextUsage.text = activity.getString(R.string.context_usage_format, ContextUsageFormat.tokens(tokens), ContextUsageFormat.tokens(8192))
            layoutInput(binding, 360)
            assertTrue(controls.width <= viewport.width && viewport.left >= binding.btSwitchAudio.right && viewport.right <= binding.btnSend.left && binding.btnSend.right <= binding.bottomButtonLine.width)
            listOf(binding.btPlus, binding.btnSend).forEach { assertTrue(it.width >= touch && it.height >= touch && it.isFocusable && !it.contentDescription.isNullOrBlank()) }
            listOf(binding.btnAgentMode, binding.btnToggleThinking).forEach { assertEquals(1, it.lineCount); assertEquals(0, it.layout.getEllipsisCount(0)) }
        }
        assertEquals(activity.getString(R.string.thinking_mode_label), binding.btnToggleThinking.text.toString())
    }

    @Test
    fun sendButtonAccessibility_tracksGenerationAndLoadingState() {
        mockkObject(ModelListManager, ModelTypeUtils)
        every { ModelListManager.getExtraTags(any()) } returns emptyList()
        every { ModelTypeUtils.isVisualModel(any()) } returns false
        every { ModelTypeUtils.isAudioModel(any()) } returns false
        every { ModelTypeUtils.requiresFaceImageInput(any()) } returns false
        every { ModelTypeUtils.supportAudioOutput(any()) } returns false
        val (activity, binding) = inputUi()
        val component = ChatInputComponent(activity, binding, "test-model", "test-model")
        val sendLabel = activity.getString(R.string.send); val stopLabel = activity.getString(R.string.chat_stop_generation)
        assertFalse(binding.btnSend.isEnabled); assertEquals(sendLabel, binding.btnSend.contentDescription)
        binding.etMessage.setText("Reply only:OK"); assertTrue(binding.btnSend.isEnabled)
        var stops = 0; component.setOnStopGenerating { stops++ }
        repeat(2) {
            activity.isGenerating = true; component.setIsGenerating(true)
            assertEquals(stopLabel, binding.btnSend.contentDescription); assertTrue(binding.btnSend.isEnabled)
            binding.btnSend.performClick(); assertTrue(activity.isGenerating)
            activity.isLoading = true; component.onLoadingStatesChanged(true)
            assertTrue(binding.btnSend.isEnabled); assertEquals(stopLabel, binding.btnSend.contentDescription)
            activity.isGenerating = false; component.setIsGenerating(false)
            assertFalse(binding.btnSend.isEnabled); assertEquals(sendLabel, binding.btnSend.contentDescription)
            activity.isLoading = false; component.onLoadingStatesChanged(false); assertTrue(binding.btnSend.isEnabled)
        }
        assertEquals(2, stops); binding.etMessage.setText(""); assertFalse(binding.btnSend.isEnabled); assertEquals(sendLabel, binding.btnSend.contentDescription)
    }

    @Test @GraphicsMode(GraphicsMode.Mode.NATIVE) fun bottomRow_englishFitsAt360dpWithAllControls() = assertCompactInputFits()
    @Test @Config(qualifiers = "zh-rCN-mdpi") @GraphicsMode(GraphicsMode.Mode.NATIVE) fun bottomRow_simplifiedChineseFitsAt360dpWithAllControls() = assertCompactInputFits()
    @Test @Config(qualifiers = "zh-rTW-mdpi") @GraphicsMode(GraphicsMode.Mode.NATIVE) fun bottomRow_traditionalChineseFitsAt360dpWithAllControls() = assertCompactInputFits()

    @Test
    @GraphicsMode(GraphicsMode.Mode.NATIVE)
    fun bottomRow_overflowScrollsWithoutDisplacingSendAt320dp() {
        val (activity, binding) = inputUi(); showAllControls(binding)
        binding.tvContextUsage.text = activity.getString(R.string.context_usage_format, "999.9K", "999.9K")
        binding.btnAgentMode.setText(R.string.agent_mode_chip_confirm); layoutInput(binding, 320)
        val controls = binding.tvContextUsage.parent as ViewGroup; val viewport = controls.parent as HorizontalScrollView
        assertTrue(controls.width > viewport.width && viewport.left >= binding.btSwitchAudio.right && viewport.right <= binding.btnSend.left && binding.btnSend.right <= binding.bottomButtonLine.width)
        val sendLeft = binding.btnSend.left; viewport.scrollTo(controls.width, 0)
        assertTrue(viewport.scrollX > 0); assertEquals(sendLeft, binding.btnSend.left)
        assertEquals((48 * activity.resources.displayMetrics.density).toInt(), binding.btnSend.width)
    }

    @Test
    fun `sana mode should disable send when no image selected even if text exists`() {
        val enabled = ChatInputComponent.shouldEnableSendButton(
            isLoading = false,
            isGenerating = false,
            hasAttachment = false,
            inputText = "hello",
            requiresFaceImage = true
        )
        assertFalse(enabled)
    }

    @Test
    fun `sana mode should enable send when image selected`() {
        val enabled = ChatInputComponent.shouldEnableSendButton(
            isLoading = false,
            isGenerating = false,
            hasAttachment = true,
            inputText = "",
            requiresFaceImage = true
        )
        assertTrue(enabled)
    }

    @Test
    fun `normal mode should enable send when text exists`() {
        val enabled = ChatInputComponent.shouldEnableSendButton(
            isLoading = false,
            isGenerating = false,
            hasAttachment = false,
            inputText = "hello",
            requiresFaceImage = false
        )
        assertTrue(enabled)
    }

    @Test
    fun `sana mode should prefill default prompt when input is blank`() {
        val text = ChatInputComponent.resolveInputTextForModel(
            inputText = "",
            requiresFaceImage = true
        )
        assertEquals(DEFAULT_SANA_PROMPT, text)
    }

    @Test
    fun `sana mode should keep user text when input is not blank`() {
        val text = ChatInputComponent.resolveInputTextForModel(
            inputText = "custom prompt",
            requiresFaceImage = true
        )
        assertEquals("custom prompt", text)
    }
}
