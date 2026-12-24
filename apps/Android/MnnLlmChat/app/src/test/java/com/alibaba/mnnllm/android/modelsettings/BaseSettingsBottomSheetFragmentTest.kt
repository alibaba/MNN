package com.alibaba.mnnllm.android.modelsettings

import android.app.Application
import android.content.res.Configuration
import android.graphics.Rect
import android.os.Looper
import android.view.*
import android.widget.*
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.view.ContextThemeWrapper
import androidx.core.graphics.Insets
import androidx.core.view.*
import androidx.core.widget.NestedScrollView
import androidx.lifecycle.Lifecycle
import com.alibaba.mls.api.download.DownloadState
import com.alibaba.mnnllm.android.R
import com.alibaba.mnnllm.android.databinding.*
import com.alibaba.mnnllm.android.modelmarket.*
import com.google.android.material.bottomsheet.BottomSheetBehavior
import com.google.android.material.chip.*
import org.junit.*
import org.junit.Assert.*
import org.junit.runner.RunWith
import org.robolectric.*
import org.robolectric.Shadows.shadowOf
import org.robolectric.android.controller.ActivityController
import org.robolectric.annotation.Config
import java.util.concurrent.TimeUnit

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = Application::class)
class BaseSettingsBottomSheetFragmentTest {
    private lateinit var controller: ActivityController<AppCompatActivity>
    private lateinit var activity: AppCompatActivity

    @Before fun setup() {
        controller = Robolectric.buildActivity(AppCompatActivity::class.java)
        activity = controller.get().apply { setTheme(R.style.AppTheme) }; controller.setup()
    }
    @After fun tearDown() { controller.pause().stop().destroy() }

    @Test
    fun `resolveConfigFilePath prefers explicit path and handles null`() {
        assertEquals("/tmp/manual_config.json", BaseSettingsBottomSheetFragment.resolveConfigFilePath("Builtin/MNN/test", "/tmp/manual_config.json") { "ignored" })
        assertNull(BaseSettingsBottomSheetFragment.resolveConfigFilePath("", null) { null })
    }

    @Test @Config(qualifiers = "en-rUS-mdpi")
    fun `filter expands with fixed actions, scrollable overflow, insets and slider narrow layout`() {
        val frag = FilterDialogFragment().apply { setAvailableTags((1..40).map { Tag("标签 $it", "Tag $it") }); setAvailableVendors((1..60).map { "Vendor $it" }) }
        frag.showNow(activity.supportFragmentManager, "filter"); shadowOf(Looper.getMainLooper()).idleFor(1, TimeUnit.SECONDS)
        val sheet = requireNotNull(frag.requireDialog().findViewById<FrameLayout>(com.google.android.material.R.id.design_bottom_sheet))
        val beh = BottomSheetBehavior.from(sheet)
        assertEquals(ViewGroup.LayoutParams.MATCH_PARENT, sheet.layoutParams.height)
        assertEquals(BottomSheetBehavior.STATE_EXPANDED, beh.state); assertTrue(beh.skipCollapsed)

        val root = frag.requireView(); val scroll = root.findViewById<NestedScrollView>(R.id.filter_scroll_view)
        val header = root.findViewById<View>(R.id.filter_header); val actions = root.findViewById<View>(R.id.filter_actions)
        val states = root.findViewById<ChipGroup>(R.id.download_state_chip_group); val decor = frag.requireDialog().window!!.decorView
        listOf(320 to 640, 640 to 320, 280 to 480).forEach { (w, h) ->
            layout(decor, w, h)
            assertTrue(bounds(decor).contains(bounds(root)) && scroll.height > 0 && header.bottom <= scroll.top && scroll.bottom <= actions.top && scroll.getChildAt(0).height > scroll.height)
            assertActionsFit(root); val ab = bounds(actions); scroll.scrollTo(0, scroll.getChildAt(0).height)
            assertTrue(scroll.scrollY > 0 && bounds(states).bottom <= bounds(scroll).bottom); assertEquals(ab, bounds(actions))
        }
        layout(decor, 640, 320); val initPad = listOf(root.paddingLeft, root.paddingTop, root.paddingRight, root.paddingBottom)
        val insets = WindowInsetsCompat.Builder().setInsets(WindowInsetsCompat.Type.systemBars(), Insets.of(0, 24, 32, 20))
            .setInsets(WindowInsetsCompat.Type.displayCutout(), Insets.of(40, 0, 0, 0)).build()
        ViewCompat.dispatchApplyWindowInsets(root, insets); layout(decor, 640, 320)
        val padded = listOf(root.paddingLeft, root.paddingTop, root.paddingRight, root.paddingBottom)
        ViewCompat.dispatchApplyWindowInsets(root, insets); layout(decor, 640, 320)
        assertEquals(padded, listOf(root.paddingLeft, root.paddingTop, root.paddingRight, root.paddingBottom)); assertActionsFit(root)
        ViewCompat.dispatchApplyWindowInsets(root, WindowInsetsCompat.Builder().build()); layout(decor, 640, 320)
        assertEquals(initPad, listOf(root.paddingLeft, root.paddingTop, root.paddingRight, root.paddingBottom))

        val row = SettingsRowSliderSwitchBinding.inflate(LayoutInflater.from(activity), FrameLayout(activity), false)
        row.labelSlider.text = activity.getString(R.string.settings_temperature); row.valueSlider.text = "0.85"; measureRow(row.root, 272)
        assertEquals(1, row.labelSlider.lineCount); assertEquals(0, row.labelSlider.layout.getEllipsisCount(0)); assertSliderFits(row)
        val wWithSw = row.labelSlider.width
        row.switchSlider.visibility = View.GONE; row.labelSlider.text = activity.getString(R.string.settings_ngram_factor); measureRow(row.root, 256)
        assertTrue(row.labelSlider.width > wWithSw && row.labelSlider.lineCount == 1); assertSliderFits(row)

        val lCtx = ContextThemeWrapper(activity.createConfigurationContext(Configuration(activity.resources.configuration).apply { fontScale = 2f }), R.style.AppTheme)
        val large = SettingsRowSliderSwitchBinding.inflate(LayoutInflater.from(lCtx), FrameLayout(lCtx), false)
        large.labelSlider.text = lCtx.getString(R.string.settings_temperature); large.valueSlider.text = "2.00"; measureRow(large.root, 272)
        assertEquals(1, large.labelSlider.lineCount); assertEquals(1, large.valueSlider.lineCount); assertSliderFits(large)
    }

    @Test @Config(qualifiers = "zh-rTW")
    fun `filter and settings localize labels, keep raw keys and enforce slider endpoints`() {
        val expected = FilterState(tagKeys = listOf("Vision"), vendors = listOf("Vendor A"), size = "1B-5B", downloadState = DownloadState.DOWNLOAD_SUCCESS)
        val updates = mutableListOf<FilterState>()
        val frag = FilterDialogFragment().apply {
            setAvailableTags(listOf(Tag("unused", "Vision"), Tag("unused", "Chat"))); setAvailableVendors(listOf("Vendor A", "Vendor B"))
            setCurrentFilterState(expected); setOnConfirmListener(updates::add)
        }
        frag.showNow(activity.supportFragmentManager, "filter"); shadowOf(Looper.getMainLooper()).idleFor(1, TimeUnit.SECONDS)
        val root = frag.requireView(); val tags = root.findViewById<ChipGroup>(R.id.tags_chip_group)
        val vendors = root.findViewById<ChipGroup>(R.id.vendor_chip_group); val states = root.findViewById<ChipGroup>(R.id.download_state_chip_group)
        val vision = tags.getChildAt(0) as Chip
        assertEquals(frag.getString(R.string.model_tag_vision), vision.text.toString()); assertEquals("Vision", vision.tag); assertEquals(expected, updates.last())
        (tags.getChildAt(1) as Chip).isChecked = true; (vendors.getChildAt(1) as Chip).isChecked = true
        assertEquals(listOf("Chat"), updates.last().tagKeys); assertEquals(listOf("Vendor B"), updates.last().vendors)
        root.findViewById<View>(R.id.clear_button).performClick(); assertEquals(FilterState(), updates.last()); assertTrue(frag.requireDialog().isShowing)
        vision.isChecked = true; (states.getChildAt(2) as Chip).isChecked = true
        val dialog = frag.requireDialog(); root.findViewById<View>(R.id.confirm_button).performClick()
        assertEquals(FilterState(tagKeys = listOf("Vision"), downloadState = DownloadState.DOWNLOADING), updates.last()); assertFalse(dialog.isShowing)
        var emptyRes: FilterState? = null
        val empty = FilterDialogFragment().apply { setOnConfirmListener { emptyRes = it } }
        empty.showNow(activity.supportFragmentManager, "empty"); shadowOf(Looper.getMainLooper()).idleFor(1, TimeUnit.SECONDS)
        empty.requireView().findViewById<View>(R.id.confirm_button).performClick(); assertEquals(FilterState(), emptyRes)

        val cfg = ModelConfig.defaultConfig.deepCopy().apply { samplerType = "mixed"; penaltySampler = "temperature"; mixedSamplers!!.add("penalty") }
        val sf = SettingsBottomSheetFragment()
        activity.supportFragmentManager.beginTransaction().add(sf, "settings").setMaxLifecycle(sf, Lifecycle.State.CREATED).commitNow()
        BaseSettingsBottomSheetFragment::class.java.getDeclaredField("currentConfig").apply { isAccessible = true }.set(sf, cfg)
        val b = FragmentSettingsSheetBinding.bind(sf.onCreateView(LayoutInflater.from(activity), FrameLayout(activity), null))
        SettingsBottomSheetFragment::class.java.getDeclaredMethod("updateSamplerSettings").apply { isAccessible = true }.invoke(sf)
        assertEquals(activity.getString(R.string.settings_temperature), b.rowMixedTemp.labelSlider.text.toString())
        assertEquals(activity.getString(R.string.settings_penalty), b.rowMixedPenalty.labelSlider.text.toString())
        assertEquals("Top K", b.rowMixedTopK.labelSlider.text.toString())
        assertEquals(activity.getString(R.string.settings_sampler_type), b.dropdownSamplerType.findViewById<TextView>(R.id.tv_label_sampler_type).text.toString())
        assertEquals(activity.getString(R.string.backend_label), b.dropdownBackend.findViewById<TextView>(R.id.tv_label_sampler_type).text.toString())
        assertEquals(activity.getString(R.string.settings_sampler_mixed), ddVal(b.dropdownSamplerType))
        b.rowMixedPenalty.switchSlider.isChecked = false; assertFalse("penalty" in cfg.mixedSamplers!! || b.rowMixedNgramSize.seekbar.isEnabled)
        b.rowMixedPenalty.switchSlider.isChecked = true; assertTrue("penalty" in cfg.mixedSamplers!! && b.rowMixedNgramSize.seekbar.isEnabled)
        selectDd(b.dropdownMixedPenaltySampler, R.string.settings_sampler_greedy); assertEquals("greedy", cfg.penaltySampler)
        listOf(Triple(b.rowMixedTopK, 1f, 100f) to { cfg.topK!!.toFloat() }, Triple(b.rowMixedTopP, 0f, 1f) to { cfg.topP!! },
            Triple(b.rowMixedMinP, 0f, 1f) to { cfg.minP!! }, Triple(b.rowMixedTfsZ, 0f, 1f) to { cfg.tfsZ!! },
            Triple(b.rowMixedTypical, 0f, 1f) to { cfg.typical!! }, Triple(b.rowMixedTemp, 0f, 2f) to { cfg.temperature!! },
            Triple(b.rowMixedPenalty, 0f, 5f) to { cfg.penalty!! }, Triple(b.rowMixedNgramSize, 1f, 16f) to { cfg.nGram!!.toFloat() },
            Triple(b.rowMixedNgramFactor, 1f, 2f) to { cfg.nGramFactor!! }).forEach { (s, g) -> assertEndpoints(s.first, s.second, s.third, g) }
        selectDd(b.dropdownSamplerType, R.string.settings_penalty)
        assertEquals("penalty", cfg.samplerType); assertEquals(View.VISIBLE, b.containerPenaltySettings.visibility); assertEquals(View.GONE, b.containerMixedSettings.visibility)
        selectDd(b.dropdownPenaltySampler, R.string.settings_temperature); assertEquals("temperature", cfg.penaltySampler)
        assertEndpoints(b.rowPenaltyPenalty, 0f, 5f) { cfg.penalty!! }; assertEndpoints(b.rowPenaltyNgramSize, 1f, 16f) { cfg.nGram!!.toFloat() }
        assertEndpoints(b.rowPenaltyNgramFactor, 1f, 2f) { cfg.nGramFactor!! }; assertTrue(sf.isAdded)
    }

    private fun assertEndpoints(row: SettingsRowSliderSwitchBinding, min: Float, max: Float, cur: () -> Float) {
        assertEquals(1000, row.seekbar.max)
        val l = SeekBar::class.java.getDeclaredField("mOnSeekBarChangeListener").apply { isAccessible = true }.get(row.seekbar) as SeekBar.OnSeekBarChangeListener
        l.onProgressChanged(row.seekbar, 0, true); assertEquals(min, cur(), 0.0001f)
        l.onProgressChanged(row.seekbar, 1000, true); assertEquals(max, cur(), 0.0001f)
        l.onProgressChanged(row.seekbar, 0, false); assertEquals(max, cur(), 0.0001f)
    }

    private fun selectDd(d: DropDownLineView, labelRes: Int) {
        if (!d.isAttachedToWindow) { activity.setContentView(d.rootView); controller.visible() }
        shadowOf(Looper.getMainLooper()).idle(); d.requestRectangleOnScreen(Rect(0, 0, d.width, d.height), true)
        assertTrue(d.performClick()); shadowOf(Looper.getMainLooper()).idle()
        val popup = requireNotNull(shadowOf(activity.application).latestPopupWindow); val list = popup.contentView as ListView
        val adapter = requireNotNull(list.adapter); val label = activity.getString(labelRes)
        val pos = (0 until adapter.count).single { (adapter.getItem(it) as MenuItem).title.toString() == label }
        assertTrue(list.performItemClick(adapter.getView(pos, null, list), pos, adapter.getItemId(pos)))
        assertEquals(label, ddVal(d)); assertFalse(popup.isShowing)
    }

    private fun ddVal(d: DropDownLineView) = d.findViewById<TextView>(R.id.tv_sampler_type_value).text.toString()
    private fun assertSliderFits(r: SettingsRowSliderSwitchBinding) {
        assertTrue(r.seekbar.top >= r.labelValueContainer.bottom && r.labelSlider.right <= r.valueSlider.left)
        assertEquals(r.root.paddingLeft, r.seekbar.left); assertEquals(r.root.width - r.root.paddingRight, r.seekbar.right)
        if (r.switchSlider.visibility == View.VISIBLE) assertTrue(r.valueSlider.right <= r.switchSlider.left)
    }
    private fun assertActionsFit(root: View) {
        val b = bounds(root)
        listOf(R.id.clear_button, R.id.confirm_button).forEach { id ->
            val v = root.findViewById<View>(id); val vb = bounds(v)
            assertTrue(v.width > 0 && v.height > 0 && vb.left >= b.left + root.paddingLeft && vb.right <= b.right - root.paddingRight && vb.bottom <= b.bottom - root.paddingBottom)
        }
    }
    private fun bounds(v: View) = IntArray(2).also(v::getLocationInWindow).let { Rect(it[0], it[1], it[0] + v.width, it[1] + v.height) }
    private fun measureRow(v: View, w: Int) { v.measure(View.MeasureSpec.makeMeasureSpec(w, View.MeasureSpec.EXACTLY), View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED)); v.layout(0, 0, w, v.measuredHeight) }
    private fun layout(v: View, w: Int, h: Int) { v.measure(View.MeasureSpec.makeMeasureSpec(w, View.MeasureSpec.EXACTLY), View.MeasureSpec.makeMeasureSpec(h, View.MeasureSpec.EXACTLY)); v.layout(0, 0, w, h) }
}
