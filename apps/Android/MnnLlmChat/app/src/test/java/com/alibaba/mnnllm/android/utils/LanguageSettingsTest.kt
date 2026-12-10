package com.alibaba.mnnllm.android.utils

import android.app.Application
import android.content.res.Configuration
import androidx.core.os.LocaleListCompat
import androidx.test.core.app.ApplicationProvider
import com.alibaba.mnnllm.android.R
import com.alibaba.mnnllm.android.utils.LanguageSettings.Language
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.util.Locale

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class LanguageSettingsTest {

    @Test
    fun `locale and tag mappings match supported languages`() {
        assertEquals(Language.FOLLOW_SYSTEM, Language.fromLocales(LocaleListCompat.getEmptyLocaleList()))
        listOf(
            "en" to Language.ENGLISH, "en-US" to Language.ENGLISH,
            "zh-CN" to Language.SIMPLIFIED_CHINESE, "zh" to Language.SIMPLIFIED_CHINESE, "zh-SG" to Language.SIMPLIFIED_CHINESE,
            "zh-TW" to Language.TRADITIONAL_CHINESE, "zh-HK" to Language.TRADITIONAL_CHINESE, "zh-MO" to Language.TRADITIONAL_CHINESE,
            "ru" to Language.RUSSIAN, "ru-RU" to Language.RUSSIAN
        ).forEach { (tag, expected) ->
            assertEquals(tag, expected, Language.fromLocales(LocaleListCompat.forLanguageTags(tag)))
        }
        Language.entries.forEach { assertEquals(it, Language.fromTag(it.tag)) }
        assertEquals(Language.FOLLOW_SYSTEM, Language.fromTag("fr"))
        assertEquals(Language.FOLLOW_SYSTEM, Language.fromTag(null))
    }

    @Test
    fun `zh locales resolve simplified and traditional string resources`() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        fun str(tag: String): String {
            val cfg = Configuration(app.resources.configuration).apply { setLocale(Locale.forLanguageTag(tag)) }
            return app.createConfigurationContext(cfg).getString(R.string.language)
        }
        assertEquals("语言", str("zh-CN"))
        assertEquals("语言", str("zh"))
        assertEquals("语言", str("zh-SG"))
        assertEquals("語言", str("zh-TW"))
        assertEquals("語言", str("zh-HK"))
    }
}
