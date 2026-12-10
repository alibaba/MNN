package com.alibaba.mnnllm.android.utils

import android.content.Context
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.os.LocaleListCompat
import com.alibaba.mnnllm.android.R

// App language selection synced with Android 13+ per-app language via AppCompatDelegate.
object LanguageSettings {
    enum class Language(val tag: String?, val labelRes: Int) {
        FOLLOW_SYSTEM(null, R.string.language_follow_system),
        ENGLISH("en", R.string.language_english),
        SIMPLIFIED_CHINESE("zh-CN", R.string.language_simplified_chinese),
        TRADITIONAL_CHINESE("zh-TW", R.string.language_traditional_chinese),
        RUSSIAN("ru", R.string.language_russian);

        companion object {
            fun fromTag(tag: String?): Language = entries.firstOrNull { it.tag == tag } ?: FOLLOW_SYSTEM

            fun fromLocales(locales: LocaleListCompat): Language {
                val first = if (locales.isEmpty) null else locales.get(0) ?: return FOLLOW_SYSTEM
                if (first == null) return FOLLOW_SYSTEM
                return when (first.language) {
                    "ru" -> RUSSIAN
                    "zh" -> {
                        val tag = first.toLanguageTag()
                        if (tag.startsWith("zh-TW") || tag.startsWith("zh-HK") || tag.startsWith("zh-MO")) TRADITIONAL_CHINESE else SIMPLIFIED_CHINESE
                    }
                    else -> ENGLISH
                }
            }
        }
    }

    fun current(): Language = Language.fromLocales(AppCompatDelegate.getApplicationLocales())

    fun apply(language: Language) {
        AppCompatDelegate.setApplicationLocales(
            if (language.tag == null) LocaleListCompat.getEmptyLocaleList() else LocaleListCompat.forLanguageTags(language.tag)
        )
    }

    fun label(context: Context, language: Language): String = context.getString(language.labelRes)
}
