package io.github.kazeevn.cosyvoice

import java.util.Locale

/** The languages of Fun-CosyVoice 3. */
object Languages {
    val LOCALES: List<Locale> = listOf("ru-RU", "en-US", "zh-CN", "ja-JP", "ko-KR", "de-DE", "es-ES", "fr-FR", "it-IT").map(Locale::forLanguageTag)
    val CODES = LOCALES.map { it.language }

    /** From ISO 639-1 or 639-2/T, as used by the TTS framework. */
    fun find(language: String?): Locale? = LOCALES.firstOrNull { it.language.equals(language, true) || it.isO3Language.equals(language, true) }

    /** By script; [latin] is the language of Latin text. */
    fun detect(text: String, latin: String = "en"): String {
        var cyrillic = 0
        var han = 0
        var other = 0
        for (c in text) when (Character.UnicodeScript.of(c.code)) {
            Character.UnicodeScript.CYRILLIC -> cyrillic++
            Character.UnicodeScript.HIRAGANA, Character.UnicodeScript.KATAKANA -> return "ja"
            Character.UnicodeScript.HANGUL -> return "ko"
            Character.UnicodeScript.HAN -> han++
            Character.UnicodeScript.LATIN -> other++
            else -> {}
        }
        // names and terms in Latin letters are common in Russian and Chinese texts
        return if (cyrillic > 0 && 4 * cyrillic >= other) "ru" else if (han > 0 && 8 * han >= other) "zh" else latin
    }
}
