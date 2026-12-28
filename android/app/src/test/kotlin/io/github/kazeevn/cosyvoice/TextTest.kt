package io.github.kazeevn.cosyvoice

import io.github.kazeevn.cosyvoice.text.RussianNormalizer
import io.github.kazeevn.cosyvoice.text.Script
import io.github.kazeevn.cosyvoice.text.Tokenizer
import java.io.File
import java.nio.ByteBuffer
import org.json.JSONArray
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TextTest {
    private val tokenizer = Tokenizer(ByteBuffer.wrap(File("src/main/assets/cosyvoice/tokenizer.bin").readBytes()))
    private val script = Script(tokenizer) { l, n -> "($l $n)" }

    /** Against the original tokenizer (convert/export_tokenizer.py). */
    @Test
    fun tokenizer() {
        val cases = JSONArray(javaClass.getResource("/tokenizer.json")!!.readText())
        for (i in 0 until cases.length()) {
            val c = cases.getJSONArray(i)
            val want = c.getJSONArray(1).let { a -> List(a.length()) { a.getInt(it) } }
            assertEquals(c.getString(0), want, tokenizer.encode(c.getString(0)).toList())
        }
    }

    @Test
    fun russian() {
        val cases = listOf(
            "У меня 5 яблок." to "У меня пять яблок.",
            "Встреча 1 января в 10:30." to "Встреча первое января в десять тридцать.",
            "Это было в 2024 году." to "Это было в две тысячи двадцать четвёртом году.",
            "Скидка 15% на всё!" to "Скидка пятнадцать процентов на всё!",
            "Стоит 100 руб. Потом." to "Стоит сто рублей. Потом.",
            "Температура -5°C." to "Температура минус пять градусов Цельсия.",
            "Я из ФСБ." to "Я из эф эс бэ.",
            "Ск+оро будет за\u0301мок." to "Скоро будет замок.",
            "Ёжик и йод." to "Ёжик и йод.",
            "2+2=4" to "два плюс два равно четыре",
            "Открой Google Chrome." to "Открой Google Chrome.",
        )
        for ((a, b) in cases) assertEquals(b, RussianNormalizer.normalize(a))
    }

    @Test
    fun normalization() {
        assertEquals("Это смешно [laughter] правда, пять раз.", script.normalize("Это смешно [laughter]  правда, 5 раз.", "ru"))
        assertEquals("I have (en 3) cats and (en 1500) dogs.", script.normalize("I have 3 cats and 1,500 dogs.", "en"))
        assertEquals("Раз.\nДва.", script.normalize("Раз.\r\nДва.", "ru"))
    }

    private fun words(text: String, language: String = "ru") = script.segments(text, language)

    @Test
    fun segments() {
        assertEquals(1, words("Первое предложение. Второе!").size)
        assertEquals(tokenizer.encode("Первое предложение. Второе!").toList(), words("Первое предложение. Второе!")[0].toList())
        assertEquals(2, words("Первый абзац\nВторой абзац").size)
        assertEquals(tokenizer.encode("Без точки.").toList(), words("Без точки")[0].toList())
        for (nothing in listOf("", "  \n ", "...", "—", "()")) assertEquals(nothing, 0, words(nothing).size)
        val long = "слово, ещё одно слово и " .repeat(80)
        val parts = words(long)
        assertTrue(parts.size > 3)
        assertTrue(parts.all { it.size <= Script.LONGEST })
        assertEquals(tokenizer.encode(long.replace(" ", "").trim()).size > 0, true)
        val zh = words("今天天气很好。我们去公园散步吧！".repeat(20), "zh")
        assertTrue(zh.size > 1 && zh.all { it.size <= Script.LONGEST })
        // without spaces or punctuation
        assertTrue(words("а".repeat(3000)).all { it.size <= Script.LONGEST })
    }

    @Test
    fun languages() {
        for ((t, l) in listOf("Привет" to "ru", "Открой Google Chrome" to "ru", "Hello" to "en", "你好 world" to "zh", "こんにちは世界" to "ja", "안녕" to "ko", "123" to "en"))
            assertEquals(t, l, Languages.detect(t))
        assertEquals("de", Languages.detect("Guten Tag", "de"))
        assertEquals("ru", Languages.find("rus")?.language)
    }
}
