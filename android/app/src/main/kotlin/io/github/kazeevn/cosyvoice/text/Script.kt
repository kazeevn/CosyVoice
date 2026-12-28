package io.github.kazeevn.cosyvoice.text

/** Turns a text into the segments that the language model reads one after another. */
class Script(private val tokenizer: Tokenizer, private val spell: (language: String, number: String) -> String) {
    /** [language]: ISO 639-1. */
    fun segments(text: String, language: String): List<IntArray> {
        val out = ArrayList<IntArray>()
        for (paragraph in normalize(text, language).lines()) {
            var current = ""
            for (s in sentences(paragraph)) {
                val joined = if (current.isEmpty()) s else if (spaced(current, s)) "$current $s" else current + s
                if (current.isEmpty() || tokenizer.encode(joined).size <= JOIN) {
                    current = joined
                } else {
                    out += tokenizer.encode(current)
                    current = s
                }
            }
            if (current.isNotEmpty()) out += tokenizer.encode(current)
        }
        return out
    }

    internal fun normalize(text: String, language: String): String {
        val clean = text.replace(Regex("\\r\\n?"), "\n").replace(Regex("[^\\S\\n]|[\\u00a0\\u2000-\\u200a\\u202f\\u205f\\u3000]"), " ")
        val sb = StringBuilder()
        var at = 0
        for (m in TAG.findAll(clean)) {
            sb.append(plain(clean.substring(at, m.range.first), language)).append(' ').append(m.value).append(' ')
            at = m.range.last + 1
        }
        sb.append(plain(clean.substring(at), language))
        return sb.toString().replace(Regex(" +"), " ").replace(Regex(" (?=[.,!?:;…])"), "").trim()
    }

    // Cyrillic without the letters that only other languages have
    private fun russian(t: String) = t.any { it in 'а'..'я' || it in 'А'..'Я' }

    private fun plain(t: String, language: String): String = when {
        t.isBlank() -> if ('\n' in t) "\n" else " "
        russian(t) || language == "ru" -> edges(t, RussianNormalizer.normalize(t))
        else -> t.replace(Regex("https?://\\S+|www\\.\\S+"), " ")
            .replace(Regex("(?<=\\d)[,  ](?=\\d{3}(?!\\d))"), "")
            .replace(Regex("\\d+([.,]\\d+)?")) { spell(language, it.value.replace(',', '.')) }
            .replace(Regex("[*_#|<>\\[\\]{}\\\\^~`]"), " ")
    }

    // the normalizer trims its result; keep what separates it from a tag
    private fun edges(t: String, r: String): String {
        fun gap(s: String) = if ('\n' in s) "\n" else if (s.isEmpty()) "" else " "
        return gap(t.takeWhile { it.isWhitespace() }) + r + gap(t.takeLastWhile { it.isWhitespace() })
    }

    private fun spaced(a: String, b: String) = !cjk(a.last()) && !cjk(b.first())
    private fun cjk(c: Char) = c in '\u3000'..'\u9fff' || c in '\uff00'..'\uffef'

    /** Sentences; those that are too long are divided at commas, else at spaces. */
    private fun sentences(paragraph: String): List<String> {
        val out = ArrayList<String>()
        for (s0 in SENTENCE.split(paragraph)) {
            var s = s0.trim()
            if (s.none { it.isLetterOrDigit() }) {
                // a lone dash or bracket is not speech, but a tag before it was already kept with its sentence
                continue
            }
            if (s.last() !in ".!?…,;:。！？，；：»\"”)]>") s += if (cjk(s.last())) "。" else "."
            while (tokenizer.encode(s).size > LONGEST) {
                val limit = cutLength(s)
                val head = s.substring(0, limit)
                val cut = maxOf(head.lastIndexOfAny(charArrayOf(',', ';', ':', '，', '、', '；', '：')), head.lastIndexOf(" – "), head.lastIndexOf(" — "))
                    .takeIf { it > limit / 3 } ?: head.lastIndexOf(' ').takeIf { it > 0 } ?: (limit - 1)
                out += s.substring(0, cut + 1).trim()
                s = s.substring(cut + 1).trim()
            }
            if (s.isNotEmpty()) out += s
        }
        return out
    }

    /** The number of characters that make LONGEST tokens. */
    private fun cutLength(s: String): Int {
        var lo = 1
        var hi = s.length
        while (lo < hi) {
            val mid = (lo + hi + 1) / 2
            if (tokenizer.encode(s.substring(0, mid)).size <= LONGEST) lo = mid else hi = mid - 1
        }
        return lo
    }

    companion object {
        /** Tokens: sentences are joined up to [JOIN] and divided above [LONGEST] (about 80 and 120 in the original's frontend). */
        const val JOIN = 80
        const val LONGEST = 120
        /** Sounds and emphasis that the model knows. */
        val TAG = Regex("\\[(?:breath|quick_breath|laughter|cough|sigh|noise|clucking|hissing|vocalized-noise|lipsmack|mn)]|</?(?:strong|laughter)>")
        private val SENTENCE = Regex("(?<=[.!?…][»\"”)]?)\\s+|(?<=[。！？])")
    }
}
