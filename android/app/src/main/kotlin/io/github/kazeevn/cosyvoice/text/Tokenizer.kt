package io.github.kazeevn.cosyvoice.text

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.Normalizer

/** CosyVoice 3's tokenizer: Qwen2's byte-level BPE plus special tokens. Reads tokenizer.bin (convert/export_tokenizer.py) in place. */
class Tokenizer(data: ByteBuffer) {
    private val b = data.duplicate().order(ByteOrder.LITTLE_ENDIAN)
    private val merges: Int
    private val special = HashMap<String, Int>()
    private val specialRegex: Regex

    init {
        require(b.getInt(0) == 0x31455042) { "not a tokenizer file" }
        merges = b.getInt(4)
        b.position(KEYS + 16 * merges)
        repeat(b.getInt()) {
            val id = b.getInt()
            special[String(ByteArray(b.getInt()).also { s -> b.get(s) })] = id
        }
        specialRegex = Regex(special.keys.sortedByDescending { it.length }.joinToString("|") { Regex.escape(it) })
    }

    fun isSpecial(s: String) = s in special

    fun encode(text: String): IntArray {
        val out = ArrayList<Int>()
        var at = 0
        for (m in specialRegex.findAll(text)) {
            ordinary(text.substring(at, m.range.first), out)
            out += special.getValue(m.value)
            at = m.range.last + 1
        }
        ordinary(text.substring(at), out)
        return out.toIntArray()
    }

    private fun ordinary(text: String, out: MutableList<Int>) {
        for (m in PIECE.findAll(Normalizer.normalize(text, Normalizer.Form.NFC))) bpe(m.value.toByteArray(), out)
    }

    private fun bpe(bytes: ByteArray, out: MutableList<Int>) {
        val ids = IntArray(bytes.size) { b.getInt(8 + 4 * (bytes[it].toInt() and 255)) }
        var n = ids.size
        while (n > 1) {
            var best = Int.MAX_VALUE
            var where = -1
            var merged = 0
            for (i in 0 until n - 1) {
                val m = find(ids[i], ids[i + 1])
                if (m < 0) continue
                val rank = b.getInt(KEYS + 8 * merges + 4 * m)
                if (rank < best) {
                    best = rank
                    where = i
                    merged = b.getInt(KEYS + 12 * merges + 4 * m)
                }
            }
            if (where < 0) break
            ids[where] = merged
            System.arraycopy(ids, where + 2, ids, where + 1, n - where - 2)
            n--
        }
        for (i in 0 until n) out += ids[i]
    }

    private fun find(left: Int, right: Int): Int {
        val key = left.toLong() shl 32 or right.toLong()
        var lo = 0
        var hi = merges - 1
        while (lo <= hi) {
            val mid = (lo + hi) ushr 1
            val k = b.getLong(KEYS + 8 * mid)
            if (k == key) return mid
            if (k < key) lo = mid + 1 else hi = mid - 1
        }
        return -1
    }

    private companion object {
        const val KEYS = 8 + 4 * 256
        val PIECE = Regex(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        )
    }
}
