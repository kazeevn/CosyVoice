package io.github.kazeevn.cosyvoice

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/** The spectrograms that the models of a voice prompt take (cosyvoice/cli/frontend.py). All are [frames][mels], flat. */
object Features {
    const val MAX_SECONDS = 12

    /** Speech tokenizer: Whisper's log-mel spectrogram, 128 mels, 100 frames/s of 16 kHz audio. */
    fun whisper(x: FloatArray): FloatArray {
        val p = stft(x, 400, 160, 200, FloatArray(400) { (0.5 - 0.5 * cos(2 * PI * it / 400)).toFloat() }, x.size / 160) { it }
        val m = apply(slaney(16000, 400, 128), p, 201) { log10(max(it, 1e-10f)) }
        val top = m.max() - 8
        return FloatArray(m.size) { (max(m[it], top) + 4) / 4 }
    }

    /** Flow model: 80 mels, 50 frames/s of 24 kHz audio. */
    fun mel(x: FloatArray): FloatArray {
        val p = stft(x, 1920, 480, 720, FloatArray(1920) { (0.5 - 0.5 * cos(2 * PI * it / 1920)).toFloat() }, x.size / 480) { sqrt(it + 1e-9f) }
        return apply(slaney(24000, 1920, 80), p, 961) { ln(max(it, 1e-5f)) }
    }

    /** Speaker encoder: Kaldi's log filter banks, 80 mels, 100 frames/s of 16 kHz audio, without their mean. */
    fun kaldi(x: FloatArray): FloatArray {
        val n = 400
        val frames = 1 + (x.size - n) / 160
        val window = DoubleArray(n) { (0.5 - 0.5 * cos(2 * PI * it / (n - 1))).pow(0.85) }
        fun hz(m: Double) = 700 * (exp(m / 1127) - 1)
        fun mel(f: Double) = 1127 * ln(1 + f / 700)
        val lo = mel(20.0)
        val step = (mel(8000.0) - lo) / 81
        val fft = Fft(512)
        val out = FloatArray(frames * 80)
        val re = DoubleArray(512)
        val im = DoubleArray(512)
        val weights = Array(80) { b ->
            val l = lo + b * step
            DoubleArray(256) { k -> mel(k * 16000.0 / 512).let { m -> max(0.0, if (m <= l + step) (m - l) / step else (l + 2 * step - m) / step) } }
        }
        for (f in 0 until frames) {
            var mean = 0.0
            for (i in 0 until n) mean += x[f * 160 + i]
            mean /= n
            re.fill(0.0)
            im.fill(0.0)
            for (i in n - 1 downTo 0) {
                val v = x[f * 160 + i] - mean
                val before = if (i > 0) x[f * 160 + i - 1] - mean else v
                re[i] = (v - 0.97 * before) * window[i]
            }
            fft.run(re, im)
            for (b in 0 until 80) {
                var s = 0.0
                for (k in 0 until 256) s += weights[b][k] * (re[k] * re[k] + im[k] * im[k])
                out[f * 80 + b] = ln(max(s, 1.1920929e-7)).toFloat()
            }
        }
        for (b in 0 until 80) {
            var mean = 0.0
            for (f in 0 until frames) mean += out[f * 80 + b]
            for (f in 0 until frames) out[f * 80 + b] -= (mean / frames).toFloat()
        }
        return out
    }

    /** The beginning and the end below -60 dB of the peak are cut off, then the peak is limited to 0.8
     *  and 0.2 s of silence added. The cut is at a multiple of 40 ms, the length of a speech token. */
    fun trim(c: Clip): Clip {
        val x = c.samples
        val hop = c.rate / 50
        val level = FloatArray(x.size / hop) { f -> var s = 0f; for (i in f * hop until (f + 1) * hop) s += x[i] * x[i]; sqrt(s / hop) }
        val top = level.maxOrNull() ?: return c
        val first = level.indexOfFirst { it > top / 100 }
        val last = level.indexOfLast { it > top / 100 }
        if (first < 0) return c
        val part = x.copyOfRange(max(0, first - 2) / 2 * 2 * hop, minOf(x.size, (last + 3) * hop))
        val peak = part.maxOf { abs(it) }
        val gain = if (peak > 0.8f) 0.8f / peak else 1f
        return Clip(FloatArray(part.size + c.rate / 5) { if (it < part.size) part[it] * gain else 0f }, c.rate)
    }

    /** Windowed-sinc resampling. */
    fun resample(x: FloatArray, from: Int, to: Int): FloatArray {
        if (from == to) return x
        val cut = minOf(1.0, to.toDouble() / from) * 0.95
        val half = (24 / cut).toInt()
        return FloatArray((x.size.toLong() * to / from).toInt()) { i ->
            val at = i.toDouble() * from / to
            val c = at.toInt()
            var s = 0.0
            for (j in max(0, c - half)..minOf(x.size - 1, c + half)) {
                val d = at - j
                if (abs(d) >= half) continue
                val w = 0.42 + 0.5 * cos(PI * d / half) + 0.08 * cos(2 * PI * d / half)
                s += x[j] * w * cut * if (abs(d) < 1e-9) 1.0 else sin(PI * d * cut) / (PI * d * cut)
            }
            s.toFloat()
        }
    }

    /** f(|X|²) for each frame and bin, of the signal extended by reflection by [pad]. */
    private fun stft(x: FloatArray, n: Int, hop: Int, pad: Int, window: FloatArray, frames: Int, f: (Float) -> Float): FloatArray {
        require(x.size > n) { "the recording is too short" }
        val bins = n / 2 + 1
        val out = FloatArray(frames * bins)
        val fft = Fft(n)
        val re = DoubleArray(n)
        val im = DoubleArray(n)
        for (t in 0 until frames) {
            for (i in 0 until n) {
                var j = t * hop + i - pad
                if (j < 0) j = -j
                if (j >= x.size) j = 2 * (x.size - 1) - j
                re[i] = x[j].toDouble() * window[i]
                im[i] = 0.0
            }
            fft.run(re, im)
            for (k in 0 until bins) out[t * bins + k] = f((re[k] * re[k] + im[k] * im[k]).toFloat())
        }
        return out
    }

    private fun apply(bank: Array<FloatArray>, p: FloatArray, bins: Int, f: (Float) -> Float): FloatArray {
        val frames = p.size / bins
        return FloatArray(frames * bank.size) { i ->
            val t = i / bank.size
            val w = bank[i % bank.size]
            var s = 0f
            for (k in 0 until bins) s += w[k] * p[t * bins + k]
            f(s)
        }
    }

    /** librosa.filters.mel with its defaults. */
    private fun slaney(rate: Int, n: Int, mels: Int): Array<FloatArray> {
        val step = 200.0 / 3
        val log = ln(6.4) / 27
        fun mel(f: Double) = if (f < 1000) f / step else 15 + ln(f / 1000) / log
        fun hz(m: Double) = if (m < 15) m * step else 1000 * exp(log * (m - 15))
        val p = DoubleArray(mels + 2) { hz(mel(rate / 2.0) * it / (mels + 1)) }
        return Array(mels) { b ->
            FloatArray(n / 2 + 1) { k ->
                val f = k.toDouble() * rate / n
                (max(0.0, minOf((f - p[b]) / (p[b + 1] - p[b]), (p[b + 2] - f) / (p[b + 2] - p[b + 1]))) * 2 / (p[b + 2] - p[b])).toFloat()
            }
        }
    }

    /** Mixed radix, for sizes with small prime factors. */
    class Fft(private val n: Int) {
        private val c = DoubleArray(n) { cos(2 * PI * it / n) }
        private val s = DoubleArray(n) { -sin(2 * PI * it / n) }
        private val tr = DoubleArray(n)
        private val ti = DoubleArray(n)

        fun run(re: DoubleArray, im: DoubleArray) {
            re.copyInto(tr)
            im.copyInto(ti)
            step(tr, ti, 0, 1, re, im, 0, n)
        }

        // transform of xr[from + i * stride], i < size, into yr[to...]
        private fun step(xr: DoubleArray, xi: DoubleArray, from: Int, stride: Int, yr: DoubleArray, yi: DoubleArray, to: Int, size: Int) {
            if (size == 1) {
                yr[to] = xr[from]
                yi[to] = xi[from]
                return
            }
            val p = if (size % 2 == 0) 2 else (3..size step 2).first { size % it == 0 }
            val m = size / p
            for (r in 0 until p) step(xr, xi, from + r * stride, stride * p, yr, yi, to + r * m, m)
            val ar = DoubleArray(p)
            val ai = DoubleArray(p)
            for (k in 0 until m) {
                for (r in 0 until p) {
                    val w = (r * k * stride) % n
                    val a = yr[to + r * m + k]
                    val b = yi[to + r * m + k]
                    ar[r] = a * c[w] - b * s[w]
                    ai[r] = a * s[w] + b * c[w]
                }
                for (q in 0 until p) {
                    var a = 0.0
                    var b = 0.0
                    for (r in 0 until p) {
                        val w = (r * q % p) * (n / p)
                        a += ar[r] * c[w] - ai[r] * s[w]
                        b += ar[r] * s[w] + ai[r] * c[w]
                    }
                    yr[to + q * m + k] = a
                    yi[to + q * m + k] = b
                }
            }
        }
    }
}
