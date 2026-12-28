package io.github.kazeevn.cosyvoice

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FeaturesTest {
    // as in convert/feature_fixture.py
    private fun signal(rate: Int) = FloatArray(rate) {
        val t = it.toDouble() / rate
        (0.3 * sin(2 * PI * 220 * t) + 0.2 * sin(2 * PI * (1000 + 1500 * t) * t) * t + 0.01 * sin(1e4 * t * t)).toFloat()
    }

    private fun check(name: String, got: FloatArray, mels: Int) {
        val e = JSONObject(javaClass.getResource("/features.json")!!.readText()).getJSONObject(name)
        assertEquals(name, e.getInt("frames"), got.size / mels)
        val v = e.getJSONArray("values")
        var worst = 0.0
        for (i in 0 until v.length()) for (j in 0 until mels) worst = maxOf(worst, abs(v.getJSONArray(i).getDouble(j) - got[i * 7 * mels + j]))
        println("$name: max error $worst")
        assertTrue("$name: $worst", worst < 0.01)
    }

    @Test fun whisper() = check("whisper", Features.whisper(signal(16000)), 128)

    @Test fun mel() = check("mel", Features.mel(signal(24000)), 80)

    @Test fun kaldi() = check("kaldi", Features.kaldi(signal(16000)), 80)

    @Test
    fun resample() {
        val x = FloatArray(48000) { sin(2 * PI * 440 * it / 48000).toFloat() }
        for (rate in listOf(16000, 24000, 44100)) {
            val y = Features.resample(x, 48000, rate)
            assertEquals(rate, y.size)
            for (i in 500 until rate - 500) assertEquals(sin(2 * PI * 440 * i / rate), y[i].toDouble(), 2e-3)
        }
        // above the new Nyquist frequency: gone
        val high = Features.resample(FloatArray(48000) { sin(2 * PI * 11000 * it / 48000).toFloat() }, 48000, 16000)
        assertTrue(high.drop(500).dropLast(500).all { abs(it) < 2e-3 })
    }

    @Test
    fun trim() {
        val x = FloatArray(48000) { if (it in 12000 until 36000) sin(it * 0.1f) else 0f }
        val c = Features.trim(Clip(x, 16000))
        assertEquals(1.5 + 0.2 + 0.1, c.seconds.toDouble(), 0.07)
        assertEquals(0.8f, c.samples.max(), 0.01f)
    }
}
