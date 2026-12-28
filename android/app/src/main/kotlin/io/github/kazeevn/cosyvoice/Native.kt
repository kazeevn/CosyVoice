package io.github.kazeevn.cosyvoice

/** The synthesis engine (src/main/cpp/engine.h). */
internal object Native {
    fun interface Sink {
        /** 24 kHz mono, in order, on the thread that called [speak]; returns whether to go on. */
        fun audio(samples: ShortArray): Boolean
    }

    init {
        System.loadLibrary("cosyvoice")
    }

    external fun create(
        libDir: String, cacheDir: String, names: Array<String>, fds: IntArray, offsets: LongArray, sizes: LongArray,
    ): Long

    external fun destroy(engine: Long)

    /** Makes the running [speak] return early; from any thread. */
    external fun cancel(engine: Long)

    /** Returns first audio, total, LLM, flow, vocoder, audio duration (ms); speech tokens; flow windows. */
    external fun speak(
        engine: Long, system: IntArray, segments: Array<IntArray>, voice: ByteArray,
        steps: Int, seed: Int, promptLlm: Boolean, speed: Float, sink: Sink,
    ): DoubleArray
}
