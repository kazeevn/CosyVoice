package io.github.kazeevn.cosyvoice

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaRecorder
import android.net.Uri
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

fun ShortArray.toBytes(): ByteArray = ByteArray(2 * size).also { ByteBuffer.wrap(it).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().put(this) }

/** Plays audio while it is being made. */
class Player : AutoCloseable {
    private val track = AudioTrack.Builder()
        .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
        .setAudioFormat(AudioFormat.Builder().setSampleRate(Speech.SAMPLE_RATE).setEncoding(AudioFormat.ENCODING_PCM_16BIT).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
        // the synthesis is not held up by playback
        .setBufferSizeInBytes(2 * Speech.SAMPLE_RATE * 2).setTransferMode(AudioTrack.MODE_STREAM).build()
    private var written = 0

    fun write(pcm: ShortArray, active: () -> Boolean): Boolean {
        track.play()
        var at = 0
        while (at < pcm.size) {
            if (!active()) return false
            val n = track.write(pcm, at, pcm.size - at, AudioTrack.WRITE_NON_BLOCKING)
            if (n < 0) return false
            if (n == 0) Thread.sleep(20)
            at += n
        }
        written += pcm.size
        return true
    }

    /** Waits for the end of playback. */
    fun drain(active: () -> Boolean) {
        track.stop()
        while (active() && track.playbackHeadPosition < written && track.playState != AudioTrack.PLAYSTATE_PAUSED) {
            val before = track.playbackHeadPosition
            Thread.sleep(100)
            if (track.playbackHeadPosition == before) break
        }
    }

    override fun close() {
        track.pause()
        track.flush()
        track.release()
    }
}

fun writeWav(out: OutputStream, pcm: List<ShortArray>, rate: Int = Speech.SAMPLE_RATE) {
    val bytes = 2 * pcm.sumOf { it.size }
    val h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
    h.put("RIFF".toByteArray()).putInt(36 + bytes).put("WAVEfmt ".toByteArray()).putInt(16).putShort(1).putShort(1)
    h.putInt(rate).putInt(2 * rate).putShort(2).putShort(16).put("data".toByteArray()).putInt(bytes)
    out.write(h.array())
    pcm.forEach { out.write(it.toBytes()) }
}

/** Mono samples in [-1, 1]. */
class Clip(val samples: FloatArray, val rate: Int) {
    val seconds get() = samples.size.toFloat() / rate
}

/** Records until [active] returns false, [Features.MAX_SECONDS] at most. The caller holds the permission. */
@SuppressLint("MissingPermission")
fun record(active: () -> Boolean, level: (Float) -> Unit): Clip {
    val rate = 48000
    val r = AudioRecord.Builder().setAudioSource(MediaRecorder.AudioSource.UNPROCESSED)
        .setAudioFormat(AudioFormat.Builder().setSampleRate(rate).setChannelMask(AudioFormat.CHANNEL_IN_MONO).setEncoding(AudioFormat.ENCODING_PCM_FLOAT).build())
        .setBufferSizeInBytes(4 * rate).build()
    val out = FloatArray(Features.MAX_SECONDS * rate)
    var n = 0
    try {
        r.startRecording()
        while (active() && n < out.size) {
            val k = r.read(out, n, minOf(rate / 10, out.size - n), AudioRecord.READ_BLOCKING)
            if (k <= 0) break
            level((n until n + k).maxOf { kotlin.math.abs(out[it]) })
            n += k
        }
    } finally {
        r.release()
    }
    return Clip(out.copyOf(n), rate)
}

/** Decodes the first [Features.MAX_SECONDS] of an audio (or video) file. */
fun decode(context: Context, uri: Uri): Clip {
    val x = MediaExtractor()
    x.setDataSource(context, uri, null)
    val track = (0 until x.trackCount).firstOrNull { x.getTrackFormat(it).getString(MediaFormat.KEY_MIME).orEmpty().startsWith("audio/") }
        ?: error("no audio track")
    x.selectTrack(track)
    var format = x.getTrackFormat(track)
    val codec = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!)
    val out = ArrayList<FloatArray>()
    var total = 0
    try {
        codec.configure(format, null, null, 0)
        codec.start()
        val info = MediaCodec.BufferInfo()
        var fed = false
        while (true) {
            if (!fed) {
                val i = codec.dequeueInputBuffer(10_000)
                if (i >= 0) {
                    val n = x.readSampleData(codec.getInputBuffer(i)!!, 0)
                    if (n < 0) codec.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM).also { fed = true }
                    else codec.queueInputBuffer(i, 0, n, x.sampleTime, 0).also { x.advance() }
                }
            }
            val o = codec.dequeueOutputBuffer(info, 10_000)
            if (o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) format = codec.outputFormat
            if (o < 0) continue
            val channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            val b = codec.getOutputBuffer(o)!!.order(ByteOrder.LITTLE_ENDIAN)
            b.position(info.offset).limit(info.offset + info.size)
            val float = format.containsKey(MediaFormat.KEY_PCM_ENCODING) && format.getInteger(MediaFormat.KEY_PCM_ENCODING) == AudioFormat.ENCODING_PCM_FLOAT
            val frames = info.size / channels / (if (float) 4 else 2)
            out += FloatArray(frames) {
                var s = 0f
                repeat(channels) { s += if (float) b.getFloat() else b.getShort() / 32768f }
                s / channels
            }
            total += frames
            codec.releaseOutputBuffer(o, false)
            if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0 || total >= Features.MAX_SECONDS * format.getInteger(MediaFormat.KEY_SAMPLE_RATE)) break
        }
    } finally {
        codec.release()
        x.release()
    }
    val rate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
    val samples = FloatArray(minOf(total, Features.MAX_SECONDS * rate))
    var at = 0
    for (p in out) {
        val n = minOf(p.size, samples.size - at)
        p.copyInto(samples, at, 0, n)
        at += n
    }
    return Clip(samples, rate)
}
