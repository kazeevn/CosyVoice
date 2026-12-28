package io.github.kazeevn.cosyvoice

import android.app.Activity
import android.content.Intent
import android.media.AudioFormat
import android.os.Bundle
import android.speech.tts.SynthesisCallback
import android.speech.tts.SynthesisRequest
import android.speech.tts.TextToSpeech
import android.speech.tts.TextToSpeechService
import android.speech.tts.Voice
import android.util.Log
import java.util.Locale

/** The system text-to-speech engine. */
class CosyTtsService : TextToSpeechService() {
    @Volatile private var stopped = false
    @Volatile private var speaking = false

    override fun onCreate() {
        super.onCreate()
        // so that the first request doesn't wait for all of it
        Speech.prepare(this)
    }

    override fun onIsLanguageAvailable(lang: String?, country: String?, variant: String?): Int {
        val l = Languages.find(lang) ?: return TextToSpeech.LANG_NOT_SUPPORTED
        val exact = !country.isNullOrEmpty() && (l.country.equals(country, true) || l.isO3Country.equals(country, true))
        return if (exact) TextToSpeech.LANG_COUNTRY_AVAILABLE else TextToSpeech.LANG_AVAILABLE
    }

    private var language: Locale = Languages.LOCALES.first()

    override fun onGetLanguage(): Array<String> = arrayOf(language.isO3Language, language.isO3Country, "")

    override fun onLoadLanguage(lang: String?, country: String?, variant: String?): Int {
        Languages.find(lang)?.let { language = it }
        return onIsLanguageAvailable(lang, country, variant)
    }

    override fun onStop() {
        stopped = true
        // not what the app's own screen may be saying
        if (speaking) Speech.cancel()
    }

    override fun onGetVoices(): List<Voice> = Voices.all(this).flatMap { v ->
        Languages.LOCALES.map { Voice(name(it, v), it, Voice.QUALITY_VERY_HIGH, Voice.LATENCY_VERY_HIGH, false, emptySet()) }
    }

    override fun onIsValidVoiceName(voiceName: String?): Int = if (parse(voiceName) != null) TextToSpeech.SUCCESS else TextToSpeech.ERROR

    override fun onLoadVoice(voiceName: String?): Int = onIsValidVoiceName(voiceName)

    override fun onGetDefaultVoiceNameFor(lang: String?, country: String?, variant: String?): String? =
        Languages.find(lang)?.let { name(it, Voices.find(this, Settings(this).voice)) }

    private fun name(l: Locale, v: VoiceInfo) = "${l.toLanguageTag()}$SEPARATOR${v.id}"

    private fun parse(name: String?): Pair<Locale, VoiceInfo>? {
        val (tag, id) = name?.split(SEPARATOR, limit = 2)?.takeIf { it.size == 2 } ?: return null
        val l = Languages.LOCALES.firstOrNull { it.toLanguageTag() == tag } ?: return null
        return Voices.all(this).firstOrNull { it.id == id }?.let { l to it }
    }

    override fun onSynthesizeText(request: SynthesisRequest, callback: SynthesisCallback) {
        stopped = false
        val settings = Settings(this)
        val chosen = parse(request.voiceName)
        val locale = chosen?.first ?: Languages.find(request.language)
        if (locale == null) {
            callback.error(TextToSpeech.ERROR_INVALID_REQUEST)
            return
        }
        val text = request.charSequenceText?.toString().orEmpty()
        val r = Request(
            text, chosen?.second ?: Voices.find(this, settings.voice),
            // a Russian or Chinese sentence stays one whatever language the app asked for
            language = Languages.detect(text, latin = locale.language),
            style = settings.style, steps = settings.steps, speed = (request.speechRate / 100f).coerceIn(0.5f, 2f),
        )
        if (callback.start(Speech.SAMPLE_RATE, AudioFormat.ENCODING_PCM_16BIT, 1) != TextToSpeech.SUCCESS) return
        val most = callback.maxBufferSize
        speaking = true
        try {
            Speech.speak(this, r) { pcm ->
                val bytes = pcm.toBytes()
                var at = 0
                while (at < bytes.size && !stopped) {
                    val n = minOf(most, bytes.size - at)
                    if (callback.audioAvailable(bytes, at, n) != TextToSpeech.SUCCESS) return@speak false
                    at += n
                }
                !stopped
            }
            callback.done()
        } catch (e: Exception) {
            Log.e("CosyVoice", "synthesis failed", e)
            callback.error(TextToSpeech.ERROR_SYNTHESIS)
        } finally {
            speaking = false
        }
    }

    private companion object {
        const val SEPARATOR = "-x-cosy-"
    }
}

/** Answers CHECK_TTS_DATA: everything ships with the app. */
class CheckVoiceDataActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val voices = ArrayList(Languages.LOCALES.map { "${it.isO3Language}-${it.isO3Country}" })
        setResult(
            TextToSpeech.Engine.CHECK_VOICE_DATA_PASS,
            Intent().putStringArrayListExtra(TextToSpeech.Engine.EXTRA_AVAILABLE_VOICES, voices)
                .putStringArrayListExtra(TextToSpeech.Engine.EXTRA_UNAVAILABLE_VOICES, arrayListOf()),
        )
        finish()
    }
}

/** The sentence behind "Listen to an example" in the system settings. */
class GetSampleTextActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val samples = mapOf(
            "ru" to "Здравствуйте! Так звучит синтез речи на этом телефоне.", "en" to "Hello! This is how speech synthesis sounds on this phone.",
            "zh" to "你好！这是这部手机上的语音合成效果。", "ja" to "こんにちは。この電話の音声合成はこのように聞こえます。", "ko" to "안녕하세요! 이 휴대폰의 음성 합성은 이렇게 들립니다.",
            "de" to "Hallo! So klingt die Sprachausgabe auf diesem Telefon.", "es" to "¡Hola! Así suena la síntesis de voz en este teléfono.",
            "fr" to "Bonjour ! Voici la synthèse vocale de ce téléphone.", "it" to "Ciao! Così suona la sintesi vocale su questo telefono.",
        )
        val l = Languages.find(intent.getStringExtra("language"))?.language ?: "ru"
        setResult(TextToSpeech.LANG_AVAILABLE, Intent().putExtra("sampleText", samples[l]))
        finish()
    }
}
