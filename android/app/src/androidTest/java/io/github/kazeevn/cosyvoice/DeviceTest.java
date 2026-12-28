package io.github.kazeevn.cosyvoice;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import android.content.Context;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.speech.tts.Voice;
import android.util.Log;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.File;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** On the phone, through the system's text-to-speech API. The WAV files are left in the app's external files directory. */
@RunWith(AndroidJUnit4.class)
public class DeviceTest {
    private final Context app = InstrumentationRegistry.getInstrumentation().getTargetContext();
    private final File out = app.getExternalFilesDir("test");
    private TextToSpeech tts;

    @Before
    public void connect() throws Exception {
        CountDownLatch ready = new CountDownLatch(1);
        AtomicInteger status = new AtomicInteger(-1);
        tts = new TextToSpeech(app, s -> { status.set(s); ready.countDown(); }, app.getPackageName());
        assertTrue(ready.await(30, TimeUnit.SECONDS));
        assertEquals(TextToSpeech.SUCCESS, status.get());
    }

    @After
    public void disconnect() {
        tts.shutdown();
    }

    /** Seconds of speech. */
    private double synthesize(String name, String text) throws Exception {
        CountDownLatch done = new CountDownLatch(1);
        AtomicInteger error = new AtomicInteger(0);
        tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
            @Override public void onStart(String id) {}
            @Override public void onDone(String id) { done.countDown(); }
            @Override public void onError(String id) { onError(id, -1); }
            @Override public void onError(String id, int code) { error.set(code); done.countDown(); }
        });
        File f = new File(out, name + ".wav");
        long t = SystemClock.elapsedRealtime();
        assertEquals(TextToSpeech.SUCCESS, tts.synthesizeToFile(text, new Bundle(), f, name));
        assertTrue(name + ": timeout", done.await(120, TimeUnit.SECONDS));
        assertEquals(name, 0, error.get());
        double seconds = (f.length() - 44) / 48000.;
        Log.i("CosyVoiceTest", String.format(Locale.ROOT, "%s: %.1f s of speech in %.1f s", name, seconds, (SystemClock.elapsedRealtime() - t) / 1e3));
        return seconds;
    }

    private void in(String tag, String text, double min, double max) throws Exception {
        assertTrue(tag, tts.setLanguage(Locale.forLanguageTag(tag)) >= TextToSpeech.LANG_AVAILABLE);
        double s = synthesize(tag, text);
        assertTrue(tag + ": " + s, s > min && s < max);
    }

    @Test public void russian() throws Exception { in("ru-RU", "Встреча состоится 15 марта в 10:30. Билет стоит 1500 руб., а скидка — 20%.", 5, 16); }
    @Test public void english() throws Exception { in("en-US", "The quick brown fox jumps over 12 lazy dogs.", 2, 7); }
    @Test public void chinese() throws Exception { in("zh-CN", "今天天气很好，我们一起去公园散步吧。", 2, 7); }
    @Test public void japanese() throws Exception { in("ja-JP", "こんにちは。今日はとてもいい天気ですね。", 2, 7); }
    @Test public void korean() throws Exception { in("ko-KR", "안녕하세요. 오늘은 날씨가 정말 좋네요.", 2, 7); }
    @Test public void german() throws Exception { in("de-DE", "Guten Tag! Heute ist das Wetter wirklich schön.", 2, 7); }
    @Test public void spanish() throws Exception { in("es-ES", "¡Buenos días! Hoy hace muy buen tiempo.", 1.5, 7); }
    @Test public void french() throws Exception { in("fr-FR", "Bonjour ! Il fait vraiment beau aujourd'hui.", 1.5, 7); }
    @Test public void italian() throws Exception { in("it-IT", "Buongiorno! Oggi il tempo è davvero bello.", 1.5, 7); }

    @Test
    public void nothingToSay() throws Exception {
        tts.setLanguage(Locale.forLanguageTag("ru-RU"));
        synthesize("nothing", "…");
        assertTrue(synthesize("after-nothing", "Проверка.") > 0.4);
    }

    @Test
    public void rate() throws Exception {
        tts.setLanguage(Locale.forLanguageTag("ru-RU"));
        double normal = synthesize("rate-1", "Скорость речи можно менять.");
        tts.setSpeechRate(2f);
        assertEquals(normal / 2, synthesize("rate-2", "Скорость речи можно менять."), 0.1);
    }

    @Test
    public void stop() throws Exception {
        tts.setLanguage(Locale.forLanguageTag("ru-RU"));
        synthesize("warm-up", "Проверка.");
        for (int delay : new int[] {0, 300, 1500, 5000}) {
            tts.speak("Это очень длинное предложение, которое будет прервано задолго до того, как оно закончится, потому что ждать его нет смысла.", TextToSpeech.QUEUE_FLUSH, null, "long");
            Thread.sleep(delay);
            tts.stop();
            long t = SystemClock.elapsedRealtime();
            synthesize("after-stop", "Проверка.");
            t = SystemClock.elapsedRealtime() - t;
            assertTrue("after " + delay + " ms: " + t, t < 15000);
        }
    }

    @Test
    public void voices() {
        int russian = 0;
        for (Voice v : tts.getVoices()) if (v.getLocale().getLanguage().equals("ru")) russian++;
        assertTrue(russian >= 4);
        assertEquals(TextToSpeech.LANG_NOT_SUPPORTED, tts.isLanguageAvailable(Locale.forLanguageTag("pl-PL")));
    }

    /** The records of a synthesis through SynthesisProvider: seconds of speech, or -1 if the stream was cut off. */
    private double provide(String id, String text, long cancelAfter) throws Exception {
        Bundle opts = new Bundle();
        opts.putString("id", id);
        opts.putString("text", text);
        opts.putString("voice", Voices.INSTANCE.builtIn(app).get(0).getId());
        opts.putString("language", "ru-RU");
        Uri uri = Uri.parse("content://" + app.getPackageName() + ".synthesis");
        int bytes = 0;
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(
                app.getContentResolver().openTypedAssetFileDescriptor(Uri.withAppendedPath(uri, "synthesize"), "*/*", opts).createInputStream()))) {
            if (cancelAfter >= 0) {
                Thread.sleep(cancelAfter);
                app.getContentResolver().call(uri, "cancel", id, null);
            }
            for (int tag; (tag = in.read()) != 'E'; ) {
                if (tag == -1) return -1;
                assertEquals(tag == 'X' ? in.readUTF() : "record", 'A', tag);
                byte[] pcm = new byte[in.readInt()];
                in.readFully(pcm);
                bytes += pcm.length;
            }
        }
        return bytes / 48000.;
    }

    @Test
    public void provider() throws Exception {
        Bundle voices = app.getContentResolver().call(Uri.parse("content://" + app.getPackageName() + ".synthesis"), "voices", null, null);
        assertEquals(voices.getStringArray("voices").length, voices.getStringArray("names").length);
        assertEquals(9, voices.getStringArray("languages").length);
        double s = provide("1", "Мы собирались друг у друга, где, кроме своих мундиров, не видали ничего.", -1);
        assertTrue("" + s, s > 3 && s < 9);
        assertEquals(-1, provide("2", "Это очень длинное предложение, которое будет прервано задолго до того, как оно закончится, потому что ждать его нет смысла.", 300), 0);
        assertTrue(provide("3", "Проверка.", -1) > 0.4);
        assertEquals(0, provide("4", "…", -1), 0);
    }

    /** Two requests under way against one after another, taking turns because the phone warms up. */
    @Test
    public void overlap() throws Exception {
        String[] text = {
            "Мы собирались друг у друга, где, кроме своих мундиров, не видали ничего.", "Что было делать?",
            "Один только человек принадлежал нашему обществу, не будучи военным.", "Ему было около тридцати пяти лет, и мы за то почитали его стариком.",
            "Опытность давала ему перед нами многие преимущества.", "Никто не знал ни его состояния, ни его доходов."};
        provide("warm-up", "Проверка.", -1);
        double[] alone = new double[text.length];
        for (int round = 0; round < 2; round++) {
            for (int threads = 1; threads <= 2; threads++) {
                ExecutorService pool = Executors.newFixedThreadPool(threads);
                long t = SystemClock.elapsedRealtime();
                List<Future<Double>> all = new ArrayList<>();
                for (int i = 0; i < text.length; i++) {
                    String id = round + "-" + threads + "-" + i, s = text[i];
                    all.add(pool.submit(() -> provide(id, s, -1)));
                }
                double sum = 0;
                for (int i = 0; i < text.length; i++) {
                    double s = all.get(i).get();
                    if (threads == 1) alone[i] = s;
                    assertEquals(text[i], alone[i], s, 0);
                    assertTrue(text[i], s > 0.4);
                    sum += s;
                }
                pool.shutdown();
                double took = (SystemClock.elapsedRealtime() - t) / 1e3;
                Log.i("CosyVoiceTest", String.format(Locale.ROOT, "%d under way: %.1f s of speech in %.1f s, %.2f", threads, sum, took, took / sum));
            }
        }
    }

    /** A clone of the recording behind a built-in voice, against what the original models made of it on the computer. */
    @Test
    public void cloning() throws Exception {
        File f = new File(app.getCacheDir(), "xenia.flac");
        try (InputStream s = InstrumentationRegistry.getInstrumentation().getContext().getAssets().open("xenia.flac")) {
            f.delete();
            Files.copy(s, f.toPath());
        }
        String text = "Мы собирались друг у друга, где, кроме своих мундиров, не видали ничего.";
        long t = SystemClock.elapsedRealtime();
        byte[] mine = Cloner.INSTANCE.clone(app, AudioKt.decode(app, Uri.fromFile(f)), text);
        Log.i("CosyVoiceTest", "cloned in " + (SystemClock.elapsedRealtime() - t) + " ms");
        VoiceInfo ref = null;
        for (VoiceInfo v : Voices.INSTANCE.builtIn(app)) if (v.getId().equals("xenia")) ref = v;
        if (ref != null) {
            ByteBuffer a = ByteBuffer.wrap(mine).order(ByteOrder.LITTLE_ENDIAN);
            ByteBuffer b = ByteBuffer.wrap(ref.read(app)).order(ByteOrder.LITTLE_ENDIAN);
            int texts = a.getInt(4), na = a.getInt(8), nb = b.getInt(8);
            assertEquals(b.getInt(4), texts);
            for (int i = 0; i < texts; i++) assertEquals(b.getInt(12 + 4 * i), a.getInt(12 + 4 * i));
            // the app cuts off silence at the ends: allow for a shift
            double best = 0;
            for (int shift = -10; shift <= 10; shift++) {
                int same = 0;
                for (int i = 0; i < na; i++) if (i + shift >= 0 && i + shift < nb && a.getInt(12 + 4 * (texts + i)) == b.getInt(12 + 4 * (texts + i + shift))) same++;
                best = Math.max(best, (double) same / Math.min(na, nb));
            }
            double ab = 0, aa = 0, bb = 0;
            for (int i = 0; i < 192; i++) {
                double x = a.getFloat(12 + 4 * (texts + na + i)), y = b.getFloat(12 + 4 * (texts + nb + i));
                ab += x * y;
                aa += x * x;
                bb += y * y;
            }
            double cosine = ab / Math.sqrt(aa * bb);
            Log.i("CosyVoiceTest", "tokens " + na + " / " + nb + ", equal " + best + ", speaker similarity " + cosine);
            assertTrue("speaker " + cosine, cosine > 0.95);
            // the int8 model alone changes about 10 %, mostly by one quantization level
            assertTrue("tokens " + best, best > 0.7);
        }

        VoiceInfo v = Voices.INSTANCE.add(app, "Тест", "ru", mine);
        try {
            Voice voice = null;
            for (Voice x : tts.getVoices()) if (x.getName().equals("ru-RU-x-cosy-" + v.getId())) voice = x;
            assertNotNull(voice);
            assertEquals(TextToSpeech.SUCCESS, tts.setVoice(voice));
            assertTrue(synthesize("cloned", "Здравствуйте! Сегодня прекрасная погода, и я предлагаю прогуляться по набережной.") > 3);
        } finally {
            Voices.INSTANCE.delete(app, v);
        }
    }
}
