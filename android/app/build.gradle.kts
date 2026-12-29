plugins {
    // Kotlin is compiled by AGP's built-in Kotlin support
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "io.github.kazeevn.cosyvoice"
    compileSdk {
        version = release(37) { minorApiLevel = 2 }
    }
    ndkVersion = "30.0.16248370"

    defaultConfig {
        applicationId = "io.github.kazeevn.cosyvoice"
        if (project.hasProperty("cosyvoice.bench")) applicationIdSuffix = ".bench"
        // built for a Pixel 8a running Android 17
        minSdk = 37
        targetSdk = 37
        versionCode = 1
        versionName = "1.0-cosyvoice3-0.5b-2512"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild {
            cmake {
                // optimized in debug builds as well
                arguments += listOf("-DANDROID_STL=c++_static", "-DANDROID_PLATFORM=latest", "-DCMAKE_BUILD_TYPE=Release")
                targets += "cosyvoice"
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "4.4.5"
        }
    }

    signingConfigs {
        // Release signing from the environment or ~/.gradle/gradle.properties;
        // falls back to the debug key so that a locally built APK installs.
        create("release") {
            val store = (findProperty("cosyvoice.keystore") ?: System.getenv("COSYVOICE_KEYSTORE"))?.toString()
            if (store != null && file(store).exists()) {
                storeFile = file(store)
                storePassword = (findProperty("cosyvoice.keystore.password") ?: System.getenv("COSYVOICE_KEYSTORE_PASSWORD"))?.toString()
                keyAlias = (findProperty("cosyvoice.key.alias") ?: System.getenv("COSYVOICE_KEY_ALIAS"))?.toString()
                keyPassword = (findProperty("cosyvoice.key.password") ?: System.getenv("COSYVOICE_KEY_PASSWORD"))?.toString()
            } else {
                val debug = getByName("debug")
                storeFile = debug.storeFile
                storePassword = debug.storePassword
                keyAlias = debug.keyAlias
                keyPassword = debug.keyPassword
            }
        }
    }

    buildTypes {
        release {
            // the test runner needs classes that R8 removes: device_test.sh builds without it
            val shrink = !project.hasProperty("cosyvoice.tests") && !project.hasProperty("cosyvoice.bench")
            isMinifyEnabled = shrink
            isShrinkResources = shrink
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = signingConfigs.getByName("release")
        }
    }
    // the tests on the device run against the app that is installed: a second copy would need 1.5 GB
    testBuildType = "release"

    buildFeatures { compose = true }

    androidResources {
        // the models are mapped straight from the APK, never copied
        noCompress += listOf("tflite", "bin", "onnx", "voice")
    }

    packaging {
        // LiteRT looks for the TPU dispatch library in nativeLibraryDir, so the
        // libraries must be extracted ("Dispatch library not found" otherwise)
        jniLibs.useLegacyPackaging = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    // libLiteRt.so and the GPU accelerator, dispatch library for the Tensor TPU
    implementation("com.google.ai.edge.litert:litert:2.5.0")
    implementation("com.google.ai.edge.litert:litert-gpu:2.5.0")
    implementation("com.google.ai.edge.litert:litert-npu-runtime-google-tensor:2.5.0")
    // speech tokenizer and speaker encoder, for voice cloning
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")

    implementation(platform("androidx.compose:compose-bom:2026.12.00"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.activity:activity-compose:1.13.1")
    implementation("androidx.core:core-ktx:1.20.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.11.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20261213")
    androidTestImplementation("androidx.test:runner:1.7.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
}

val checkModelAssets = tasks.register("checkModelAssets") {
    val assets = file("src/main/assets/cosyvoice")
    doLast {
        val missing = listOf(
            "llm_prefill_gpu.tflite", "llm_decode_cpu.tflite", "speech_emb.bin", "text_emb.bin",
            "flow.bin", "dit_a.tflite", "dit_b.tflite", "f0.tflite", "hift.tflite", "hift.bin",
            "tokenizer.bin", "speech_tokenizer.onnx", "campplus.onnx",
        ).filter { !assets.resolve(it).exists() }
        if (missing.isNotEmpty()) throw GradleException("Missing in $assets: $missing. Make them with convert/all.sh (see README.md).")
    }
}
tasks.named("preBuild") { dependsOn(checkModelAssets) }

// Built-in voices: use -Pcosyvoice.voices / COSYVOICE_VOICES, or gitignored android/voices/ if present;
// otherwise fall back to the public-domain LibriVox voices in src/main/voices/.
abstract class StageVoicesTask : DefaultTask() {
    @get:InputDirectory
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val sourceDir: DirectoryProperty

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @TaskAction
    fun run() {
        val src = sourceDir.get().asFile
        val dst = outputDir.get().asFile.resolve("cosyvoice/voices")
        dst.deleteRecursively()
        dst.mkdirs()
        val manifest = src.resolve("voices.json")
        if (!manifest.exists()) throw GradleException("Missing $manifest")
        manifest.copyTo(dst.resolve("voices.json"), overwrite = true)
        src.listFiles { f -> f.isFile && f.extension == "voice" }.orEmpty().forEach {
            it.copyTo(dst.resolve(it.name), overwrite = true)
        }
    }
}

val voicesSourceDir = (findProperty("cosyvoice.voices") ?: System.getenv("COSYVOICE_VOICES"))?.toString()?.let(::file)
    ?: rootProject.file("voices").takeIf { it.isDirectory }
    ?: file("src/main/voices")

androidComponents {
    onVariants { variant ->
        val task = tasks.register<StageVoicesTask>("stage${variant.name.replaceFirstChar(Char::uppercase)}Voices") {
            sourceDir.set(voicesSourceDir)
        }
        variant.sources.assets?.addGeneratedSourceDirectory(task, StageVoicesTask::outputDir)
    }
}

// The debug keystore (release fallback) is created by the debug signing validation.
tasks.matching { it.name == "validateSigningRelease" }.configureEach { dependsOn("validateSigningDebug") }
