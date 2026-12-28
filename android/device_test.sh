#!/bin/bash
# device_test.sh [--no-install] [TEST]: runs the tests on the phone in an unshrunk build of the app (install the
# release again afterwards); the speech ends up in work/device/.
set -euo pipefail
export ANDROID_SERIAL=${ANDROID_SERIAL:-$(adb devices -l | awk '/model:Pixel_8a/{print $1; exit}')}
cd "$(dirname "$0")"
P=io.github.kazeevn.cosyvoice
./gradlew -q -Pcosyvoice.tests :app:assembleRelease :app:assembleReleaseAndroidTest
[ "${1:-}" = --no-install ] || adb install -r app/build/outputs/apk/release/app-release.apk
adb install -r app/build/outputs/apk/androidTest/release/app-release-androidTest.apk
adb logcat -c
adb shell am instrument -w ${2:+-e class $P.DeviceTest#$2} $P.test/androidx.test.runner.AndroidJUnitRunner
adb logcat -d -s CosyVoiceTest:I CosyVoice:I | cut -c1-200
mkdir -p work/device && adb pull -q /sdcard/Android/data/$P/files/test/. work/device/
