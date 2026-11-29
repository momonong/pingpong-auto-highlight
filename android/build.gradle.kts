plugins {
    id("com.android.application") version "9.4.1"
    id("org.jetbrains.kotlin.plugin.compose") version "2.4.21"
}

val driveFileId = providers.gradleProperty("highlightcraftDriveFileId").orElse("").get()
require(driveFileId.isEmpty() || driveFileId.matches(Regex("[A-Za-z0-9_-]{10,128}"))) {
    "highlightcraftDriveFileId must be a Google Drive file ID."
}

android {
    namespace = "me.momonong.highlightcraft"
    compileSdk = 37
    defaultConfig {
        applicationId = "me.momonong.highlightcraft"
        minSdk = 28
        targetSdk = 37
        versionCode = 5
        versionName = "0.2.3"
        buildConfigField("String", "DRIVE_UPDATE_FILE_ID", "\"" + driveFileId + "\"")
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    testOptions.unitTests.isIncludeAndroidResources = true
    packaging.resources.excludes += "/META-INF/{AL2.0,LGPL2.1}"
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2026.09.00")
    implementation(composeBom)
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.core:core-ktx:1.19.1")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.11.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.11.0")
    implementation("androidx.window:window:1.5.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")
    implementation("com.squareup.okhttp3:okhttp:5.5.1")
    implementation("com.google.code.gson:gson:2.14.0")
    constraints {
        implementation("androidx.annotation:annotation-experimental:1.5.1")
        implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.11.0")
    }
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.17")
    testImplementation("androidx.test:core:1.7.0")
    testImplementation("androidx.test:runner:1.7.0")
    testImplementation("androidx.test.ext:junit:1.3.0")
    testImplementation(composeBom)
    testImplementation("androidx.compose.ui:ui-test-junit4")
    testImplementation("com.google.code.findbugs:jsr305:3.0.2")
}

tasks.withType<Test>().configureEach {
    providers.environmentVariable("HIGHLIGHTCRAFT_ROBOLECTRIC_DIR").orNull?.let {
        systemProperty("robolectric.offline", "true")
        systemProperty("robolectric.dependency.dir", it)
    }
    for (name in listOf("HIGHLIGHTCRAFT_SCREENSHOTS","HIGHLIGHTCRAFT_TEST_SERVER")) {
        providers.environmentVariable(name).orNull?.let { systemProperty(name, it) }
    }
    maxHeapSize = "2g"
    maxParallelForks = 1
}
