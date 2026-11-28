plugins {
    id("com.android.application")
}

android {
    namespace = "com.watchman.app"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.watchman.app"
        minSdk = 24
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"

        // 改成你的 PWA 地址；手机与服务器需在同一网络。
        // 构建时可用 -PwatchmanAppUrl=http://x.x.x.x:8080/index.html 覆盖。
        val appUrl = (project.findProperty("watchmanAppUrl") as String?)
            ?: "http://192.168.1.10:8080/index.html"
        buildConfigField("String", "APP_URL", "\"$appUrl\"")
    }

    buildFeatures {
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
}

dependencies {
    // 无第三方依赖：只用 Android 框架自带的 WebView，方便离线构建
}
