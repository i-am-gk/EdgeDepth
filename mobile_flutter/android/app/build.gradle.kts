plugins {
    id("com.android.application")
    id("kotlin-android")
    id("dev.flutter.flutter-gradle-plugin")
}

android {
    namespace = "com.edgedepth.app"
    compileSdk = flutter.compileSdkVersion
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = JavaVersion.VERSION_17.toString()
    }

    defaultConfig {
        applicationId = "com.edgedepth.app"
        // minSdk 24 (Android 7.0), deliberately above Flutter's old
        // default of 21:
        //  * ONNX Runtime's Android AAR and its arm64 native libraries
        //    target modern 64-bit devices; the Snapdragon 695 target
        //    phone is far above this floor.
        //  * image_picker's camera/gallery flows and current AndroidX
        //    libraries assume API 24+ features in practice.
        //  * It keeps the benchmark honest about the device class being
        //    measured instead of silently supporting much older SoCs.
        minSdk = 24
        targetSdk = flutter.targetSdkVersion
        versionCode = flutter.versionCode
        versionName = flutter.versionName
    }

    buildTypes {
        release {
            // Debug signing so `flutter run --release` works out of the
            // box for on-device benchmarking. Replace with a real signing
            // config before any store distribution.
            signingConfig = signingConfigs.getByName("debug")
            // Required by flutter_onnxruntime (see proguard-rules.pro).
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }
}

flutter {
    source = "../.."
}
