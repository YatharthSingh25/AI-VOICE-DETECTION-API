import base64
import io
import librosa
import numpy as np

def detect_voice(base64_audio: str, language: str):
    try:
        # Decode audio
        audio_bytes = base64.b64decode(base64_audio)
        audio_buffer = io.BytesIO(audio_bytes)

        # Load audio
        y, sr = librosa.load(audio_buffer, sr=None)

        # ===== Feature Extraction =====

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc)
        mfcc_std = np.std(mfcc)

        zcr = librosa.feature.zero_crossing_rate(y)
        zcr_mean = np.mean(zcr)

        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        spectral_centroid_mean = np.mean(spectral_centroid)

        spectralral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        spectral_bandwidth_mean = np.mean(spectralral_bandwidth)

        # ===== Decision Logic =====

        score = 0

        if mfcc_std < 20:
            score += 1

        if zcr_mean < 0.05:
            score += 1

        if spectral_bandwidth_mean < 1500:
            score += 1

        if score >= 2:
            classification = "AI_GENERATED"
            confidence = min(0.6 + 0.1 * score, 0.95)
        else:
            classification = "HUMAN"
            confidence = min(0.6 + 0.1 * (3 - score), 0.95)

        return classification, confidence

    except Exception as e:
        raise Exception("Audio processing failed")