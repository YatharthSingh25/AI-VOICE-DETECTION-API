API_KEY = "sk_test_123456789"

from fastapi import FastAPI, Header
from pydantic import BaseModel
from detector import detect_voice

app = FastAPI(title="AI Voice Detection API")

class VoiceRequest(BaseModel):
    language: str
    audioFormat: str
    audioBase64: str

@app.post("/detect")
def detect(
    request: VoiceRequest,
    x_api_key: str = Header(...)
):
    # API key validation
    if x_api_key != API_KEY:
        return {
            "status": "error",
            "message": "Invalid API key"
        }

    # STEP 6: Language validation
    SUPPORTED_LANGS = ["Tamil", "English", "Hindi", "Malayalam", "Telugu"]
    if request.language not in SUPPORTED_LANGS:
        return {
            "status": "error",
            "message": "Unsupported language"
        }

    # Audio format validation
    if request.audioFormat.lower() != "mp3":
        return {
            "status": "error",
            "message": "Only mp3 format supported"
        }

    # Call detector logic
    classification, confidence = detect_voice(
        request.audioBase64,
        request.language
    )

    # STEP 5: Explanation
    if classification == "AI_GENERATED":
        explanation = "Unnatural pitch smoothness and low variance detected"
    else:
        explanation = "Natural pitch variation and speech dynamics detected"

    return {
        "status": "success",
        "language": request.language,
        "classification": classification,
        "confidenceScore": round(confidence, 2),
        "explanation": explanation
    }