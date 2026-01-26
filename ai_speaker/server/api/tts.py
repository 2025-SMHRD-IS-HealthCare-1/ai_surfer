# backend/api/tts.py
from google.cloud import texttospeech


def synthesize_speech(text: str) -> bytes:
    """
    Google Cloud TTS
    입력된 한국어 텍스트를 WAV(bytes)로 반환
    
    ✅ HOTFIX 2026-01-21:
    - sample_rate_hertz를 44100 고정에서 16000으로 변경
    - 이유: 클라이언트에서 리샘플링 오버헤드 감소, 데이터 전송량 감소
    - 클라이언트는 자신의 출력 장치 SR로 재리샘플링 함
    """
    print(f"[TTS] synthesize_speech 호출: text='{text[:50]}...'")
    
    client = texttospeech.TextToSpeechClient()

    synthesis_input = texttospeech.SynthesisInput(text=text)

    voice = texttospeech.VoiceSelectionParams(
        language_code="ko-KR",
        ssml_gender=texttospeech.SsmlVoiceGender.NEUTRAL,
    )

    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16,
        sample_rate_hertz=16000,   # ✅ 변경: 44100 → 16000 (STT와 동일하게)
        speaking_rate=0.95,
        pitch=0.0,
    )

    print(f"[TTS] audio_config: sr=16000Hz, encoding=LINEAR16")

    response = client.synthesize_speech(
        input=synthesis_input,
        voice=voice,
        audio_config=audio_config,
    )

    audio_bytes = response.audio_content
    print(f"[TTS] synthesize_speech 완료: bytes={len(audio_bytes)}")
    
    return audio_bytes

