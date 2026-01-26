# backend/api/stt_tts_service.py
import io
from typing import Optional, Union

from django.core.files.uploadedfile import UploadedFile

from google.cloud import speech
from google.cloud import texttospeech
from pathlib import Path


# 프로젝트 공통 전제:
# - 마이크: 16kHz, mono
# - 클라이언트가 wav로 업로드
TARGET_SAMPLE_RATE = 16000
LANG_CODE = "ko-KR"



# 기존 상수 그대로 사용한다고 가정
# TARGET_SAMPLE_RATE = 16000
# LANG_CODE = "ko-KR"

def _read_audio_bytes(src: Union[str, Path, bytes, bytearray, object]) -> bytes:
    """
    ✅✅✅ 수정: 입력 타입별로 안전하게 bytes 추출
    - src가 파일경로(str/Path)면: 파일을 열어 bytes 읽기
    - src가 bytes/bytearray면: 그대로 반환
    - src가 Django UploadedFile이면: .read() 또는 .chunks()로 읽기
    """
    if src is None:
        return b""

    # 1) bytes/bytearray
    if isinstance(src, (bytes, bytearray)):
        return bytes(src)

    # 2) Path/str (파일 경로)
    if isinstance(src, (str, Path)):
        p = Path(src)
        if not p.exists() or not p.is_file():
            return b""
        return p.read_bytes()

    # 3) UploadedFile 등 file-like
    #    - .read() 지원하면 우선 사용
    try:
        if hasattr(src, "seek"):
            try:
                src.seek(0)
            except Exception:
                pass

        if hasattr(src, "read"):
            b = src.read()
            if isinstance(b, str):
                b = b.encode("utf-8", errors="ignore")
            if b:
                return b

        # 4) chunks()만 있는 경우 (Django UploadedFile)
        if hasattr(src, "chunks"):
            out = bytearray()
            for chunk in src.chunks():
                out.extend(chunk)
            return bytes(out)

    except Exception:
        return b""

    return b""


def transcribe_audio(audio_file) -> str:
    """
    Google Cloud Speech-to-Text (동기 인식)
    - 입력: wav 파일 경로(str) 또는 bytes/file-like
    - 내부에서 WAV 헤더를 해석해 'raw PCM frames'만 추출해서 Google STT에 전달 (가장 안정적)
    - 출력: 인식 텍스트
    """
    import io
    import wave

    # --- 1) bytes 확보 (파일경로/바이너리 모두 지원) ---
    audio_bytes = b""
    try:
        if isinstance(audio_file, str):
            with open(audio_file, "rb") as f:
                audio_bytes = f.read()
        elif hasattr(audio_file, "read"):
            audio_bytes = audio_file.read()
        elif isinstance(audio_file, (bytes, bytearray)):
            audio_bytes = bytes(audio_file)
        else:
            return ""
    except Exception as e:
        return f"(음성 인식 실패: read_error {e})"

    if not audio_bytes:
        return ""

    # --- 2) WAV 헤더 파싱해서 raw PCM frames만 추출 ---
    try:
        wf = wave.open(io.BytesIO(audio_bytes), "rb")
        ch = wf.getnchannels()
        sw = wf.getsampwidth()          # bytes per sample (PCM16이면 2)
        sr = wf.getframerate()
        nframes = wf.getnframes()
        pcm_frames = wf.readframes(nframes)
        wf.close()

        # ✅ 서버 콘솔에서 실제 포맷 확정
        print(f"[WAV_DEBUG] ch={ch} sampwidth={sw} sr={sr} frames={nframes} raw_pcm_bytes={len(pcm_frames)}")

        # 여기서 포맷이 다르면(예: sw=4 float wav 등) STT가 빈 결과를 내기 쉽습니다.
        # 우선은 sw=2, ch=1, sr=16000이 가장 이상적입니다.
    except Exception as e:
        # WAV 파싱 실패 = 파일이 WAV가 아니거나 깨짐
        print("[WAV_DEBUG] parse_fail:", repr(e))
        return f"(음성 인식 실패: wav_parse_fail {e})"

    # --- 3) Google STT 호출 (raw PCM만 content로) ---
    from google.cloud import speech

    client = speech.SpeechClient()
    audio = speech.RecognitionAudio(content=pcm_frames)

    # TARGET_SAMPLE_RATE, LANG_CODE는 기존 상수 그대로 사용
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=TARGET_SAMPLE_RATE,  # 보통 16000
        language_code=LANG_CODE,               # "ko-KR" 권장
        audio_channel_count=1,
        enable_automatic_punctuation=True,
    )

    try:
        response = client.recognize(config=config, audio=audio)

        # ✅ DEBUG (임시): 결과가 왜 비는지 1회 확정
        print("[STT_DEBUG] results_len =", len(response.results))
        if not response.results:
            return ""

        alt0 = response.results[0].alternatives[0]
        print("[STT_DEBUG] transcript =", alt0.transcript)
        print("[STT_DEBUG] confidence =", alt0.confidence)

        return alt0.transcript.strip()

    except Exception as e:
        return f"(음성 인식 실패: {str(e)})"



def synthesize_speech(text: str) -> bytes:
    """
    Google Cloud Text-to-Speech
    - 출력: WAV(Linear16) bytes
    """
    text = (text or "").strip()
    if not text:
        text = "네, 말씀해 주세요."

    print(f"[STT_TTS] synthesize_speech: text='{text[:50]}...'")

    client = texttospeech.TextToSpeechClient()

    synthesis_input = texttospeech.SynthesisInput(text=text)

    # 너무 특정 voice name을 박아두면 지역/정책에 따라 실패할 수 있어,
    # language_code + gender 중심으로 안전하게 설정
    voice = texttospeech.VoiceSelectionParams(
        language_code=LANG_CODE,
        ssml_gender=texttospeech.SsmlVoiceGender.FEMALE,
    )

    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16,
        sample_rate_hertz=44100,   # ✅ 변경: 클라이언트 스피커 기본 SR에 맞춤 (보통 44100/48000)
        speaking_rate=1.0,
        pitch=0.0,
    )

    print(f"[STT_TTS] Google Cloud 요청 중... lang={LANG_CODE}")
    response = client.synthesize_speech(
        input=synthesis_input,
        voice=voice,
        audio_config=audio_config,
    )

    audio_bytes = response.audio_content
    print(f"[STT_TTS] 합성 완료: bytes={len(audio_bytes)}")
    return audio_bytes
