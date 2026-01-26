"""
Raspberry Pi 자동 음성 대화 클라이언트 (barge-in 지원, WAV 기반)

[B PATCH] 2026-01-21 자연스러운 턴테이킹(Full-duplex 유사) 패치
- 캡처(VAD) 루프는 절대 멈추지 않고 계속 듣는다.
- 서버 전송/LLM/TTS는 워커 스레드가 처리한다.
- 문장 중간 짧은 뜸(쉼표)을 발화 종료로 오인하지 않게 END 무음을 "가변"으로 적용한다.

[HOTFIX] 2026-01-21 "TTS 소리 안남" 해결 패치
- 입력(IN)은 16k 유지
- 출력(OUT)은 장치 default_samplerate(주로 44100/48000) 사용
- OUT 채널은 장치 max_output_channels에 맞춰 1 또는 2로 자동 설정
- play_tts()에서 다운받은 WAV를 OUT SR/채널에 맞춰 리샘플/믹스

[FINAL] 2026-01-23 "STT 실패=무음" 방지
- 서버가 intent=stt_fail을 반환해도, reply_text를 /api/tts/로 즉시 합성해 재생
"""

import io
import os
import time
import threading
import tempfile
from collections import deque
from typing import Deque, List, Optional, Tuple

import requests
import numpy as np
import sounddevice as sd
import soundfile as sf


# =========================
# ✅ 서버 주소
# =========================
PC_IP = input("서버 PC IP를 입력하세요 (예: 192.168.0.15): ").strip()
BASE_URL = f"http://{PC_IP}:8000"

VOICE_CHAT_ENDPOINT = f"{BASE_URL}/api/voice-chat/"
TTS_ENDPOINT       = f"{BASE_URL}/api/tts/"
ALERTS_ENDPOINT    = f"{BASE_URL}/api/robot/alerts/"
ALERT_POLL_SECONDS = 30


# =========================
# ✅ 오디오 설정
# =========================
DEVICE_SAMPLE_RATE_IN = 16000
STT_SAMPLE_RATE       = 16000

# OUT은 main()에서 장치 default_samplerate로 덮어씀
DEVICE_SAMPLE_RATE_OUT = 44100

INPUT_CHANNELS  = 2
OUTPUT_CHANNELS = 1

INPUT_DEVICE_OVERRIDE: Optional[int]  = None
OUTPUT_DEVICE_OVERRIDE: Optional[int] = None

PREFERRED_KEYWORDS = ["conexant", "usb", "audio", "mic"]


# =========================
# VAD / Barge-in (당신 코드 유지)
# =========================
BLOCK_DURATION = 0.1

SILENCE_THRESH = 0.011
MIN_UTTER_SECONDS = 0.25
MAX_UTTER_SECONDS = 20.0

END_SILENCE_SHORT = 0.40
END_SILENCE_LONG  = 0.55
SHORT_UTTER_CUTOFF_SECONDS = 1.2

MIN_SEND_SECONDS = 0.40

PAD_SEC = 0.10
NOISE_GATE_RMS = 0.0020

TTS_TAIL_COOLDOWN_SECONDS = 0.12

BARGE_IN_RMS_FLOOR      = 0.020
BARGE_IN_RMS_MULTIPLIER = 3.0
BARGE_IN_VB_MIN         = 0.55
BARGE_IN_MIN_BLOCKS     = 4
BARGE_IN_GUARD_SECONDS  = 0.70

MODE_IDLE   = "IDLE"
MODE_DIALOG = "DIALOG"
STOP_WORDS  = ["그만", "끝", "그만해", "멈춰"]

SENIOR_ID: Optional[int] = None

DEBUG = True
DBG_EVERY_BLOCKS = 10


# =========================
# 네트워크 타임아웃
# =========================
VOICE_POST_TIMEOUT = (10, 35)
TTS_GET_TIMEOUT    = (5, 25)
ALERT_GET_TIMEOUT  = (3, 8)
TTS_POST_TIMEOUT   = (5, 15)


# =========================
# 디바이스 선택
# =========================
def print_device_table():
    devs = sd.query_devices()
    print("\n[AUDIO] === sounddevice device list ===")
    for i, d in enumerate(devs):
        name = d.get("name")
        mi = d.get("max_input_channels", 0)
        mo = d.get("max_output_channels", 0)
        sr = d.get("default_samplerate", None)
        print(f"[AUDIO] {i:2d} | in={mi:2d} out={mo:2d} | sr={sr} | {name}")
    print("[AUDIO] ===============================\n")


def _score(name: str, kind: str) -> int:
    n = (name or "").lower()
    base = sum(1 for k in PREFERRED_KEYWORDS if k in n)

    if kind == "input":
        if "mic" in n or "microphone" in n:
            base += 3
        if "capture" in n or "input" in n or "record" in n:
            base += 2
    else:
        if "speaker" in n or "headphone" in n:
            base += 3
        if "playback" in n or "output" in n:
            base += 2

    return base


def pick_best_device(kind: str) -> Optional[int]:
    devs = sd.query_devices()
    best_idx = None
    best_score = -10

    for idx, d in enumerate(devs):
        name = d.get("name", "")
        mi = int(d.get("max_input_channels") or 0)
        mo = int(d.get("max_output_channels") or 0)

        if kind == "input" and mi <= 0:
            continue
        if kind == "output" and mo <= 0:
            continue

        s = _score(name, kind)
        if s > best_score:
            best_score = s
            best_idx = idx

    return best_idx


def resolve_devices() -> Tuple[int, int]:
    in_idx = INPUT_DEVICE_OVERRIDE
    out_idx = OUTPUT_DEVICE_OVERRIDE

    if in_idx is None:
        in_idx = pick_best_device("input")
    if out_idx is None:
        out_idx = pick_best_device("output")

    default_dev = sd.default.device
    if in_idx is None:
        in_idx = default_dev[0] if isinstance(default_dev, (list, tuple)) else 0
    if out_idx is None:
        out_idx = default_dev[1] if isinstance(default_dev, (list, tuple)) else 0

    return int(in_idx), int(out_idx)


# =========================
# Helpers
# =========================
def contains_any(text: str, keywords) -> bool:
    return any(k in text for k in keywords)


def downmix_to_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim == 2:
        return x.mean(axis=1)
    return x


def rms(block: np.ndarray) -> float:
    if block.size == 0:
        return 0.0
    x = block.astype(np.float32).reshape(-1)
    return float(np.sqrt(np.mean(x * x) + 1e-12))


def voice_band_score(block: np.ndarray, sr: int) -> float:
    x = block.reshape(-1).astype(np.float32)
    if x.size == 0:
        return 0.0
    if np.max(np.abs(x)) < 1e-4:
        return 0.0

    spec = np.fft.rfft(x)
    mag = np.abs(spec) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)

    total = float(np.sum(mag) + 1e-9)
    band = (freqs >= 80) & (freqs <= 3400)
    voice = float(np.sum(mag[band]))
    return voice / total


def resample_audio(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0 or orig_sr == target_sr:
        return x

    duration = x.size / float(orig_sr)
    new_len = int(round(duration * target_sr))
    if new_len <= 1:
        return x[:1].copy()

    old_idx = np.linspace(0.0, x.size - 1, num=x.size, dtype=np.float32)
    new_idx = np.linspace(0.0, x.size - 1, num=new_len, dtype=np.float32)
    return np.interp(new_idx, old_idx, x).astype(np.float32)


def normalize_for_stt(audio: np.ndarray, target_peak: float = 0.9) -> np.ndarray:
    if audio.size == 0:
        return audio
    x = audio.astype(np.float32).reshape(-1)
    peak = float(np.max(np.abs(x))) + 1e-9
    if peak >= 0.2:
        return x
    gain = min(target_peak / peak, 8.0)
    return np.clip(x * gain, -1.0, 1.0)


def apply_noise_gate(audio: np.ndarray, gate_rms: float = NOISE_GATE_RMS) -> np.ndarray:
    if audio.size == 0:
        return audio
    x = audio.astype(np.float32).reshape(-1)
    r = float(np.sqrt(np.mean(x * x) + 1e-12))
    if r < gate_rms:
        return x
    thr = gate_rms * 2.5
    x[np.abs(x) < thr] *= 0.3
    return x


def save_wav_mono_16k(audio_mono_16k: np.ndarray) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, audio_mono_16k.reshape(-1), STT_SAMPLE_RATE)
    tmp.close()
    return tmp.name


def send_to_server(wav_path: str) -> dict:
    global SENIOR_ID
    if SENIOR_ID is None:
        raise RuntimeError("SENIOR_ID가 설정되지 않았습니다.")

    with open(wav_path, "rb") as f:
        files = {"audio": ("audio.wav", f, "audio/wav")}
        data = {"senior_id": str(SENIOR_ID)}
        t0 = time.perf_counter()
        resp = requests.post(VOICE_CHAT_ENDPOINT, files=files, data=data, timeout=VOICE_POST_TIMEOUT)

    if DEBUG:
        print(f"[TIME] POST /voice-chat = {time.perf_counter() - t0:.3f}s")

    resp.raise_for_status()
    return resp.json()


# =========================
# TTS Player (스피커 안정화 포함)
# =========================
class TTSPlayer:
    def __init__(self, output_device: int):
        self.output_device = output_device
        self._lock = threading.Lock()
        self._stream: Optional[sd.OutputStream] = None
        self._buffer = np.zeros((0, 1), dtype=np.float32)
        self._idx = 0
        self._playing = False
        self._started_at = 0.0
        self._ended_at = 0.0
        print(f"[TTS] TTSPlayer 초기화: output_device={output_device}")

    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    def started_at(self) -> float:
        with self._lock:
            return self._started_at

    def ended_at(self) -> float:
        with self._lock:
            return self._ended_at

    def stop(self):
        with self._lock:
            was_playing = self._playing
            self._playing = False
            self._ended_at = time.time()
            self._buffer = np.zeros((0, 1), dtype=np.float32)
            self._idx = 0
            s = self._stream
            self._stream = None

        if DEBUG and was_playing:
            print("[TTS] stop() 실행: 스트림 중단")

        if s is not None:
            try:
                s.stop()
            except Exception as e:
                print(f"[경고] stream.stop() 실패: {e}")
            try:
                s.close()
            except Exception as e:
                print(f"[경고] stream.close() 실패: {e}")

    def play(self, mono_1d: np.ndarray, sr_in: int):
        self.stop()

        x = np.array(mono_1d, dtype=np.float32).reshape(-1)
        if x.size == 0:
            print("[TTS] ⚠️  재생할 오디오가 비어있음")
            return

        if sr_in != DEVICE_SAMPLE_RATE_OUT:
            x = resample_audio(x, sr_in, DEVICE_SAMPLE_RATE_OUT)

        # OUT 채널에 맞춰 버퍼 구성
        if OUTPUT_CHANNELS == 1:
            buf = x.reshape(-1, 1)
        elif OUTPUT_CHANNELS == 2:
            buf = np.stack([x, x], axis=1)
        else:
            raise RuntimeError(f"OUTPUT_CHANNELS={OUTPUT_CHANNELS}는 지원하지 않습니다(1 또는 2만).")

        # 너무 작은 음성 볼륨 보정(조용한 WAV에서 “안 들림” 방지)
        peak_final = float(np.max(np.abs(buf)) + 1e-9)
        if peak_final < 0.05:
            gain = min(0.12 / peak_final, 8.0)
            buf = np.clip(buf * gain, -1.0, 1.0)

        def callback(outdata, frames, time_info, status):
            if status and DEBUG:
                print(f"[TTS] callback status: {status}")

            with self._lock:
                if not self._playing:
                    outdata.fill(0)
                    raise sd.CallbackStop()

                end = self._idx + frames
                chunk = self._buffer[self._idx:end, :]
                self._idx = end

            if chunk.shape[0] < frames:
                outdata[: chunk.shape[0], :] = chunk
                outdata[chunk.shape[0]:, :] = 0
                with self._lock:
                    self._playing = False
                    self._ended_at = time.time()
                raise sd.CallbackStop()
            else:
                outdata[:, :] = chunk

        with self._lock:
            self._buffer = buf.astype(np.float32)
            self._idx = 0
            self._playing = True
            self._started_at = time.time()

        stream = sd.OutputStream(
            samplerate=DEVICE_SAMPLE_RATE_OUT,
            channels=OUTPUT_CHANNELS,
            dtype="float32",
            callback=callback,
            blocksize=0,
            device=self.output_device,
            latency="low",
        )
        with self._lock:
            self._stream = stream
        stream.start()


tts_player: Optional[TTSPlayer] = None


def stop_tts():
    if tts_player is not None:
        tts_player.stop()


def play_tts(audio_url: str):
    global tts_player
    if not audio_url or tts_player is None:
        print("[TTS] play_tts 호출 실패: player가 None이거나 URL이 없음")
        return

    url = audio_url if audio_url.startswith(("http://", "https://")) else (BASE_URL + audio_url)
    print(f"[TTS] 서버 음성 다운로드: {url}")

    try:
        r = requests.get(url, timeout=TTS_GET_TIMEOUT)
        r.raise_for_status()
    except Exception as e:
        print(f"[오류] WAV 다운로드 실패: {e}")
        stop_tts()
        return

    try:
        data, sr_ = sf.read(io.BytesIO(r.content), dtype="float32", always_2d=True)
    except Exception as e:
        print(f"[오류] WAV 로드 실패: {e}")
        stop_tts()
        return

    if data.shape[1] == 1:
        mono = data[:, 0].astype(np.float32)
    elif data.shape[1] == 2:
        mono = (data[:, 0] + data[:, 1]).astype(np.float32) * 0.5
    else:
        mono = np.mean(data, axis=1, dtype=np.float32)

    try:
        stop_tts()
        tts_player.play(mono, sr_)
        print("[TTS] ✓ 재생 시작!")
    except Exception as e:
        print(f"[오류] 음성 재생 실패: {e}")
        stop_tts()


def tts_from_text_and_play(text: str):
    """
    ai_text로 /api/tts 를 호출해서 audio_url을 받고, play_tts()로 재생한다.
    - 소리 안 나는 원인(404/500/빈 audio_url/다운로드 실패)을 로그로 확정하기 위한 디버그 포함
    """
    if not text or not text.strip():
        print("[TTS_FLOW] tts_from_text_and_play: empty text -> skip")
        return

    try:
        print(f"[TTS_FLOW] calling /api/tts (len={len(text)})")
        r2 = requests.post(TTS_ENDPOINT, json={"text": text}, timeout=TTS_POST_TIMEOUT)
        print(f"[TTS_FLOW] /api/tts status={r2.status_code}")

        # 응답이 JSON이 아닐 수 있으니 방어
        try:
            j = r2.json()
        except Exception:
            print(f"[TTS_FLOW] /api/tts non-json body head: {r2.text[:200]}")
            r2.raise_for_status()
            return

        r2.raise_for_status()

        au = (j.get("audio_url") or "").strip()
        print(f"[TTS_FLOW] /api/tts audio_url={au}")

        if not au:
            print("[TTS_FLOW] /api/tts returned empty audio_url -> cannot play")
            return

        # 재생
        stop_tts()
        play_tts(au)

    except Exception as e:
        print(f"[경고] tts_from_text_and_play 실패: {repr(e)}")



# =========================
# Alerts Polling
# =========================
def poll_robot_alerts_loop():
    print("[알림] poll_robot_alerts_loop 실행됨")
    global SENIOR_ID

    while True:
        try:
            if SENIOR_ID is None:
                time.sleep(1)
                continue

            r = requests.get(
                ALERTS_ENDPOINT,
                params={"senior_id": str(SENIOR_ID)},
                timeout=ALERT_GET_TIMEOUT,
            )
            r.raise_for_status()

            alerts = r.json().get("alerts") or []
            for a in alerts:
                text = (a.get("text") or "").strip()
                if not text:
                    continue

                print(f"\n[일정알림] {text}")
                stop_tts()
                tts_from_text_and_play(text)

        except Exception as e:
            if DEBUG:
                print(f"[경고] 일정 알림 폴링 실패: {e}")

        time.sleep(ALERT_POLL_SECONDS)


# =========================
# Worker Queue
# =========================
class UtteranceQueue:
    def __init__(self, maxlen: int = 2):
        self._q = deque(maxlen=maxlen)
        self._cv = threading.Condition()

    def put(self, wav_path: str):
        with self._cv:
            self._q.append(wav_path)
            self._cv.notify()

    def get(self) -> str:
        with self._cv:
            while not self._q:
                self._cv.wait()
            return self._q.popleft()


# =========================
# Main
# =========================
def main():
    global SENIOR_ID, tts_player
    global INPUT_CHANNELS, OUTPUT_CHANNELS, DEVICE_SAMPLE_RATE_OUT

    print("=== 말벗 AI 자동 음성 클라이언트 (barge-in 지원, WAV) ===")
    print("- 캡처는 계속 듣고(안 놓침), 서버처리/tts는 워커가 처리")
    print("- TTS 중 발화 감지 시 즉시 중단(barge-in)")
    print("- Ctrl + C 로 종료\n")

    while True:
        raw = input("어르신 ID를 입력하세요 (예: 1 또는 2): ").strip()
        if raw.isdigit() and int(raw) > 0:
            SENIOR_ID = int(raw)
            break
        print("숫자로 된 ID를 입력해 주세요. 예: 1")

    if DEBUG:
        print_device_table()

    in_dev, out_dev = resolve_devices()
    sd.default.device = (in_dev, out_dev)

    in_info = sd.query_devices(in_dev)
    out_info = sd.query_devices(out_dev)

    max_in = int(in_info.get("max_input_channels") or 0)
    max_out = int(out_info.get("max_output_channels") or 0)
    out_sr = float(out_info.get("default_samplerate") or 44100)

    if max_in <= 0:
        raise RuntimeError("선택된 입력 장치가 입력 채널을 지원하지 않습니다.")
    if max_out <= 0:
        raise RuntimeError("선택된 출력 장치가 출력 채널을 지원하지 않습니다.")

    if INPUT_CHANNELS > max_in:
        INPUT_CHANNELS = max_in

    OUTPUT_CHANNELS = 2 if max_out >= 2 else 1
    DEVICE_SAMPLE_RATE_OUT = int(out_sr)

    print(f"\n[AUDIO] ✅ 장치 확인 완료:")
    same_device = (in_dev == out_dev)
    device_mode = "🎤🔊 통합 장치" if same_device else "🎤 입력 / 🔊 출력 (분리)"
    print(f"[AUDIO] 구성: {device_mode}")
    print(f"[AUDIO] 입력 장치 #{in_dev}: {in_info.get('name')}")
    print(f"[AUDIO]   - 최대 입력 채널: {max_in}")
    if not same_device:
        print(f"[AUDIO] 출력 장치 #{out_dev}: {out_info.get('name')}")
    print(f"[AUDIO]   - 최대 출력 채널: {max_out}")
    print(f"[AUDIO] 동작 설정:")
    print(f"[AUDIO]   IN  sr={DEVICE_SAMPLE_RATE_IN} ch={INPUT_CHANNELS}")
    print(f"[AUDIO]   OUT sr={DEVICE_SAMPLE_RATE_OUT} ch={OUTPUT_CHANNELS}\n")

    tts_player = TTSPlayer(output_device=out_dev)

    threading.Thread(target=poll_robot_alerts_loop, daemon=True).start()
    print("[알림] 일정 알림 폴링 스레드 시작")

    mode = MODE_IDLE
    print(f"[상태] 현재 모드: {mode} (말씀하시면 자동으로 대화가 시작됩니다)")

    uq = UtteranceQueue(maxlen=2)

    def worker_loop():
        nonlocal mode
        while True:
            wav_path = uq.get()
            try:
                print("[FLOW] send_to_server...")
                resp = send_to_server(wav_path)

                intent = (resp.get("intent") or "").strip()
                user_text = (resp.get("user_text") or resp.get("text") or "").strip()
                ai_text = (resp.get("ai_text") or resp.get("response") or resp.get("reply_text") or "").strip()
                audio_url = (resp.get("audio_url") or "").strip()

                # ✅ STT 실패여도 “안내 음성”을 확실히 들려준다(무음 방지)
                if intent == "stt_fail":
                    if ai_text:
                        print(f"[AI ] {ai_text}")
                        stop_tts()
                        tts_from_text_and_play(ai_text)
                    continue

                if user_text:
                    print(f"\n[YOU] {user_text}")
                if ai_text:
                    print(f"[AI ] {ai_text}")

                if user_text and contains_any(user_text, STOP_WORDS):
                    print("[상태] 종료 키워드 감지 → IDLE로 전환")
                    mode = MODE_IDLE
                    stop_tts()
                    continue
                else:
                    if mode == MODE_IDLE and (user_text or ai_text):
                        mode = MODE_DIALOG
                        print("[상태] DIALOG로 전환")


                # ✅ 서버에서 audio_url을 주면 그걸 우선 재생
                if audio_url:
                    stop_tts()
                    play_tts(audio_url)
                else:
                    # ✅ audio_url이 없더라도 ai_text가 있으면 클라가 tts 생성해서 재생
                    if ai_text:
                        stop_tts()
                        tts_from_text_and_play(ai_text)

            except Exception as e:
                print(f"[오류] 서버 처리 실패: {e}")
            finally:
                try:
                    os.remove(wav_path)
                except Exception:
                    pass

    threading.Thread(target=worker_loop, daemon=True).start()

    # ---- capture loop
    block_size = int(DEVICE_SAMPLE_RATE_IN * BLOCK_DURATION)
    min_utter_blocks = max(1, int(MIN_UTTER_SECONDS / BLOCK_DURATION))
    max_utter_blocks = max(1, int(MAX_UTTER_SECONDS / BLOCK_DURATION))

    current_blocks: List[np.ndarray] = []
    speaking = False
    silence_count = 0
    utter_blocks = 0

    barge_in_count = 0
    baseline_window: Deque[float] = deque(maxlen=20)
    dbg_i = 0

    def reset_utter_state():
        nonlocal current_blocks, speaking, silence_count, utter_blocks
        current_blocks = []
        speaking = False
        silence_count = 0
        utter_blocks = 0

    try:
        with sd.InputStream(
            samplerate=DEVICE_SAMPLE_RATE_IN,
            channels=INPUT_CHANNELS,
            dtype="float32",
            device=in_dev,
            latency="low",
            blocksize=0,
        ) as stream:
            while True:
                block, _ = stream.read(block_size)
                block = np.array(block, dtype=np.float32)

                mono = downmix_to_mono(block)
                block_rms = rms(mono)
                vb = voice_band_score(mono, DEVICE_SAMPLE_RATE_IN)

                dbg_i += 1
                if DEBUG and (dbg_i % DBG_EVERY_BLOCKS == 0):
                    print(f"[DBG] rms={block_rms:.4f} tts_playing={tts_player.is_playing()} vb={vb:.2f}")
                    print(f"[DBG2] ended_ago={time.time() - tts_player.ended_at():.3f}s playing={tts_player.is_playing()}")

                # ---- tail cooldown (아주 짧게만 보호)
                if (not tts_player.is_playing()) and ((time.time() - tts_player.ended_at()) < TTS_TAIL_COOLDOWN_SECONDS):
                    reset_utter_state()
                    baseline_window.clear()
                    continue

                # ---- barge-in
                if tts_player.is_playing():
                    if (time.time() - tts_player.started_at()) < BARGE_IN_GUARD_SECONDS:
                        baseline_window.append(block_rms)
                        continue

                    baseline_window.append(block_rms)
                    baseline = float(np.median(list(baseline_window))) if baseline_window else 0.0
                    dyn_thresh = max(BARGE_IN_RMS_FLOOR, baseline * BARGE_IN_RMS_MULTIPLIER)

                    if (block_rms > dyn_thresh) and (vb > BARGE_IN_VB_MIN):
                        barge_in_count += 1
                        if barge_in_count >= BARGE_IN_MIN_BLOCKS:
                            print("\n[BARGE-IN] 어르신 발화를 감지하여 TTS를 즉시 중단합니다.")
                            stop_tts()
                            barge_in_count = 0

                            current_blocks = [mono.copy()]
                            speaking = True
                            silence_count = 0
                            utter_blocks = 1

                            baseline_window.clear()
                            continue
                    else:
                        barge_in_count = 0
                        continue
                else:
                    baseline_window.clear()

                # ---- VAD (당신 기준 유지)
                is_voice = (block_rms > SILENCE_THRESH) and (vb > 0.25)

                if is_voice:
                    if not speaking and DEBUG:
                        print(f"[VAD] START rms={block_rms:.4f} vb={vb:.2f}")
                    current_blocks.append(mono.copy())
                    speaking = True
                    silence_count = 0
                    utter_blocks += 1
                else:
                    if speaking:
                        silence_count += 1
                        utter_blocks += 1

                # ---- END silence(짧은/긴 무음)
                if speaking:
                    dur_now = (len(current_blocks) * block_size) / float(DEVICE_SAMPLE_RATE_IN)
                    end_silence = END_SILENCE_SHORT if dur_now < SHORT_UTTER_CUTOFF_SECONDS else END_SILENCE_LONG
                    max_silence_blocks = max(1, int(end_silence / BLOCK_DURATION))
                else:
                    max_silence_blocks = max(1, int(END_SILENCE_SHORT / BLOCK_DURATION))

                force_end = speaking and (utter_blocks >= max_utter_blocks)
                normal_end = speaking and (silence_count >= max_silence_blocks)

                if speaking and (normal_end or force_end):
                    if DEBUG:
                        print(f"[VAD] END blocks={len(current_blocks)} silence_blocks={silence_count} utter_blocks={utter_blocks}")

                    if len(current_blocks) >= 1:
                        audio_probe = np.concatenate(current_blocks, axis=0)
                        dur_sec = audio_probe.shape[0] / float(DEVICE_SAMPLE_RATE_IN)
                    else:
                        dur_sec = 0.0

                    if (len(current_blocks) < min_utter_blocks) or (dur_sec < MIN_SEND_SECONDS):
                        if DEBUG:
                            print(f"[VAD] too_short -> skip sending (dur={dur_sec:.2f}s, blocks={len(current_blocks)})")
                        reset_utter_state()
                        continue

                    audio_mono = np.concatenate(current_blocks, axis=0)

                    pad = np.zeros(int(DEVICE_SAMPLE_RATE_IN * PAD_SEC), dtype=np.float32)
                    audio_mono = np.concatenate([pad, audio_mono, pad])

                    audio_mono = apply_noise_gate(audio_mono, NOISE_GATE_RMS)
                    audio_mono = normalize_for_stt(audio_mono)

                    audio_mono_16k = resample_audio(audio_mono, DEVICE_SAMPLE_RATE_IN, STT_SAMPLE_RATE)
                    wav_path = save_wav_mono_16k(audio_mono_16k)

                    uq.put(wav_path)
                    reset_utter_state()

    except Exception as e:
        print("[오류] 마이크 입력 스트림을 열 수 없습니다. 대화 기능은 비활성화됩니다.")
        print("      하지만 일정 알림(TTS) 폴링은 계속 실행됩니다.")
        print("      에러:", repr(e))
        while True:
            time.sleep(1)


if __name__ == "__main__":
    main()
