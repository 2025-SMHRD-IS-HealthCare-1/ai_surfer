#!/usr/bin/env python3
"""
스피커 음성 출력 진단 스크립트
- 장치 목록 표시
- 출력 장치 선택
- 간단한 테스트 신호 재생
- 볼륨 레벨 확인
"""

import numpy as np
import sounddevice as sd
import soundfile as sf
import sys

print("=" * 60)
print("🔊 스피커 출력 진단 도구")
print("=" * 60)

# 1. 장치 목록
print("\n[단계 1] 모든 오디오 장치 표시:")
print("-" * 60)
devices = sd.query_devices()
for i, d in enumerate(devices):
    name = d.get("name", "Unknown")
    max_out = d.get("max_output_channels", 0)
    sr = d.get("default_samplerate", 0)
    print(f"{i:2d} | out={max_out} | sr={int(sr):6.0f}Hz | {name}")

# 2. 출력 장치 선택
print("\n[단계 2] 재생할 출력 장치 선택:")
while True:
    try:
        dev_idx = int(input("장치 번호를 입력하세요 (예: 3): "))
        dev_info = sd.query_devices(dev_idx)
        if dev_info.get("max_output_channels", 0) <= 0:
            print("❌ 이 장치는 출력을 지원하지 않습니다.")
            continue
        break
    except (ValueError, IndexError):
        print("❌ 유효한 번호를 입력하세요.")

# 3. 테스트 신호 생성
print(f"\n[단계 3] 테스트 신호 생성:")
sr = int(dev_info.get("default_samplerate", 44100))
channels = dev_info.get("max_output_channels", 1)
duration = 3  # 3초

print(f"- 샘플레이트: {sr}Hz")
print(f"- 채널: {channels}")
print(f"- 기간: {duration}초")

# 1000Hz 사인파 생성
freq = 1000
t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
audio_mono = 0.3 * np.sin(2 * np.pi * freq * t).astype(np.float32)

# 채널 맞추기
if channels == 1:
    audio = audio_mono.reshape(-1, 1)
elif channels == 2:
    audio = np.stack([audio_mono, audio_mono], axis=1)
else:
    audio = np.tile(audio_mono.reshape(-1, 1), (1, channels))

print(f"- 신호: 1000Hz 사인파, peak={np.max(np.abs(audio)):.4f}")

# 4. 재생
print(f"\n[단계 4] 재생 시작 (3초 유지)...")
print("💡 스피커에서 소리가 들려야 합니다.")
print("-" * 60)

try:
    sd.play(audio, samplerate=sr, device=dev_idx, blocking=True)
    print("✓ 재생 완료!")
except Exception as e:
    print(f"❌ 재생 실패: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 5. 검증
print("\n[단계 5] 결과 검증:")
print("- ✓ 소리가 들렸습니까? (Y/n)")
response = input("> ").strip().lower()

if response != 'n':
    print("\n✅ 스피커는 정상 작동합니다!")
    print("   → 문제는 음성 데이터 자체일 수 있습니다.")
    print("   → 디버그 로그를 확인하세요.")
else:
    print("\n❌ 스피커가 작동하지 않습니다.")
    print("   → 장치 드라이버 확인")
    print("   → 볼륨 설정 확인")
    print("   → USB 연결 확인")

print("\n" + "=" * 60)
