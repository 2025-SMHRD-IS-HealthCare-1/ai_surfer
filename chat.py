from stt import record_and_transcribe
from tts import speak
from groq import Groq
from rag_memory import MemoryDB
from prompt import make_prompt
from emotion_logger import log_emotion
from risk_detector import check_risk
import os, json

# 객체 생성
client = Groq(api_key=os.environ["GROQ_API_KEY"])
memory_db = MemoryDB()

print("🎧 음성 말벗 AI 시작 (종료하려면 '종료'라고 말하세요)")

def analyze_emotion(client, user_text):
    prompt = f"""
다음은 어르신의 발화입니다.
"{user_text}"
형식:
{{
  "negative": true 또는 false,
  "loneliness": 0.0 ~ 1.0,
  "depression": 0.0 ~ 1.0,
  "anxiety": 0.0 ~ 1.0
}}
JSON만 출력하세요.
"""
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return json.loads(response.choices[0].message.content)

while True:
    user = record_and_transcribe()
    if not user:
        continue
    if "종료" in user:
        print("AI: 다음에 또 이야기해요.")
        break

    memories = memory_db.search(user)
    prompt = make_prompt(memories, user)

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4
    )

    answer = response.choices[0].message.content
    print("AI:", answer)
    speak(answer)

    # 감정 분석
    emotion = analyze_emotion(client, user)
    print("📊 감정 분석 결과:", emotion)
    log_emotion(user, emotion)

    # 위험 신호 확인
    if check_risk():
        print("⚠ 위험 신호 감지: 보호자에게 알림 필요")

    memory_db.add(f"어르신: {user}")
