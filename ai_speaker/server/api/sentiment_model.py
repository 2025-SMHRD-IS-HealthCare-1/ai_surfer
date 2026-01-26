# backend/api/sentiment_model.py

"""
아주 단순한 규칙 기반 감정 분석 모듈.
나중에 ML/딥러닝 모델로 교체하기 쉽도록 인터페이스는 단순하게 유지합니다.

반환 형식:
{
    "label": "sad",             # happy, sad, angry, worried, lonely, tired, pain, surprised, neutral
    "scores": {
        "happy": 0.1,
        "sad": 0.7,
        ...
    }
}
"""

EMOTION_KEYWORDS = {
    "happy": [
        "좋아", "기뻐", "행복", "즐거", "웃었", "괜찮아", "뿌듯", "감사", "고마워"
    ],
    "sad": [
        "슬퍼", "우울", "눈물", "서러", "허전", "마음이 아파", "마음 아파"
    ],
    "angry": [
        "화나", "짜증", "열받", "빡치", "성질", "미치겠", "골치"
    ],
    "worried": [
        "걱정", "불안", "초조", "걱정되", "걱정이", "신경 쓰여", "긴장"
    ],
    "lonely": [
        "외로", "혼자라", "적막", "허전", "날 찾는 사람", "보고 싶어"
    ],
    "tired": [
        "피곤", "지쳐", "기운 없", "힘들", "늘어지", "축 처지"
    ],
    "pain": [
        "아파", "통증", "쑤셔", "결려", "찌릿", "허리", "무릎", "어깨 아파"
    ],
    "surprised": [
        "놀랐", "깜짝", "헉", "세상에", "어머", "어이없"
    ],
}

# neutral 은 별도 키워드 없이 기본값으로 처리
ALL_EMOTIONS = ["happy", "sad", "angry", "worried", "lonely", "tired", "pain", "surprised", "neutral"]


def analyze_sentiment(text: str):
    """
    입력된 한국어 문장을 간단한 규칙 기반으로 감정 분류.
    - 가장 먼저 매칭된 감정을 label로 선택
    - scores는 1.0을 해당 감정에 주고 나머지는 0.0으로 둠 (간단 버전)
    """

    if not text:
        return {
            "label": "neutral",
            "scores": {e: (1.0 if e == "neutral" else 0.0) for e in ALL_EMOTIONS},
        }

    t = text.lower().replace(" ", "")

    detected = "neutral"

    for emotion, keywords in EMOTION_KEYWORDS.items():
        for kw in keywords:
            if kw.replace(" ", "") in t:
                detected = emotion
                break
        if detected != "neutral":
            break

    scores = {e: 0.0 for e in ALL_EMOTIONS}
    scores[detected] = 1.0

    return {
        "label": detected,
        "scores": scores,
    }
