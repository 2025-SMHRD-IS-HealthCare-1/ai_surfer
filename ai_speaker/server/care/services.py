from django.utils import timezone
from .models import Patient, DailySummary, RiskEvent


def _build_summary_text(total_utterances: int,
                        negative_ratio: float,
                        max_risk_level: int,
                        has_risky_event: bool) -> str:
    """
    하루 통계를 기반으로 보호자용 요약 문장을 만든다.
    (이모티콘 + 한 줄 텍스트)
    """
    if total_utterances == 0:
        return "오늘은 기록된 대화가 없습니다."

    # 위험 이벤트가 있거나, 높은 위험 단계가 기록되었거나, 부정 비율이 높을 때
    if has_risky_event or max_risk_level >= 2 or negative_ratio >= 0.4:
        return "⚠ 우울·불안 표현이 자주 나타났습니다. 보호자의 관심이 필요합니다."

    # 부정 비율이 어느 정도 있는 경우
    if negative_ratio >= 0.2:
        return "🙂 일상적인 대화 속에서 다소 부정적인 표현이 관찰되었습니다."

    # 그 외에는 전반적으로 안정적인 날
    return "🌼 전반적으로 안정적인 감정 상태를 보였습니다."


def process_utterance(patient_id: int, text: str, sentiment: str, sentiment_score: float):
    """
    어르신 발화 1건에 대해:
    - DailySummary(하루 요약) 업데이트
    - 필요시 RiskEvent(위험 이벤트) 생성
    """
    # 1) 대상 환자 가져오기
    patient = Patient.objects.get(id=patient_id)

    # 2) 오늘 날짜 기준 DailySummary 가져오기/생성
    today = timezone.localdate()
    summary, created = DailySummary.objects.get_or_create(
        patient=patient,
        date=today,
        defaults={
            "summary_text": "",
            "total_utterances": 0,
            "negative_ratio": 0.0,
            "max_risk_level": 0,
            "has_risky_event": False,
        },
    )

    # 3) 통계 업데이트 (대화 횟수 + 부정 비율)
    prev_total = summary.total_utterances
    prev_neg_ratio = summary.negative_ratio
    new_total = prev_total + 1

    is_negative = 1 if sentiment == "negative" else 0

    if new_total > 0:
        new_neg_ratio = ((prev_neg_ratio * prev_total) + is_negative) / new_total
    else:
        new_neg_ratio = 0.0

    summary.total_utterances = new_total
    summary.negative_ratio = new_neg_ratio

    # 4) 위험 단계 계산 (간단 규칙 – 나중에 조정 가능)
    risk_level = 0
    if sentiment == "negative":
        if sentiment_score >= 0.9:
            risk_level = 3  # 심각
        elif sentiment_score >= 0.7:
            risk_level = 2  # 경고
        elif sentiment_score >= 0.5:
            risk_level = 1  # 주의

    # 5) 위험 이벤트 기록 + DailySummary에 반영
    if risk_level > 0:
        summary.has_risky_event = True
        if risk_level > summary.max_risk_level:
            summary.max_risk_level = risk_level

        RiskEvent.objects.create(
            patient=patient,
            risk_level=risk_level,
            short_reason=f"부정 감정({sentiment_score:.2f}) 감지",
        )

    # 6) ✅ 보호자용 요약 문장 생성 (이모티콘 포함, 반복 제거)
    summary.summary_text = _build_summary_text(
        total_utterances=summary.total_utterances,
        negative_ratio=summary.negative_ratio,
        max_risk_level=summary.max_risk_level,
        has_risky_event=summary.has_risky_event,
    )

    # 7) 저장
    summary.save()
