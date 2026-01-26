# backend/api/langchain_service.py
import os
import json
import logging
import re
from typing import Dict, Any, Optional
from datetime import datetime, timedelta

from django.utils import timezone
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from care.models import Schedule, Patient, PatientMemory, PatientFactMemory


logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-4o-mini"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)


SYSTEM_STYLE = (
    "당신은 노인의 말벗이 되어주는 AI입니다. "
    "대답은 항상 존댓말로 부드럽게 해주세요. "
    "답변은 최대 2문장까지만 하세요. "
    "각 문장은 너무 길지 않게, 쉬운 표현을 사용하세요. "
    "사실(일정/약 등)은 제공된 context 안에서만 말하세요(추측 금지)."
)

# -------------------------
# LLM
# -------------------------
def _get_llm() -> Optional[ChatOpenAI]:
    """
    OpenAI API Key는 환경변수 OPENAI_API_KEY 로 관리.
    없으면 None 반환 (views.py에서 fallback 응답 처리)
    """
    if not os.getenv("OPENAI_API_KEY"):
        return None

    return ChatOpenAI(
        model=OPENAI_MODEL,
        temperature=0.2,   # 빠르고 일관되게
        max_tokens=220,    # JSON + 요약 키 추가로 약간 증가
        timeout=15,
        max_retries=2,
    )


# -------------------------
# 빠른 의도/컨텍스트 판단(LLM 없이)
# -------------------------
SCHEDULE_QUERY_KW = ["일정", "병원", "예약", "진료", "검사", "언제", "몇시", "몇 시", "오늘", "내일", "모레"]
SCHEDULE_ADD_KW = ["등록", "추가", "넣어", "예약해", "잡아", "일정 만들어", "일정 추가"]
MED_QUERY_KW = ["약", "복용", "약먹", "약 먹", "약을", "처방", "약시간", "약 시간"]

def _classify_intent_fast(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return "chit_chat"

    # 자해/위험(간단 룰)
    danger = ["죽고싶", "자살", "살기싫", "목숨", "해치", "죽을래"]
    if any(k in t.replace(" ", "") for k in danger):
        return "emergency"

    if any(k in t for k in SCHEDULE_ADD_KW):
        return "schedule_add"
    if any(k in t for k in SCHEDULE_QUERY_KW):
        return "schedule_query"
    if any(k in t for k in MED_QUERY_KW):
        return "medication_query"

    return "chit_chat"


def _extract_date_fast(text: str) -> Optional[datetime.date]:
    """
    아주 단순 날짜 해석:
    - '오늘/내일/모레'
    - 'YYYY-MM-DD' 형태
    """
    t = (text or "")
    today = timezone.localdate()

    if "모레" in t:
        return today + timedelta(days=2)
    if "내일" in t:
        return today + timedelta(days=1)
    if "오늘" in t:
        return today

    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        try:
            return datetime.strptime(m.group(0), "%Y-%m-%d").date()
        except Exception:
            return None
    return None


def retrieve_context(intent: str, user_text: str, patient_id: int) -> str:
    """
    RAG 컨텍스트:
    - 일정(Schedule DB) + 사실 기억(PatientFactMemory) + 비식별 메모리(PatientMemory 일부)
    - LLM 호출 전에 context를 만들어 1회 호출로 끝내기
    """
    patient, _ = Patient.objects.get_or_create(
        id=patient_id,
        defaults={"name": f"어르신{patient_id}"},
    )

    lines = []
    text = (user_text or "").strip()

    # (A) 일정 컨텍스트
    if intent in ("schedule_query", "schedule_add"):
        target_date = _extract_date_fast(text) or timezone.localdate()

        tz = timezone.get_current_timezone()
        start = timezone.make_aware(
            datetime.combine(target_date, datetime.min.time()),
            tz
        )
        end = start + timedelta(days=1)

        qs = (
            Schedule.objects.filter(patient=patient, time__gte=start, time__lt=end)
            .order_by("time")
            .all()[:10]
        )

        if not qs:
            lines.append(f"[일정정보] {target_date}에는 등록된 일정이 없습니다.")
        else:
            lines.append(f"[일정정보] {target_date} 일정 목록:")
            for s in qs:
                t_local = timezone.localtime(s.time).strftime("%H:%M")
                lines.append(f"- {t_local} {s.title} ({s.type})")

    # (B) 기억 질의 감지
    memory_query_markers = [
        "기억", "어제", "지난번", "전에", "뭐였지", "누구", "어디",
        "몇 시", "언제", "학교", "대학교", "이름"
    ]
    is_memory_query = any(m in text for m in memory_query_markers)

    # (C) 사실 기억(PatientFactMemory)
    if is_memory_query or intent == "chit_chat":
        now = timezone.now()

        fact_qs = PatientFactMemory.objects.filter(patient=patient).order_by("-updated_at")
        fact_qs = fact_qs.exclude(expires_at__isnull=False, expires_at__lte=now)

        tokens = [
            "손주", "아들", "딸", "지인", "친구", "학교", "대학교",
            "중학생", "고등학생", "대학", "모임", "여행", "강원도",
            "출발", "시간"
        ]

        scored = []
        hay = text

        for f in fact_qs[:80]:
            blob = f"{f.subject} {f.value} {f.note}"
            score = 0
            for tkn in tokens + memory_query_markers:
                if tkn in hay and tkn in blob:
                    score += 1
            if score > 0:
                scored.append((score, f))

        scored.sort(key=lambda x: x[0], reverse=True)
        picked = [f for _, f in scored[:6]]

        if not picked:
            picked = list(fact_qs[:3])

        if picked:
            lines.append("[기억정보] (대화에서 저장된 사실)")
            for f in picked:
                lines.append(f"- ({f.fact_type}) {f.subject}: {f.value}")

    # (D) 비식별 메모리(PatientMemory)
    mem_qs = PatientMemory.objects.filter(patient=patient).order_by("-updated_at")[:2]
    if mem_qs:
        lines.append("[비식별메모리]")
        for m in mem_qs:
            lines.append(f"- {m.key}: {m.value}")

    return "\n".join(lines).strip()


# -------------------------
# PII 마스킹(요약 fallback용)
# -------------------------
_PHONE_RE = re.compile(r"(01[016789]|0\d{1,2})[- ]?\d{3,4}[- ]?\d{4}")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CARD_RE = re.compile(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b")

def _mask_pii(s: str) -> str:
    if not s:
        return ""
    out = s
    out = _EMAIL_RE.sub("[EMAIL]", out)
    out = _PHONE_RE.sub("[PHONE]", out)
    out = _CARD_RE.sub("[CARD]", out)
    # 숫자 전체 마스킹(너무 공격적이면 제거 가능. 지금은 원문 저장 방지 우선)
    out = re.sub(r"\d", "■", out)
    return out


# -------------------------
# 1-call 프롬프트 (JSON 강제)
# -------------------------
ONE_CALL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                SYSTEM_STYLE
                + "\n\n"
                "너는 입력(text)와 제공된 context를 참고해서 아래 JSON만 출력한다.\n"
                "절대 다른 텍스트/설명/코드블록을 출력하지 마라.\n\n"
                "emotion_label 후보:\n"
                "happy, sad, angry, worried, lonely, tired, pain, surprised, neutral\n\n"
                "intent 후보:\n"
                "chit_chat, pain, schedule_query, schedule_add, medication_query, emergency\n\n"
                "프라이버시(매우 중요):\n"
                "- 원문 대화(text)를 그대로 저장/복사하지 마라.\n"
                "- 주소/전화번호/정확한 위치/계좌/주민번호/인증정보 등 민감 PII는 절대 저장하지 마라.\n"
                "- 건강 관련 상세(진단명/약 복용 상세/검사수치 등)는 fact_updates에 저장하지 마라.\n"
                "  (필요하면 needs_caregiver_alert로만 처리)\n\n"
                "요약 저장 규칙(매우 중요):\n"
                "- user_utterance_summary는 '어르신 발화(text)'만 개인정보 없이 1문장 요약.\n"
                "- 원문 문장을 그대로 복사하지 말고, 의미만 짧게 요약해라.\n"
                "- AI 답변 내용은 포함하지 마라.\n\n"
                "장기기억 저장 규칙:\n"
                "1) memory_updates: 비식별 요약 메모리(취향/상태/주의점)만 매우 짧게 저장. 최대 3개.\n"
                "2) fact_updates: 대화 연속성을 위한 사실 기억(손주/지인 이름, 학교, 모임/여행 계획, 출발시간 등). 최대 3개.\n"
                "   - 이름 저장은 '사용자가 직접 말한 가족/지인 이름(예: 손주 민수)' 범위에서만 허용.\n"
                "   - 예시 fact: '손주 민수=중학생', '손주 지은=OO대학교', '내일 모임 출발=09:00', '강원도 여행 계획 있음'\n"
                "   - 사실은 짧고 단정적으로. 불확실하면 저장하지 말고 되물어라.\n\n"
                "출력 스키마(반드시 이 키들을 포함):\n"
                "{{"
                "\"reply\": \"str\", "
                "\"emotion_label\": \"str\", "
                "\"intent\": \"str\", "
                "\"needs_caregiver_alert\": true/false, "
                "\"alert_reason\": \"str\", "
                "\"session_summary\": \"str\", "
                "\"user_utterance_summary\": \"str\", "
                "\"memory_updates\": [{{\"key\": \"str\", \"value\": \"str\"}}], "
                "\"fact_updates\": [{{\"fact_type\": \"str\", \"subject\": \"str\", \"value\": \"str\", \"note\": \"str\"}}]"
                "}}\n\n"
                "fact_updates.fact_type 후보:\n"
                "family, plan, schedule, other\n\n"
                "memory_updates key 예시(비식별):\n"
                "- likes_topic (예: '날씨 이야기 선호')\n"
                "- dislikes_topic (예: '병원 이야기 불편')\n"
                "- mood_trend (예: '최근 불안 호소')\n"
                "- caution (예: '통증 관련 언급 잦음')\n\n"
                "규칙:\n"
                "- reply는 한국어 존댓말, 최대 2문장.\n"
                "- 약/응급/심각 통증/자해 등 위험이면 needs_caregiver_alert를 true로.\n"
                "- session_summary는 보호자용 1문장 요약(과도한 개인정보/추측 금지).\n"
                "- 일정(Schedule DB)에서 제공된 내용은 context 기반으로 정확히 말해라.\n"
            ),
        ),
        ("user", "text:\n{text}\n\ncontext:\n{context}\n"),
    ]
)


def _safe_json_extract(raw: str) -> Dict[str, Any]:
    """
    모델이 드물게 앞뒤에 문자를 붙여도 JSON만 추출.
    """
    if not raw:
        return {}
    raw = raw.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        return json.loads(raw[start : end + 1])
    except Exception:
        return {}


def _default_expires_at(days: int = 90):
    return timezone.now() + timedelta(days=days)


def generate_ai_reply(user_text: str, patient_id: int) -> Dict[str, Any]:
    """
    반환 dict:
    {
      "reply": "...",
      "emotion_label": "...",
      "intent": "...",
      "needs_caregiver_alert": bool,
      "alert_reason": "...",
      "session_summary": "...",
      "user_utterance_summary": "...",
      "context": "..."
    }
    """
    text = (user_text or "").strip()

    # STT 실패 문구 방어
    if not text or "음성 인식 실패" in text:
        return {
            "reply": "제가 잘 못 들었어요. 마이크 쪽으로 조금 더 또렷하게 다시 말씀해 주시겠어요?",
            "emotion_label": "neutral",
            "intent": "chit_chat",
            "needs_caregiver_alert": False,
            "alert_reason": "",
            "session_summary": "음성 인식이 원활하지 않아 재확인이 필요했습니다.",
            "user_utterance_summary": "음성 인식 실패로 재확인이 필요함",
            "context": "",
        }

    # 0) LLM 준비
    llm = _get_llm()
    if llm is None:
        return {
            "reply": "지금은 제가 아직 말을 배우는 중이라 길게 대답을 드리긴 어려워요. 그래도 말씀해 주셔서 고맙습니다.",
            "emotion_label": "neutral",
            "intent": "chit_chat",
            "needs_caregiver_alert": False,
            "alert_reason": "",
            "session_summary": "시스템이 준비되지 않아 기본 응답으로 안내했습니다.",
            "user_utterance_summary": "시스템 준비 미완으로 기본 안내",
            "context": "",
        }

    # 1) intent를 빠르게 분류(LLM 없이) → RAG context 생성
    intent_fast = _classify_intent_fast(text)
    context = retrieve_context(intent_fast, text, patient_id)

    # 2) LLM 1회 호출
    chain = ONE_CALL_PROMPT | llm | StrOutputParser()
    raw = (chain.invoke({"text": text, "context": context}) or "").strip()
    data = _safe_json_extract(raw)

    # 3) 최소 키 보정(절대 500 방지)
    reply = (data.get("reply") or "").strip()
    if not reply:
        reply = "말씀해 주셔서 고맙습니다. 조금만 더 자세히 말씀해 주실 수 있을까요?"

    # 2문장 컷(간단 방어)
    if reply.count(".") + reply.count("!") + reply.count("?") >= 3:
        parts = []
        for p in reply.replace("!", ".").replace("?", ".").split("."):
            p = p.strip()
            if p:
                parts.append(p)
            if len(parts) >= 2:
                break
        reply = ". ".join(parts).strip()
        if reply and not reply.endswith("."):
            reply += "."

    emotion_label = (data.get("emotion_label") or "neutral").strip()
    intent = (data.get("intent") or intent_fast).strip()

    needs_alert = bool(data.get("needs_caregiver_alert", False))
    alert_reason = (data.get("alert_reason") or "").strip()
    session_summary = (data.get("session_summary") or "").strip()

    # (b) 추가: 어르신 발화 요약(원문 저장 금지)
    user_utterance_summary = (data.get("user_utterance_summary") or "").strip()
    if not user_utterance_summary:
        # LLM이 빠뜨렸을 때: 최소 안전 요약(원문 그대로 저장 방지)
        masked = _mask_pii(text)
        user_utterance_summary = (masked[:40] + "…") if len(masked) > 40 else masked

    # patient 보장
    patient, _ = Patient.objects.get_or_create(
        id=patient_id,
        defaults={"name": f"어르신{patient_id}"},
    )

    # 4-A) 비식별 메모리 저장: memory_updates → PatientMemory (upsert)
    updates = data.get("memory_updates") or []
    if isinstance(updates, list):
        saved = 0
        for item in updates:
            if saved >= 3:
                break
            if not isinstance(item, dict):
                continue
            k = (item.get("key") or "").strip()
            v = (item.get("value") or "").strip()
            if not k or not v:
                continue
            if len(k) > 50:
                k = k[:50]
            if len(v) > 255:
                v = v[:255]

            PatientMemory.objects.update_or_create(
                patient=patient,
                key=k,
                defaults={"value": v},
            )
            saved += 1

    # 4-B) 사실 기억 저장: fact_updates → PatientFactMemory
    fact_updates = data.get("fact_updates") or []
    if isinstance(fact_updates, list):
        saved = 0
        for item in fact_updates:
            if saved >= 3:
                break
            if not isinstance(item, dict):
                continue

            fact_type = (item.get("fact_type") or "other").strip()
            if fact_type not in ("family", "plan", "schedule", "other"):
                fact_type = "other"

            subject = (item.get("subject") or "").strip()
            value = (item.get("value") or "").strip()
            note = (item.get("note") or "").strip()

            if not subject or not value:
                continue

            # 길이 제한
            if len(subject) > 50:
                subject = subject[:50]
            if len(value) > 255:
                value = value[:255]
            if len(note) > 120:
                note = note[:120]

            # 만료 기본값(90일)
            expires_at = _default_expires_at(90)

            # 같은 subject+fact_type이면 업데이트(중복 방지)
            PatientFactMemory.objects.update_or_create(
                patient=patient,
                fact_type=fact_type,
                subject=subject,
                defaults={
                    "value": value,
                    "note": note,
                    "expires_at": expires_at,
                },
            )
            saved += 1

    # 최종 반환
    return {
        "reply": reply,
        "emotion_label": emotion_label,
        "intent": intent,
        "needs_caregiver_alert": needs_alert,
        "alert_reason": alert_reason,
        "session_summary": session_summary or "대화를 진행했습니다.",
        "user_utterance_summary": user_utterance_summary or "어르신 발화 요약",
        "context": context,
    }
