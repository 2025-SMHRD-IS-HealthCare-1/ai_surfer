# backend/api/views.py

from __future__ import annotations

import json
import re
import uuid
from datetime import timedelta, datetime, date, time as dtime
from pathlib import Path

from django.conf import settings
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User as AuthUser
from django.core.cache import cache
from django.http import JsonResponse
from django.shortcuts import render, redirect
from django.utils import timezone
from django.utils.dateparse import parse_date
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator

from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework.response import Response

from .models import User, EmotionEvent, DailyEmotionSummary
from care.models import DailySummary, Schedule, Patient, TimeBlockSummary, UtteranceSummary, RiskEvent


from .stt_tts_service import transcribe_audio, synthesize_speech
from .langchain_service import generate_ai_reply
import subprocess

# =========================================================
# 공통
# =========================================================
CT = "application/json; charset=utf-8"

EMOJI_MAP = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😠",
    "worried": "😟",
    "lonely": "🥺",
    "tired": "😩",
    "pain": "🤕",
    "surprised": "😲",
    "neutral": "😐",
}

NEGATIVE_EMOTIONS = {"sad", "angry", "worried", "lonely", "tired", "pain"}


def get_today() -> date:
    """서버 TZ 기준 오늘(date)"""
    return timezone.localdate()


def _to_local_str(dt):
    """timezone-aware datetime -> 'YYYY-MM-DD HH:MM' (서버 TZ 기준)"""
    if not dt:
        return None
    return timezone.localtime(dt).strftime("%Y-%m-%d %H:%M")


def _parse_kst_datetime(time_str: str):
    """
    프론트에서 'YYYY-MM-DD HH:MM' 으로 보내는 값을
    KST로 간주해서 aware datetime으로 변환
    """
    naive = datetime.strptime(time_str, "%Y-%m-%d %H:%M")
    tz = timezone.get_current_timezone()
    return timezone.make_aware(naive, tz)


def _range_to_dt(start_date: date, end_date_excl: date):
    """date 범위를 timezone-aware datetime 범위로 변환: [start_dt, end_dt)"""
    tz = timezone.get_current_timezone()
    start_naive = datetime.combine(start_date, dtime.min)
    end_naive = datetime.combine(end_date_excl, dtime.min)
    start_dt = timezone.make_aware(start_naive, tz)
    end_dt = timezone.make_aware(end_naive, tz)
    return start_dt, end_dt


# =========================================================
# ✅ (최종 고정) TTS 안정화: 날짜/시간 발음 정규화
#
# [사용자 요구사항]
# - 날짜는 열흘/열하루 같은 고유어를 쓰지 않는다.
# - 10일 -> "십 일"로 읽히게 (텍스트: "10 일")
# - 11일 -> "십일 일(=십일일)"로 읽히게 (텍스트: "11 일")
# - 11시30분은 기존대로 "열한 시 삼십 분" OK
# - 11시 0 분 같은 출력 방지 -> 0분은 "정각"
# =========================================================

# 1) 날짜 답변(오늘/내일 등)은 항상 숫자 + 공백 + '일'
def format_korean_date_speak(d: date) -> str:
    """
    예:
      1월 10일 -> "1월 10 일"  (TTS: 십 일)
      1월 11일 -> "1월 11 일"  (TTS: 십일 일 = 사용자가 원하는 '십일일' 형태)
    """
    return f"{d.month}월 {d.day} 일"


# 2) 시(고유어) — 11시는 "열한 시"로
HOUR_NATIVE = {
    0: "열두", 1: "한", 2: "두", 3: "세", 4: "네", 5: "다섯", 6: "여섯",
    7: "일곱", 8: "여덟", 9: "아홉", 10: "열", 11: "열한", 12: "열두",
}


def _hour_native_word(hh: int) -> str:
    """
    0~23 -> 12시간제 고유어
    0,12 -> 열두 / 13 -> 한 / 23 -> 열한
    """
    h = hh % 12
    if h == 0:
        h = 12
    return HOUR_NATIVE.get(h, str(h))


# 3) 분(한자어) — 30분은 "삼십"
_SINO_0_9 = ["영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]


def _min_sino(m: int) -> str:
    """
    0~59 -> 한자어 (삼십, 사십오 등)
    """
    if m < 0:
        return str(m)
    if m < 10:
        return _SINO_0_9[m]
    tens, ones = divmod(m, 10)
    tens_part = "십" if tens == 1 else _SINO_0_9[tens] + "십"
    ones_part = "" if ones == 0 else _SINO_0_9[ones]
    return tens_part + ones_part


def _format_time_for_tts(hh: int, mm: int) -> str:
    """
    0분이면 '정각'으로 강제하여
    '11시 0 분' 같은 읽기 문제를 제거한다.
    """
    if mm == 0:
        return f"{_hour_native_word(hh)} 시 정각"
    return f"{_hour_native_word(hh)} 시 {_min_sino(mm)} 분"


# 4) 정규식들
_time_colon = re.compile(r"\b(\d{1,2})\s*:\s*(\d{1,2})\b")                 # 11:30
_time_kor_full = re.compile(r"(\d{1,2})\s*시\s*(\d{1,2})\s*분")            # 11시30분 / 11시 30분
_time_kor_no_bun = re.compile(r"(\d{1,2})\s*시\s*(\d{1,2})(?!\s*분)")       # 11시30 (분이 없는 경우)
_hour_only = re.compile(r"\b(\d{1,2})\s*시\b(?!\s*\d)")                    # 11시 (뒤에 숫자 없을 때)

# "1월 10일" -> "1월 10 일"
_month_day = re.compile(r"\b(\d{1,2})\s*월\s*(\d{1,2})\s*일\b")

# "10일에/11일까지/12일" -> "10 일에/11 일까지/12 일"
# ※ '일동' 등 단어 오인 방지
_day_only = re.compile(
    r"\b(\d{1,2})\s*일(?!\s*동)\s*(에|까지|부터|쯤|경|정도|후|전|마다|이면|이라면|이야|입니다|입니다요|입니다만)?\b"
)


def normalize_text_for_tts(text: str) -> str:
    """
    - 11:30 / 11시30분 / 11시 30분 / 11시30 -> '열한 시 삼십 분'
    - 11시 -> '열한 시'
    - 11시 0분 -> '열한 시 정각'
    - 1월 10일 -> '1월 10 일'  (TTS: 십 일)
    - 10일에 -> '10 일에'      (TTS: 십 일에)
    """
    if not text:
        return text

    t = str(text).strip()

    # (A) "1월 10일" -> "1월 10 일"
    def repl_md(m):
        mm = int(m.group(1))
        dd = int(m.group(2))
        return f"{mm}월 {dd} 일"

    t = _month_day.sub(repl_md, t)

    # (B) "10일에" -> "10 일에"
    def repl_day_only(m):
        dd = int(m.group(1))
        tail = m.group(2) or ""
        return f"{dd} 일{tail}"

    t = _day_only.sub(repl_day_only, t)

    # (C) 11:30
    def repl_colon(m):
        hh = int(m.group(1))
        mm = int(m.group(2))
        return _format_time_for_tts(hh, mm)

    t = _time_colon.sub(repl_colon, t)

    # (D) 11시30분 / 11시 30분
    def repl_kor_full(m):
        hh = int(m.group(1))
        mm = int(m.group(2))
        return _format_time_for_tts(hh, mm)

    t = _time_kor_full.sub(repl_kor_full, t)

    # (E) 11시30 (분 없는 경우도 강제 처리)
    def repl_kor_no_bun(m):
        hh = int(m.group(1))
        mm = int(m.group(2))
        return _format_time_for_tts(hh, mm)

    t = _time_kor_no_bun.sub(repl_kor_no_bun, t)

    # (F) 11시
    def repl_hour_only(m):
        hh = int(m.group(1))
        return f"{_hour_native_word(hh)} 시"

    t = _hour_only.sub(repl_hour_only, t)

    return t


def _build_answer(head: str, items: list[dict]) -> str:
    """
    ✅ 일정 질문 답변은 '시간(time)'을 절대 읽지 않고, '내용(title)'만 읽는다.
    또한 TTS 축약 방지를 위해 title을 normalize_text_for_tts로 정규화한다.
    """
    if not items:
        return f"{head} 예정된 일정이 없어요."

    show = items[:5]
    rest = len(items) - len(show)

    parts = []
    for it in show:
        raw_title = (it.get("title") or "").strip()
        title = normalize_text_for_tts(raw_title)
        if title:
            parts.append(title)

    if rest > 0:
        parts.append(f"외 {rest}개")

    return f"{head} " + " / ".join(parts) + "."


# =========================================================
# ✅ ask 로직을 함수로 분리 (voice_chat에서도 재사용)
# - 날짜/일정 질문은 LLM을 절대 거치지 않게 하여
#   "오늘도 내일도 9일" 같은 현상을 원천 차단한다.
# =========================================================
def _handle_ask_logic(patient_id: int, q_text: str) -> dict | None:
    q = (q_text or "").strip()
    q_norm = "".join(q.split())
    if not q_norm:
        return None

    today = get_today()
    tomorrow = today + timedelta(days=1)

    # ---- 타입 추정(유지)
    type_ = None
    if any(x in q_norm for x in ["병원", "진료", "검진", "내과", "정형"]):
        type_ = "HOSPITAL"
    elif any(x in q_norm for x in ["여행", "놀러", "강원도", "부산"]):
        type_ = "TRAVEL"
    elif any(x in q_norm for x in ["약", "복용"]):
        type_ = "MEDICINE"

    # ---- 날짜 질문(며칠/날짜/몇일)
    is_date_question = ("며칠" in q_norm) or ("날짜" in q_norm) or ("몇일" in q_norm)

    # 1) 날짜 질문: 오늘
    if ("오늘" in q_norm) and is_date_question and ("내일" not in q_norm):
        ans = f"오늘은 {format_korean_date_speak(today)}이에요."
        ans = normalize_text_for_tts(ans)
        return {"intent": "today_date", "answer": ans, "date_iso": today.isoformat()}

    # 2) 날짜 질문: 내일
    if ("내일" in q_norm) and is_date_question:
        ans = f"내일은 {format_korean_date_speak(tomorrow)}이에요."
        ans = normalize_text_for_tts(ans)
        return {"intent": "tomorrow_date", "answer": ans, "date_iso": tomorrow.isoformat()}

    # 3) 일정 질문: 내일 우선(섞임 방지)
    if "내일" in q_norm:
        qs = Schedule.objects.filter(patient_id=patient_id).order_by("time")
        if type_:
            qs = qs.filter(type=type_)

        items = []
        for s in qs:
            if not s.time:
                continue
            if timezone.localtime(s.time).date() != tomorrow:
                continue
            items.append({"id": s.id, "title": s.title, "type": s.type, "is_done": s.is_done})

        head = "내일 일정은"
        if type_ == "HOSPITAL":
            head = "내일 병원 일정은"
        elif type_ == "TRAVEL":
            head = "내일 여행 일정은"
        elif type_ == "MEDICINE":
            head = "내일 약 복용 일정은"

        ans = _build_answer(head, items)
        ans = normalize_text_for_tts(ans)
        return {
            "intent": "schedule_tomorrow",
            "answer": ans,
            "date_iso": tomorrow.isoformat(),
            "count": len(items),
            "items": items,
        }

    # 4) 일정 질문: 오늘
    if "오늘" in q_norm:
        qs = Schedule.objects.filter(patient_id=patient_id).order_by("time")
        if type_:
            qs = qs.filter(type=type_)

        items = []
        for s in qs:
            if not s.time:
                continue
            if timezone.localtime(s.time).date() != today:
                continue
            items.append({"id": s.id, "title": s.title, "type": s.type, "is_done": s.is_done})

        head = "오늘 일정은"
        if type_ == "HOSPITAL":
            head = "오늘 병원 일정은"
        elif type_ == "TRAVEL":
            head = "오늘 여행 일정은"
        elif type_ == "MEDICINE":
            head = "오늘 약 복용 일정은"

        ans = _build_answer(head, items)
        ans = normalize_text_for_tts(ans)
        return {
            "intent": "schedule_today",
            "answer": ans,
            "date_iso": today.isoformat(),
            "count": len(items),
            "items": items,
        }

    # 5) 예약/언제/몇월/며칠 -> 가장 가까운 일정 1개
    if ("예약" in q_norm) or ("언제" in q_norm) or ("몇월" in q_norm) or ("며칠" in q_norm):
        qs = Schedule.objects.filter(patient_id=patient_id).order_by("time")
        if type_:
            qs = qs.filter(type=type_)

        future_target = None
        past_target = None
        for s in qs:
            if not s.time:
                continue
            dd = timezone.localtime(s.time).date()
            if dd >= today and future_target is None:
                future_target = s
            if dd < today:
                past_target = s

        target = future_target or past_target
        if not target:
            return {"intent": "schedule_next", "answer": "관련된 일정이 없어요."}

        event_date = timezone.localtime(target.time).date()
        rel = "오늘" if event_date == today else ("내일" if event_date == tomorrow else event_date.isoformat())

        raw_title = (target.title or "").strip()
        title = normalize_text_for_tts(raw_title)

        ans = f"{rel} {title}."
        ans = normalize_text_for_tts(ans)
        return {
            "intent": "schedule_next",
            "answer": ans,
            "id": target.id,
            "type": target.type,
            "date_iso": event_date.isoformat(),
            "relative_date": rel,
            "text": title,
            "is_done": target.is_done,
        }

    return None


# =========================================================
# 폐기 API
# =========================================================
@csrf_exempt
def conversation(request):
    return JsonResponse(
        {"message": "이 API는 더 이상 사용하지 않습니다. /api/voice-chat/ 를 사용하세요."},
        status=410,
        json_dumps_params={"ensure_ascii": False},
        content_type=CT,
    )


# =========================================================
# 일정 CRUD: /api/schedule/
# =========================================================
def _expand_repeat(base_dt, repeat, repeat_until):
    tz = timezone.get_current_timezone()

    if base_dt and timezone.is_naive(base_dt):
        base_dt = timezone.make_aware(base_dt, tz)

    if repeat == "NONE":
        return [base_dt]
    if not repeat_until:
        return [base_dt]

    out = [base_dt]
    step = timedelta(days=1) if repeat == "DAILY" else timedelta(days=7)
    cur = base_dt

    while True:
        cur = cur + step
        if timezone.is_naive(cur):
            cur = timezone.make_aware(cur, tz)
        if cur.date() > repeat_until:
            break
        out.append(cur)

    fixed = []
    for dt in out:
        if dt and timezone.is_naive(dt):
            dt = timezone.make_aware(dt, tz)
        fixed.append(dt)
    return fixed


@csrf_exempt
def schedule_view(request):
    """
    GET  /api/schedule/?senior_id=4  또는 patient_id=4
    POST /api/schedule/  {senior_id, title, type, time:"YYYY-MM-DD HH:MM", repeat, repeat_until}
    PATCH/PUT /api/schedule/  {id, ...}
    DELETE /api/schedule/  {id}
    """
    # -------- GET --------
    if request.method == "GET":
        raw_pid = request.GET.get("senior_id") or request.GET.get("patient_id") or "1"
        try:
            patient_id = int(raw_pid)
        except (TypeError, ValueError):
            patient_id = 1

        qs = Schedule.objects.filter(patient_id=patient_id).order_by("time")
        data = []
        for s in qs:
            data.append({
                "id": s.id,
                "patient_id": s.patient_id,
                "title": s.title,
                "type": s.type,
                "time": _to_local_str(s.time),
                "is_done": s.is_done,
                "notified_at": _to_local_str(s.notified_at),
                "repeat": s.repeat,
                "repeat_until": s.repeat_until.isoformat() if s.repeat_until else None,
                "created_at": _to_local_str(s.created_at),
            })

        return JsonResponse(data, safe=False, json_dumps_params={"ensure_ascii": False}, content_type=CT)

    # JSON body 파싱
    try:
        body = json.loads(request.body.decode("utf-8")) if request.body else {}
    except json.JSONDecodeError:
        return JsonResponse({"message": "JSON 형식이 올바르지 않습니다."},
                            status=400, json_dumps_params={"ensure_ascii": False}, content_type=CT)

    # -------- POST (생성) --------
    if request.method == "POST":
        raw_pid = body.get("senior_id") or body.get("patient_id")
        title = body.get("title")
        type_ = body.get("type", "OTHER")
        time_str = body.get("time")
        repeat = body.get("repeat", "NONE")
        repeat_until_str = body.get("repeat_until")

        if not (raw_pid and title and time_str):
            return JsonResponse({"message": "senior_id(patient_id), title, time 은 필수입니다."},
                                status=400, json_dumps_params={"ensure_ascii": False}, content_type=CT)

        try:
            patient_id = int(raw_pid)
        except (TypeError, ValueError):
            return JsonResponse({"message": "patient_id(senior_id)가 올바르지 않습니다."},
                                status=400, json_dumps_params={"ensure_ascii": False}, content_type=CT)

        try:
            base_dt = _parse_kst_datetime(time_str)
        except ValueError:
            return JsonResponse({"message": "time 형식은 'YYYY-MM-DD HH:MM' 이어야 합니다."},
                                status=400, json_dumps_params={"ensure_ascii": False}, content_type=CT)

        repeat_until = None
        if repeat_until_str:
            try:
                repeat_until = datetime.strptime(repeat_until_str, "%Y-%m-%d").date()
            except ValueError:
                return JsonResponse({"message": "repeat_until 형식은 'YYYY-MM-DD' 이어야 합니다."},
                                    status=400, json_dumps_params={"ensure_ascii": False}, content_type=CT)

        Patient.objects.get_or_create(id=patient_id, defaults={"name": f"어르신{patient_id}"})

        dt_list = _expand_repeat(base_dt, repeat, repeat_until)

        created = []
        for dt in dt_list:
            s = Schedule.objects.create(
                patient_id=patient_id,
                title=title,
                type=type_,
                time=dt,
                repeat=repeat,
                repeat_until=repeat_until,
            )
            created.append({
                "id": s.id,
                "patient_id": s.patient_id,
                "title": s.title,
                "type": s.type,
                "time": _to_local_str(s.time),
                "is_done": s.is_done,
                "repeat": s.repeat,
                "repeat_until": s.repeat_until.isoformat() if s.repeat_until else None,
                "created_at": _to_local_str(s.created_at),
            })

        return JsonResponse({"created": created},
                            status=201, json_dumps_params={"ensure_ascii": False}, content_type=CT)

    # -------- PATCH/PUT (수정) --------
    if request.method in ("PATCH", "PUT"):
        sid = body.get("id")
        if not sid:
            return JsonResponse({"message": "id가 필요합니다."},
                                status=400, json_dumps_params={"ensure_ascii": False}, content_type=CT)

        try:
            s = Schedule.objects.get(id=int(sid))
        except Schedule.DoesNotExist:
            return JsonResponse({"message": "해당 일정이 없습니다."},
                                status=404, json_dumps_params={"ensure_ascii": False}, content_type=CT)

        if "title" in body:
            s.title = body["title"]
        if "type" in body:
            s.type = body["type"]
        if "time" in body:
            try:
                s.time = _parse_kst_datetime(body["time"])
            except ValueError:
                return JsonResponse({"message": "time 형식은 'YYYY-MM-DD HH:MM' 이어야 합니다."},
                                    status=400, json_dumps_params={"ensure_ascii": False}, content_type=CT)
        if "is_done" in body:
            s.is_done = bool(body["is_done"])

        s.save()

        return JsonResponse({
            "id": s.id,
            "patient_id": s.patient_id,
            "title": s.title,
            "type": s.type,
            "time": _to_local_str(s.time),
            "is_done": s.is_done,
            "notified_at": _to_local_str(s.notified_at),
            "repeat": s.repeat,
            "repeat_until": s.repeat_until.isoformat() if s.repeat_until else None,
            "created_at": _to_local_str(s.created_at),
        }, json_dumps_params={"ensure_ascii": False}, content_type=CT)

    # -------- DELETE (삭제) --------
    if request.method == "DELETE":
        sid = body.get("id")
        if not sid:
            return JsonResponse({"message": "id가 필요합니다."},
                                status=400, json_dumps_params={"ensure_ascii": False}, content_type=CT)

        deleted, _ = Schedule.objects.filter(id=int(sid)).delete()
        if deleted == 0:
            return JsonResponse({"message": "해당 일정이 없습니다."},
                                status=404, json_dumps_params={"ensure_ascii": False}, content_type=CT)

        return JsonResponse({"status": "ok", "deleted": int(sid)},
                            json_dumps_params={"ensure_ascii": False}, content_type=CT)

    return JsonResponse({"message": "GET/POST/PATCH/PUT/DELETE만 지원합니다."},
                        status=405, json_dumps_params={"ensure_ascii": False}, content_type=CT)


# =========================================================
# 보호자 페이지 (그대로 유지)
# =========================================================
@login_required(login_url="/caregiver/login/")
def caregiver_dashboard_page(request):
    user = request.user

    if user.is_superuser:
        pid = request.GET.get("patient_id")
        try:
            patient_id = int(pid) if pid is not None else 1
        except (TypeError, ValueError):
            patient_id = 1
    else:
        m = re.search(r"(\d+)$", user.username)
        patient_id = int(m.group(1)) if m else 1

    patient, _ = Patient.objects.get_or_create(id=patient_id, defaults={"name": f"어르신{patient_id}"})

    today = timezone.localdate()
    dates = [today - timedelta(days=i) for i in range(4)]

    daily_summaries = []
    for d in dates:
        try:
            s = DailySummary.objects.get(patient=patient, date=d)
            daily_summaries.append(
                {
                    "date": d,
                    "exists": True,
                    "summary_text": s.summary_text,
                    "total_utterances": s.total_utterances,
                    "negative_ratio": s.negative_ratio,
                    "max_risk_level": s.max_risk_level,
                    "has_risky_event": s.has_risky_event,
                }
            )
        except DailySummary.DoesNotExist:
            daily_summaries.append(
                {
                    "date": d,
                    "exists": False,
                    "summary_text": "",
                    "total_utterances": 0,
                    "negative_ratio": 0.0,
                    "max_risk_level": 0,
                    "has_risky_event": False,
                }
            )

    start_date = today - timedelta(days=6)
    risky_days = DailySummary.objects.filter(
        patient=patient,
        date__range=(start_date, today),
        has_risky_event=True,
    ).order_by("date")

    schedules = Schedule.objects.filter(patient=patient).order_by("time")

    context = {
        "patient_id": patient.id,
        "patient_name": patient.name,
        "daily_summaries": daily_summaries,
        "risky_days": risky_days,
        "schedules": schedules,
    }
    return render(request, "caregiver_dashboard.html", context)


def caregiver_signup(request):
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password1 = request.POST.get("password1", "")
        password2 = request.POST.get("password2", "")

        error = None
        if not username or not password1 or not password2:
            error = "모든 항목을 입력해주세요."
        elif password1 != password2:
            error = "비밀번호가 서로 일치하지 않습니다."
        else:
            if AuthUser.objects.filter(username=username).exists():
                error = "이미 사용 중인 아이디입니다."

        if error:
            return render(request, "caregiver_signup.html", {"error": error, "username": username})

        user = AuthUser.objects.create_user(username=username, password=password1)
        login(request, user)
        return redirect("/caregiver/dashboard/")

    return render(request, "caregiver_signup.html")


@login_required(login_url="/caregiver/login/")
def caregiver_admin_patient_list(request):
    user = request.user
    if not user.is_superuser:
        return redirect("caregiver_dashboard")

    patients = Patient.objects.all().order_by("id")
    return render(request, "caregiver_admin_patient_list.html", {"patients": patients})


def caregiver_login(request):
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "")

        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            if user.is_superuser:
                return redirect("/caregiver/admin/patients/")
            else:
                return redirect("/caregiver/dashboard/")
        else:
            error = "아이디 또는 비밀번호가 올바르지 않습니다."
            return render(request, "caregiver_login.html", {"error": error, "username": username})

    return render(request, "caregiver_login.html")


def caregiver_logout(request):
    logout(request)
    return redirect("/caregiver/login/")


# =========================================================
# 감정 요약 업데이트 헬퍼 (중복 제거: 1개만 유지)
# =========================================================
def _update_daily_summary(user, emotions):
    today = timezone.localdate()

    summary, _ = DailyEmotionSummary.objects.get_or_create(
        user=user,
        date=today,
        defaults={
            "total_count": 0,
            "happy_count": 0,
            "sad_count": 0,
            "angry_count": 0,
            "worried_count": 0,
            "lonely_count": 0,
            "tired_count": 0,
            "pain_count": 0,
            "surprised_count": 0,
            "neutral_count": 0,
            "risk_level": 0,
        },
    )

    summary.total_count += 1
    emotions = emotions or ["neutral"]

    for label in emotions:
        fn = f"{label}_count"
        if hasattr(summary, fn):
            setattr(summary, fn, getattr(summary, fn) + 1)

    negative_sum = sum(getattr(summary, f"{e}_count") for e in NEGATIVE_EMOTIONS)
    neg_ratio = negative_sum / summary.total_count if summary.total_count else 0

    if neg_ratio >= 0.5:
        summary.risk_level = 2
    elif neg_ratio >= 0.3:
        summary.risk_level = 1
    else:
        summary.risk_level = 0

    summary.save()


def refine_emotion_label(user_text: str, raw_label: str) -> str:
    if not user_text:
        return raw_label or "neutral"

    text = user_text.replace(" ", "")

    pain_keywords = [
        "아파", "아프", "쑤시", "쑤셔", "통증", "결려", "저려", "찌릿",
        "허리아파", "다리아파", "무릎아파", "어깨아파", "머리아파", "배가아",
        "속이안좋", "속안좋", "몸이안좋", "몸안좋",
        "다리가아", "허리가아", "무릎이아", "어깨가아", "머리가아",
    ]
    if any(k in text for k in pain_keywords):
        return "pain"

    sad_keywords = ["슬퍼", "우울", "눈물", "서러워", "힘들어", "죽고싶", "살기싫", "마음아파"]
    if any(k in text for k in sad_keywords):
        return "sad"

    lonely_keywords = ["외로워", "외롭", "적적해", "혼자인것같"]
    if any(k in text for k in lonely_keywords):
        return "lonely"

    worried_keywords = ["걱정", "불안", "초조", "근심"]
    if any(k in text for k in worried_keywords):
        return "worried"

    tired_keywords = ["피곤", "지쳤", "기운이없", "힘이없", "눕고싶"]
    if any(k in text for k in tired_keywords):
        return "tired"

    angry_keywords = ["화나", "짜증", "열받", "빡치", "성질나"]
    if any(k in text for k in angry_keywords):
        return "angry"

    return raw_label or "neutral"


SUMMARY_TEXT_MAP = {
    "happy": "오늘은 대체로 기분이 좋다고 말씀하셨습니다.",
    "sad": "오늘은 마음이 우울하거나 힘들다고 여러 번 말씀하셨습니다.",
    "angry": "오늘은 화가 나거나 짜증 나는 감정을 표현하셨습니다.",
    "worried": "오늘은 걱정이나 불안을 여러 번 표현하셨습니다.",
    "lonely": "오늘은 외롭거나 적적하다고 느끼시는 말씀을 하셨습니다.",
    "tired": "오늘은 많이 피곤하고 지쳤다고 말씀하셨습니다.",
    "pain": "오늘은 몸이 아프거나 통증이 있다는 말씀을 하셨습니다.",
    "surprised": "오늘은 놀라거나 예상 밖 상황에 대한 말씀을 하셨습니다.",
    "neutral": "오늘은 일상적인 이야기를 주로 나누셨습니다.",
}


def build_daily_summary_snippet(label: str) -> str:
    return SUMMARY_TEXT_MAP.get(label, "오늘은 일상적인 이야기를 주로 나누셨습니다.")


def get_time_block(dt):
    h = dt.hour
    if h >= 21 or h < 3:
        return "NIGHT"
    elif 3 <= h < 7:
        return "DAWN"
    elif 7 <= h < 12:
        return "MORNING"
    else:
        return "AFTERNOON"


STOP_WORDS = ["그만", "끝", "그만해", "멈춰"]


def is_stop_utterance(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    return any((w == t) or (w in t) for w in STOP_WORDS)


def is_trivial_summary(s: str) -> bool:
    t = (s or "").strip()
    if not t:
        return True
    if any(w in t for w in ["그만", "대화 종료", "대화를 끝", "멈춰"]):
        return True
    if len(t) < 8:
        return True
    return False


# =========================================================
# 핵심 음성 API: /api/voice-chat/
# - (현재 안정 우선) 모든 분기에서 TTS를 "즉시" 생성해서 audio_url 반환
# - tmp_audio 파일 누적 방지
# =========================================================
@csrf_exempt
@api_view(["POST"])
@parser_classes([MultiPartParser, FormParser])
def voice_chat(request):
    import time

    t0_total = time.perf_counter()
    audio_file = request.FILES.get("audio")

    senior_id_raw = (
        request.data.get("senior_id")
        or request.data.get("patient_id")
        or request.POST.get("senior_id")
        or request.POST.get("patient_id")
    )

    if audio_file is None:
        return Response({"error": "audio 파일이 필요합니다."}, status=400)
    if senior_id_raw is None:
        return Response({"error": "senior_id(patient_id)가 필요합니다."}, status=400)

    try:
        patient_id = int(senior_id_raw)
    except (TypeError, ValueError):
        return Response({"error": "senior_id(patient_id)는 정수여야 합니다."}, status=400)

    senior_id_str = str(patient_id)
    print("VOICE_CHAT senior_id:", patient_id, "patient_id:", patient_id)

    patient, _ = Patient.objects.get_or_create(
        id=patient_id,
        defaults={"name": f"어르신{patient_id}"},
    )

    user_obj, _ = User.objects.get_or_create(
        user_name=f"어르신{patient_id}",
        defaults={"birth_year": 1950, "gender": "F"},
    )

    # --------------------------
    # (b) 원문 저장 금지 정책 보조
    # --------------------------
    def _mask_pii_local(s: str) -> str:
        if not s:
            return ""
        out = s
        out = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[EMAIL]", out)
        out = re.sub(r"(01[016789]|0\d{1,2})[- ]?\d{3,4}[- ]?\d{4}", "[PHONE]", out)
        out = re.sub(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b", "[CARD]", out)
        out = re.sub(r"\d", "■", out)
        return out

    # =========================================================
    # ✅ 업로드 저장 + STT 입력 WAV 보장 (16k mono PCM16)
    # =========================================================
    t0_io = time.perf_counter()

    tmp_dir = Path(settings.MEDIA_ROOT) / "tmp_audio"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    uid = uuid.uuid4().hex

    # 원본 저장
    orig_name = (audio_file.name or "upload").strip()
    orig_suffix = Path(orig_name).suffix.lower() or ".bin"
    src_path = tmp_dir / f"{uid}_src{orig_suffix}"

    # STT용 변환 wav
    stt_wav_path = tmp_dir / f"{uid}_stt.wav"

    def _cleanup_tmp():
        try:
            if src_path.exists():
                src_path.unlink(missing_ok=True)
        except Exception:
            pass
        try:
            if stt_wav_path.exists():
                stt_wav_path.unlink(missing_ok=True)
        except Exception:
            pass

    def _to_16k_wav(src: Path, dst: Path):
        cmd = [
            "ffmpeg", "-y",
            "-i", str(src),
            "-ac", "1",
            "-ar", "16000",
            "-acodec", "pcm_s16le",
            str(dst),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print("FFMPEG STDERR:", p.stderr)
            raise RuntimeError("ffmpeg convert failed")

    try:
        with open(src_path, "wb") as f:
            for chunk in audio_file.chunks():
                f.write(chunk)

        _to_16k_wav(src_path, stt_wav_path)

        # STT 입력 파일 로그(안전)
        try:
            import wave
            import struct
            import math

            with wave.open(str(stt_wav_path), "rb") as wf:
                ch = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                sr = wf.getframerate()
                frames = wf.getnframes()
                dur = frames / float(sr) if sr else 0.0

                raw = wf.readframes(min(frames, sr * 2))  # 최대 2초 샘플링
                if sampwidth == 2 and raw:
                    cnt = len(raw) // 2
                    vals = struct.unpack("<" + "h" * cnt, raw)
                    if cnt > 0:
                        squares = 0.0
                        peak = 0.0
                        for v in vals:
                            fv = v / 32768.0
                            squares += fv * fv
                            av = abs(fv)
                            if av > peak:
                                peak = av
                        rms_ = math.sqrt(squares / cnt)
                    else:
                        rms_, peak = 0.0, 0.0
                else:
                    rms_, peak = 0.0, 0.0

            print("[WAV_DEBUG] ch=", ch, "sampwidth=", sampwidth, "sr=", sr, "frames=", frames,
                  "sec=", round(dur, 3), "approx_rms=", round(rms_, 6), "approx_peak=", round(peak, 6))
            print("[VOICE_CHAT_DEBUG] stt_file_bytes =", stt_wav_path.stat().st_size)
        except Exception as e:
            print("[UPLOAD_DEBUG] stt_read_fail:", str(stt_wav_path), repr(e))

        print(f"[TIME] upload+convert+wav_debug = {time.perf_counter() - t0_io:.3f}s")

        # =========================================================
        # ✅ STT
        # =========================================================
        t0_stt = time.perf_counter()
        user_text = transcribe_audio(str(stt_wav_path))
        print(f"[TIME] STT = {time.perf_counter() - t0_stt:.3f}s")
        print("ASK user_text:", user_text)

    except Exception as e:
        _cleanup_tmp()
        return Response({"error": f"audio convert/STT prep failed: {e}"}, status=400)

    # STT 끝났으면 tmp는 여기서 지워도 됨(원본/변환 누적 방지)
    _cleanup_tmp()

    # =========================================================
    # ✅ (공통) 즉시 TTS WAV 생성 → audio_url 반환 헬퍼
    # =========================================================
    def _tts_make_audio_url(text: str) -> str:
        try:
            text = (text or "").strip()
            if not text:
                return ""

            try:
                text_norm = normalize_text_for_tts(text)
            except Exception:
                text_norm = text

            audio_bytes = synthesize_speech(text_norm)

            voice_dir = Path(settings.MEDIA_ROOT) / "voice"
            voice_dir.mkdir(parents=True, exist_ok=True)

            filename = f"{uuid.uuid4().hex}.wav"
            tts_path = voice_dir / filename
            with open(tts_path, "wb") as f:
                f.write(audio_bytes)

            rel_path = tts_path.relative_to(settings.MEDIA_ROOT)
            return settings.MEDIA_URL + str(rel_path).replace("\\", "/")

        except Exception as e:
            print(f"[VOICE_CHAT_TTS_ERROR] {repr(e)}")
            return ""

    # =========================================================
    # ✅ STT 실패 즉시 반환 (audio_url까지 포함)
    # =========================================================
    if (not user_text) or str(user_text).startswith("(음성 인식 실패"):
        now = timezone.now()
        reply_text = "죄송해요. 방금 말씀을 또렷하게 듣지 못했어요. 한 문장으로 천천히 다시 말씀해 주실래요?"

        audio_url = _tts_make_audio_url(reply_text)

        cache.set(
            f"senior:{senior_id_str}:robot_state",
            {"reply_text": reply_text, "audio_url": audio_url, "updated_at": now.isoformat()},
            timeout=60 * 60,
        )
        cache.set(
            f"senior:{senior_id_str}:caregiver_state",
            {
                "senior_id": senior_id_str,
                "emotion_label": "neutral",
                "emoji": "😐",
                "needs_caregiver_alert": False,
                "alert_reason": "",
                "session_summary": "음성 인식이 불안정하여 재확인이 필요합니다.",
                "last_user_summary": "음성 인식 실패로 재요청",
                "risk_level": 0,
                "updated_at": now.isoformat(),
            },
            timeout=60 * 60,
        )

        print(f"[TIME] TOTAL(STT_FAIL_INLINE_TTS) = {time.perf_counter() - t0_total:.3f}s")
        return Response(
            {
                "status": "ok",
                "senior_id": senior_id_str,
                "user_text": "",
                "reply_text": reply_text,
                "emotion_label": "neutral",
                "emotions": ["neutral"],
                "emoji": "😐",
                "audio_url": audio_url,
                "tts_pending": False,
                "updated_at": now.isoformat(),
                "intent": "stt_fail",
                "needs_caregiver_alert": False,
                "alert_reason": "",
                "session_summary": "음성 인식이 불안정하여 재확인이 필요합니다.",
                "user_utterance_summary": "음성 인식 실패로 재요청",
                "risk_level": 0,
            },
            status=200,
        )

    # =========================================================
    # ✅ 일정/날짜 질문은 LLM 거치지 않음 (기존 유지)
    # =========================================================
    def _looks_like_schedule_or_date(text: str) -> bool:
        if not text:
            return False
        t = text.strip()
        keywords = [
            "일정", "약속", "스케줄", "예약", "몇 시", "몇시", "시간", "출발", "도착",
            "오늘", "내일", "모레", "어제", "이번주", "다음주", "이번 달", "다음 달",
            "날짜", "요일", "언제",
        ]
        return any(k in t for k in keywords)

    ask_res = None
    if _looks_like_schedule_or_date(user_text):
        t0_ask = time.perf_counter()
        ask_res = _handle_ask_logic(patient_id, user_text)
        print(f"[TIME] ASK(router) = {time.perf_counter() - t0_ask:.3f}s")
    else:
        print("[ASK] skipped (no schedule/date trigger)")

    ASK_INTENTS = {
        "today_date", "tomorrow_date", "yesterday_date", "date_query",
        "today_schedule", "tomorrow_schedule", "schedule_query",
        "schedule_today", "schedule_tomorrow",
    }

    def _normalize_ask_intent(x: str) -> str:
        x = (x or "").strip()
        if x == "schedule_today":
            return "today_schedule"
        if x == "schedule_tomorrow":
            return "tomorrow_schedule"
        return x

    # =========================================================
    # ✅ ASK 분기 (TTS 즉시 생성해서 audio_url 포함 반환)
    # =========================================================
    if ask_res and _normalize_ask_intent(ask_res.get("intent")) in ASK_INTENTS and ask_res.get("answer"):
        ai_text = (ask_res["answer"] or "").strip()
        intent_name = _normalize_ask_intent((ask_res.get("intent") or "").strip())

        now = timezone.now()

        if intent_name in ("today_date", "tomorrow_date", "yesterday_date", "date_query"):
            user_summary = "날짜 관련 질문"
        elif intent_name in ("today_schedule", "tomorrow_schedule", "schedule_query"):
            user_summary = "일정 관련 질문"
        else:
            user_summary = "일정/날짜 관련 질문"

        UtteranceSummary.objects.create(
            patient=patient,
            emotion_label="neutral",
            user_summary=user_summary,
            risk_level=0,
            needs_alert=False,
            alert_reason="",
        )

        audio_url = _tts_make_audio_url(ai_text)

        cache.set(
            f"senior:{senior_id_str}:robot_state",
            {"reply_text": ai_text, "audio_url": audio_url, "updated_at": now.isoformat()},
            timeout=60 * 60,
        )

        cache.set(
            f"senior:{senior_id_str}:caregiver_state",
            {
                "senior_id": senior_id_str,
                "emotion_label": "neutral",
                "emoji": "😐",
                "needs_caregiver_alert": False,
                "alert_reason": "",
                "session_summary": "",
                "last_user_summary": user_summary,
                "risk_level": 0,
                "updated_at": now.isoformat(),
            },
            timeout=60 * 60,
        )

        print(f"[TIME] TOTAL(ASK_INLINE_TTS) = {time.perf_counter() - t0_total:.3f}s")
        return Response(
            {
                "status": "ok",
                "senior_id": senior_id_str,
                "user_text": user_text,
                "reply_text": ai_text,
                "emotion_label": "neutral",
                "emotions": ["neutral"],
                "emoji": "😐",
                "audio_url": audio_url,
                "tts_pending": False,
                "updated_at": now.isoformat(),
                "intent": intent_name,
                "needs_caregiver_alert": False,
                "alert_reason": "",
                "session_summary": "",
                "user_utterance_summary": user_summary,
                "risk_level": 0,
            },
            status=200,
        )

    # =========================================================
    # ✅ 종료 발화 처리 (TTS 즉시 생성해서 audio_url 포함)
    # =========================================================
    if is_stop_utterance(user_text):
        stop_reply = normalize_text_for_tts("알겠습니다. 대화를 종료할게요.")
        now = timezone.now()

        UtteranceSummary.objects.create(
            patient=patient,
            emotion_label="neutral",
            user_summary="대화 종료 요청",
            risk_level=0,
            needs_alert=False,
            alert_reason="",
        )

        audio_url = _tts_make_audio_url(stop_reply)

        cache.set(
            f"senior:{senior_id_str}:robot_state",
            {"reply_text": stop_reply, "audio_url": audio_url, "updated_at": now.isoformat()},
            timeout=60 * 60,
        )

        cache.set(
            f"senior:{senior_id_str}:caregiver_state",
            {
                "senior_id": senior_id_str,
                "emotion_label": "neutral",
                "emoji": "😐",
                "needs_caregiver_alert": False,
                "alert_reason": "",
                "session_summary": "",
                "last_user_summary": "대화 종료 요청",
                "risk_level": 0,
                "updated_at": now.isoformat(),
            },
            timeout=60 * 60,
        )

        print(f"[TIME] TOTAL(STOP_INLINE_TTS) = {time.perf_counter() - t0_total:.3f}s")
        return Response(
            {
                "status": "ok",
                "senior_id": senior_id_str,
                "user_text": user_text,
                "reply_text": stop_reply,
                "emotion_label": "neutral",
                "emotions": ["neutral"],
                "emoji": "😐",
                "audio_url": audio_url,
                "tts_pending": False,
                "updated_at": now.isoformat(),
                "intent": "stop",
                "needs_caregiver_alert": False,
                "alert_reason": "",
                "session_summary": "",
                "user_utterance_summary": "대화 종료 요청",
                "risk_level": 0,
            },
            status=200,
        )

    # =========================================================
    # ✅ 일반 대화: LLM (기존 로직 유지 + TTS 즉시 생성)
    # =========================================================
    t0_llm = time.perf_counter()
    result = generate_ai_reply(user_text, patient_id)
    print(f"[TIME] LLM(generate_ai_reply) = {time.perf_counter() - t0_llm:.3f}s")

    ai_text = normalize_text_for_tts((result.get("reply") or "").strip())
    if not ai_text:
        ai_text = "말씀해 주셔서 고맙습니다. 조금만 더 자세히 말씀해 주실래요?"

    llm_label = (result.get("emotion_label") or "neutral").strip()
    label = refine_emotion_label(user_text, llm_label)
    emoji = EMOJI_MAP.get(label, "😐")
    emotions = [label]

    EmotionEvent.objects.create(user=user_obj, label=label)
    _update_daily_summary(user_obj, emotions)

    user_summary = (result.get("user_utterance_summary") or "").strip()
    if not user_summary:
        masked = _mask_pii_local(user_text)
        user_summary = (masked[:40] + "…") if len(masked) > 40 else masked

    needs_alert_flag = bool(result.get("needs_caregiver_alert", False))
    intent_val = (result.get("intent") or "").strip()
    alert_reason = (result.get("alert_reason") or "").strip()

    if intent_val == "emergency" or needs_alert_flag:
        risk_level = 2
    elif label in NEGATIVE_EMOTIONS:
        risk_level = 1
    else:
        risk_level = 0

    user_summary = (user_summary or "").strip()
    if len(user_summary) > 80:
        user_summary = user_summary[:80] + "…"

    UtteranceSummary.objects.create(
        patient=patient,
        emotion_label=label,
        user_summary=user_summary,
        risk_level=risk_level,
        needs_alert=needs_alert_flag,
        alert_reason=alert_reason,
    )

    if risk_level >= 2:
        RiskEvent.objects.create(
            patient=patient,
            risk_level=risk_level,
            short_reason=(alert_reason or "위험 감정/상황 감지")[:255],
        )

    # DailySummary/TimeBlockSummary 업데이트(기존 로직 유지)
    session_summary_clean = ""
    try:
        now_local = timezone.localtime()
        today = now_local.date()
        block = get_time_block(now_local)

        ds, _ = DailySummary.objects.get_or_create(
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

        prev_total = int(ds.total_utterances or 0)
        prev_neg = int(round((ds.negative_ratio or 0.0) * prev_total)) if prev_total > 0 else 0

        new_total = prev_total + 1
        new_neg = prev_neg + (1 if label in NEGATIVE_EMOTIONS else 0)

        ds.total_utterances = new_total
        ds.negative_ratio = (new_neg / new_total) if new_total > 0 else 0.0
        ds.max_risk_level = max(int(ds.max_risk_level or 0), int(risk_level))
        if risk_level >= 2:
            ds.has_risky_event = True

        session_summary_clean = (result.get("session_summary") or "").strip()
        ds.summary_text = (
            session_summary_clean
            if session_summary_clean and not is_trivial_summary(session_summary_clean)
            else build_daily_summary_snippet(label)
        )
        ds.save()

        tbs, _ = TimeBlockSummary.objects.get_or_create(
            patient=patient,
            date=today,
            block=block,
            defaults={
                "summary_text": "",
                "total_utterances": 0,
                "negative_ratio": 0.0,
                "max_risk_level": 0,
                "has_risky_event": False,
            },
        )

        prev_total_b = int(tbs.total_utterances or 0)
        prev_neg_b = int(round((tbs.negative_ratio or 0.0) * prev_total_b)) if prev_total_b > 0 else 0

        new_total_b = prev_total_b + 1
        new_neg_b = prev_neg_b + (1 if label in NEGATIVE_EMOTIONS else 0)

        tbs.total_utterances = new_total_b
        tbs.negative_ratio = (new_neg_b / new_total_b) if new_total_b > 0 else 0.0
        tbs.max_risk_level = max(int(tbs.max_risk_level or 0), int(risk_level))
        if risk_level >= 2 or label in NEGATIVE_EMOTIONS:
            tbs.has_risky_event = True

        tbs.summary_text = ds.summary_text
        tbs.save()

    except Exception as e:
        print(f"[에러] DailySummary/TimeBlockSummary 업데이트 중 예외 발생: {e}")
        session_summary_clean = ""

    # =========================================================
    # ✅ 여기서 핵심: LLM 응답도 audio_url 즉시 생성(라파가 바로 재생)
    # =========================================================
    now = timezone.now()

    audio_url = _tts_make_audio_url(ai_text)

    cache.set(
        f"senior:{senior_id_str}:robot_state",
        {"reply_text": ai_text, "audio_url": audio_url, "updated_at": now.isoformat()},
        timeout=60 * 60,
    )

    cache.set(
        f"senior:{senior_id_str}:caregiver_state",
        {
            "senior_id": senior_id_str,
            "emotion_label": label,
            "emoji": emoji,
            "needs_caregiver_alert": needs_alert_flag,
            "alert_reason": alert_reason,
            "session_summary": session_summary_clean,
            "last_user_summary": user_summary,
            "risk_level": int(risk_level),
            "updated_at": now.isoformat(),
        },
        timeout=60 * 60,
    )

    print(f"[TIME] TOTAL(LLM_INLINE_TTS) = {time.perf_counter() - t0_total:.3f}s")
    return Response(
        {
            "status": "ok",
            "senior_id": senior_id_str,
            "user_text": user_text,
            "reply_text": ai_text,
            "emotion_label": label,
            "emotions": emotions,
            "emoji": emoji,
            "audio_url": audio_url,       # ✅ 즉시 재생
            "tts_pending": False,
            "updated_at": now.isoformat(),
            "intent": intent_val,
            "needs_caregiver_alert": needs_alert_flag,
            "alert_reason": alert_reason,
            "session_summary": session_summary_clean,
            "user_utterance_summary": user_summary,
            "risk_level": int(risk_level),
        },
        status=200,
    )





# =========================================================
# 보호자 요약 API
# =========================================================
@api_view(["GET"])
def caregiver_summary_today(request):
    senior_id = request.query_params.get("senior_id")
    if not senior_id:
        return Response({"error": "senior_id가 필요합니다."}, status=400)

    try:
        patient_id = int(senior_id)
    except ValueError:
        return Response({"error": "senior_id는 정수여야 합니다."}, status=400)

    today = timezone.localdate()

    blocks_order = [
        ("NIGHT", "야간"),
        ("DAWN", "새벽"),
        ("MORNING", "오전"),
        ("AFTERNOON", "오후"),
    ]

    patient = Patient.objects.filter(id=patient_id).first()
    if not patient:
        return Response(
            {
                "senior_id": str(patient_id),
                "date": str(today),
                "blocks": [
                    {
                        "block": code,
                        "label": label,
                        "summary_text": "",
                        "total_utterances": 0,
                        "negative_ratio": 0.0,
                        "has_risky_event": False,
                        "max_risk_level": 0,
                    }
                    for code, label in blocks_order
                ],
            },
            status=200,
        )

    qs = TimeBlockSummary.objects.filter(patient=patient, date=today)
    by_block = {x.block: x for x in qs}

    blocks = []
    for code, label in blocks_order:
        obj = by_block.get(code)
        if obj:
            blocks.append(
                {
                    "block": code,
                    "label": label,
                    "summary_text": obj.summary_text or "",
                    "total_utterances": obj.total_utterances,
                    "negative_ratio": float(obj.negative_ratio),
                    "has_risky_event": bool(obj.has_risky_event),
                    "max_risk_level": int(obj.max_risk_level),
                }
            )
        else:
            blocks.append(
                {
                    "block": code,
                    "label": label,
                    "summary_text": "",
                    "total_utterances": 0,
                    "negative_ratio": 0.0,
                    "has_risky_event": False,
                    "max_risk_level": 0,
                }
            )

    return Response(
        {"senior_id": str(patient_id), "date": str(today), "blocks": blocks},
        status=200,
    )


def caregiver_summary_by_date(request):
    senior_id = request.GET.get("senior_id")
    date_str = request.GET.get("date")

    if not senior_id or not date_str:
        return JsonResponse(
            {"status": "error", "message": "senior_id, date가 필요합니다."},
            status=400,
            json_dumps_params={"ensure_ascii": False},
        )

    d = parse_date(date_str)
    if d is None:
        return JsonResponse(
            {"status": "error", "message": "date 형식은 YYYY-MM-DD 이어야 합니다."},
            status=400,
            json_dumps_params={"ensure_ascii": False},
        )

    qs = DailySummary.objects.filter(patient_id=int(senior_id), date=d)
    if not qs.exists():
        return JsonResponse(
            {
                "status": "empty",
                "senior_id": str(senior_id),
                "date": date_str,
                "summary_text": "",
                "total_utterances": 0,
                "negative_ratio": 0.0,
                "has_risky_event": False,
                "max_risk_level": 0,
            },
            json_dumps_params={"ensure_ascii": False},
        )

    s = qs.first()
    return JsonResponse(
        {
            "status": "ok",
            "senior_id": str(senior_id),
            "date": s.date.strftime("%Y-%m-%d"),
            "summary_text": s.summary_text or "",
            "total_utterances": s.total_utterances,
            "negative_ratio": float(s.negative_ratio),
            "has_risky_event": bool(s.has_risky_event),
            "max_risk_level": int(s.max_risk_level),
        },
        json_dumps_params={"ensure_ascii": False},
    )


# =========================================================
# 보호자 상태 캐시 조회
# =========================================================
@api_view(["GET"])
def caregiver_state(request):
    senior_id = request.query_params.get("senior_id")
    if not senior_id:
        return Response({"error": "senior_id가 필요합니다."}, status=400)

    key = f"senior:{str(senior_id)}:caregiver_state"
    data = cache.get(key)

    if not data:
        return Response(
            {
                "senior_id": str(senior_id),
                "emotion_label": "neutral",
                "emoji": "😐",
                "needs_caregiver_alert": False,
                "alert_reason": "",
                "session_summary": "",
                "updated_at": timezone.now().isoformat(),
                "status": "empty",
            },
            status=200,
        )

    data["status"] = "ok"
    return Response(data, status=200)


# =========================================================
# 로봇 알림: 시간은 트리거용, text는 '내용(title)'만 + TTS정규화
# =========================================================
@csrf_exempt
def robot_alerts(request):
    patient_id = request.GET.get("senior_id") or request.GET.get("patient_id")
    if not patient_id:
        return JsonResponse({"alerts": []}, json_dumps_params={"ensure_ascii": False}, content_type=CT)

    try:
        patient_id = int(patient_id)
    except (TypeError, ValueError):
        return JsonResponse({"alerts": []}, json_dumps_params={"ensure_ascii": False}, content_type=CT)

    now = timezone.now()
    start = now - timedelta(minutes=30)
    end = now + timedelta(minutes=1)

    qs = Schedule.objects.filter(
        patient_id=patient_id,
        is_done=False,
        notified_at__isnull=True,
        time__gte=start,
        time__lte=end,
    ).order_by("time")

    alerts = []
    for s in qs:
        raw_title = (s.title or "").strip()
        tts_title = normalize_text_for_tts(raw_title)
        alerts.append({"id": s.id, "text": tts_title})

        s.notified_at = timezone.now()
        s.is_done = True
        s.save(update_fields=["notified_at", "is_done"])

    return JsonResponse({"alerts": alerts}, json_dumps_params={"ensure_ascii": False}, content_type=CT)


# =========================================================
# 텍스트 -> TTS
# =========================================================
@api_view(["POST"])
def text_to_tts(request):
    text = (request.data.get("text") or "").strip()
    if not text:
        return Response({"error": "text가 필요합니다."}, status=400)

    text = normalize_text_for_tts(text)
    print(f"[API] TTS 요청: text='{text[:50]}...' len={len(text)}")

    try:
        import time
        t0 = time.time()
        audio_bytes = synthesize_speech(text)
        elapsed = time.time() - t0
        print(f"[API] TTS 생성 성공: bytes={len(audio_bytes)} elapsed={elapsed:.2f}s")
        
        if len(audio_bytes) < 100:
            print(f"[경고] TTS 결과가 매우 작습니다! bytes={len(audio_bytes)}")
    except Exception as e:
        print(f"[API] TTS 생성 실패: {e}")
        import traceback
        traceback.print_exc()
        return Response({"error": "TTS 생성 실패"}, status=500)

    voice_dir = Path(settings.MEDIA_ROOT) / "voice"
    voice_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{uuid.uuid4().hex}.wav"
    tts_path = voice_dir / filename
    with open(tts_path, "wb") as f:
        f.write(audio_bytes)

    rel_path = tts_path.relative_to(settings.MEDIA_ROOT)
    audio_url = settings.MEDIA_URL + str(rel_path).replace("\\", "/")
    print(f"[API] TTS 파일 저장: {tts_path} → {audio_url}")
    return Response({"audio_url": audio_url}, status=200)


# =========================================================
# ✅ 날짜/일정 질문 API: /api/ask/
# =========================================================
@csrf_exempt
def ask_view(request):
    if request.method != "POST":
        return JsonResponse(
            {"message": "POST만 지원합니다."},
            status=405,
            json_dumps_params={"ensure_ascii": False},
            content_type=CT,
        )

    try:
        body = json.loads(request.body.decode("utf-8")) if request.body else {}
    except json.JSONDecodeError:
        return JsonResponse(
            {"message": "JSON 형식이 올바르지 않습니다."},
            status=400,
            json_dumps_params={"ensure_ascii": False},
            content_type=CT,
        )

    raw_pid = body.get("senior_id") or body.get("patient_id") or "1"
    try:
        patient_id = int(raw_pid)
    except (TypeError, ValueError):
        patient_id = 1

    q = (body.get("text") or "").strip()
    res = _handle_ask_logic(patient_id, q)

    if res:
        return JsonResponse(res, json_dumps_params={"ensure_ascii": False}, content_type=CT)

    return JsonResponse(
        {"intent": "unknown", "answer": "오늘/내일 일정 또는 날짜를 물어봐 주세요."},
        json_dumps_params={"ensure_ascii": False},
        content_type=CT,
    )





@api_view(["GET"])
def caregiver_recent_utterances(request):
    """
    최근 대화 요약(원문X) 조회 API
    GET /api/caregiver/utterances/recent/?senior_id=1&limit=20
    """
    senior_id = request.query_params.get("senior_id")
    limit = request.query_params.get("limit", "20")

    if not senior_id:
        return Response({"error": "senior_id가 필요합니다."}, status=400)

    try:
        patient_id = int(senior_id)
    except ValueError:
        return Response({"error": "senior_id는 정수여야 합니다."}, status=400)

    try:
        limit_i = int(limit)
    except ValueError:
        limit_i = 20
    limit_i = max(1, min(limit_i, 50))  # 1~50 제한

    qs = (
        UtteranceSummary.objects
        .filter(patient_id=patient_id)
        .order_by("-created_at")[:limit_i]
    )

    items = []
    for u in qs:
        items.append({
            "id": u.id,
            "patient_id": u.patient_id,
            "created_at": timezone.localtime(u.created_at).isoformat(),
            "emotion_label": u.emotion_label,
            "user_summary": u.user_summary,
            "risk_level": getattr(u, "risk_level", 0),
            "needs_alert": getattr(u, "needs_alert", False),
            "alert_reason": getattr(u, "alert_reason", "") or "",
        })

    return Response({"senior_id": str(patient_id), "count": len(items), "items": items}, status=200)




def talk_page(request):
    return render(request, "talk.html")
