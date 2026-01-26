# backend/api/admin.py

from django.contrib import admin
from .models import EmotionEvent, DailyEmotionSummary


@admin.register(EmotionEvent)
class EmotionEventAdmin(admin.ModelAdmin):
    """
    문장 단위 감정 이벤트 로그
    - 문장 내용은 저장하지 않고, user + label + 시각만 관리
    """
    list_display = ("pk", "user", "label", "created_at")
    list_filter = ("label", "created_at")
    search_fields = ("user__user_name",)


@admin.register(DailyEmotionSummary)
class DailyEmotionSummaryAdmin(admin.ModelAdmin):
    """
    하루 감정 통계/위험도 요약
    """
    list_display = (
        "pk",
        "user",
        "date",
        "total_count",
        "happy_count",
        "sad_count",
        "angry_count",
        "worried_count",
        "lonely_count",
        "tired_count",
        "pain_count",
        "neutral_count",
        "risk_level",
    )
    list_filter = ("date", "risk_level")
    search_fields = ("user__user_name",)
