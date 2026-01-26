from django.contrib import admin
from .models import Patient, DailySummary, RiskEvent, Schedule


@admin.register(Patient)
class PatientAdmin(admin.ModelAdmin):
    list_display = ('id', 'name', 'birth_date', 'caregiver')
    search_fields = ('name',)


@admin.register(DailySummary)
class DailySummaryAdmin(admin.ModelAdmin):
    list_display = ('id', 'patient', 'date', 'total_utterances',
                    'negative_ratio', 'max_risk_level', 'has_risky_event')
    list_filter = ('date', 'has_risky_event')


@admin.register(RiskEvent)
class RiskEventAdmin(admin.ModelAdmin):
    list_display = ('id', 'patient', 'risk_level', 'short_reason',
                    'occurred_at', 'is_read')
    list_filter = ('risk_level', 'is_read')


@admin.register(Schedule)
class ScheduleAdmin(admin.ModelAdmin):
    list_display = ("id", "patient", "title", "type", "time", "is_done", "notified_at")
    list_filter = ("type", "is_done")
    search_fields = ("title", "patient__name")

    # ✅ 입력 폼에서 아예 숨김
    exclude = ("notified_at",)

    # ✅ 혹시 다른 화면에서라도 보이게 되면 수정은 못 하게
    readonly_fields = ("notified_at",)