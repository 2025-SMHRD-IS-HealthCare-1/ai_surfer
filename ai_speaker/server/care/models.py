from django.db import models
from django.contrib.auth.models import User  # 보호자 계정(장고 기본 User 사용)
from django.utils import timezone


class Patient(models.Model):
    """어르신(환자) 정보"""
    name = models.CharField(max_length=50)
    birth_date = models.DateField(null=True, blank=True)

    caregiver = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='patients'
    )

    def __str__(self):
        return self.name


class DailySummary(models.Model):
    """하루 단위 대화 요약 및 통계 (원문은 저장하지 않음)"""
    patient = models.ForeignKey(Patient, on_delete=models.CASCADE)
    date = models.DateField()

    summary_text = models.TextField(blank=True, default="")

    total_utterances = models.IntegerField(default=0)
    negative_ratio = models.FloatField(default=0.0)
    max_risk_level = models.IntegerField(default=0)
    has_risky_event = models.BooleanField(default=False)

    class Meta:
        unique_together = ('patient', 'date')

    def __str__(self):
        return f"{self.patient} - {self.date}"


class RiskEvent(models.Model):
    """위험 감정/발화를 감지했을 때 기록 (원문 대신 짧은 설명만 저장)"""
    patient = models.ForeignKey(Patient, on_delete=models.CASCADE)
    occurred_at = models.DateTimeField(auto_now_add=True)

    risk_level = models.IntegerField(default=1)
    short_reason = models.CharField(max_length=255)
    is_read = models.BooleanField(default=False)

    def __str__(self):
        return f"{self.patient} - L{self.risk_level} - {self.occurred_at}"


class UtteranceSummary(models.Model):
    """
    (b) 요구사항 핵심 테이블:
    - 원문(user_text) 저장 금지
    - 어르신 발화만 비식별 1문장 요약(user_summary)으로 저장
    - 감정/위험/알림을 같이 저장해서 대시보드에서 '왜 카운트됐는지' 추적
    """
    patient = models.ForeignKey(
        Patient,
        on_delete=models.CASCADE,
        related_name="utterance_summaries",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    emotion_label = models.CharField(max_length=32, default="neutral")
    user_summary = models.CharField(max_length=220)

    risk_level = models.IntegerField(default=0)
    needs_alert = models.BooleanField(default=False)
    alert_reason = models.CharField(max_length=220, blank=True, default="")

    class Meta:
        indexes = [
            models.Index(fields=["patient", "created_at"]),
            models.Index(fields=["patient", "needs_alert"]),
            models.Index(fields=["patient", "risk_level"]),
        ]
        ordering = ["-created_at"]

    def __str__(self):
        return f"[{self.patient_id}] {self.created_at:%Y-%m-%d %H:%M} {self.emotion_label} {self.user_summary[:20]}"


class Schedule(models.Model):
    """약 복용/병원 방문 등 어르신 일정"""

    TYPE_CHOICES = (
        ("MEDICINE", "약 복용"),
        ("HOSPITAL", "병원 방문"),
        ("OTHER", "기타"),
    )

    REPEAT_CHOICES = (
        ("NONE", "반복 없음"),
        ("DAILY", "매일"),
        ("WEEKLY", "매주"),
    )

    patient = models.ForeignKey("care.Patient", on_delete=models.CASCADE)

    title = models.CharField(max_length=100)
    type = models.CharField(max_length=20, choices=TYPE_CHOICES, default="OTHER")

    time = models.DateTimeField()

    is_done = models.BooleanField(default=False)
    notified_at = models.DateTimeField(null=True, blank=True)

    repeat = models.CharField(max_length=10, choices=REPEAT_CHOICES, default="NONE")
    repeat_until = models.DateField(null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.patient} - {self.title} - {self.time}"


class PatientMemory(models.Model):
    """
    원문이 아닌 '비식별 요약 메모리'만 저장.
    """
    patient = models.ForeignKey(
        Patient,
        on_delete=models.CASCADE,
        related_name="memories"
    )
    key = models.CharField(max_length=50)
    value = models.CharField(max_length=255)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ("patient", "key")
        ordering = ["-updated_at"]

    def __str__(self):
        return f"{self.patient_id} - {self.key}"


class PatientFactMemory(models.Model):
    """
    RAG용 '사실 기억' 전용 테이블 (전체 대화 저장 X).
    """

    FACT_TYPE_CHOICES = (
        ("family", "가족/관계"),
        ("plan", "계획/약속"),
        ("schedule", "일정(대화에서 나온)"),
        ("preference", "선호(사실형)"),
        ("other", "기타"),
    )

    patient = models.ForeignKey(
        Patient,
        on_delete=models.CASCADE,
        related_name="fact_memories"
    )

    fact_type = models.CharField(max_length=20, choices=FACT_TYPE_CHOICES, default="other")
    subject = models.CharField(max_length=50)
    value = models.CharField(max_length=255)
    note = models.CharField(max_length=120, blank=True, default="")

    expires_at = models.DateTimeField(null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(fields=["patient", "fact_type"]),
            models.Index(fields=["patient", "subject"]),
            models.Index(fields=["patient", "updated_at"]),
        ]
        ordering = ["-updated_at"]

    def is_expired(self) -> bool:
        return bool(self.expires_at and timezone.now() >= self.expires_at)

    def __str__(self):
        return f"{self.patient_id} - {self.fact_type}:{self.subject}={self.value}"


class TimeBlockSummary(models.Model):
    BLOCK_CHOICES = (
        ("NIGHT", "야간"),
        ("DAWN", "새벽"),
        ("MORNING", "오전"),
        ("AFTERNOON", "오후"),
    )

    patient = models.ForeignKey("care.Patient", on_delete=models.CASCADE)
    date = models.DateField()
    block = models.CharField(max_length=20, choices=BLOCK_CHOICES)

    summary_text = models.TextField(blank=True, default="")

    total_utterances = models.IntegerField(default=0)
    negative_ratio = models.FloatField(default=0.0)
    max_risk_level = models.IntegerField(default=0)
    has_risky_event = models.BooleanField(default=False)

    class Meta:
        unique_together = ("patient", "date", "block")

    def __str__(self):
        return f"{self.patient_id} {self.date} {self.block}"


class Event(models.Model):
    EVENT_TYPES = [
        ("hospital", "병원"),
        ("travel", "여행"),
        ("family", "가족"),
        ("etc", "기타"),
    ]

    senior_id = models.IntegerField()
    event_type = models.CharField(max_length=20, choices=EVENT_TYPES)
    title = models.CharField(max_length=100)
    event_date = models.DateField()
    event_time = models.TimeField(null=True, blank=True)
    location = models.CharField(max_length=100, null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.title} ({self.event_date})"
