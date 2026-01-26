# api/models.py
import uuid
from django.db import models

def generate_uuid():
    return str(uuid.uuid4())


class User(models.Model):
    user_id = models.CharField(
        max_length=36,
        primary_key=True,
        default=generate_uuid,
        editable=False,
    )
    user_name = models.CharField(max_length=50)
    birth_year = models.IntegerField(null=True, blank=True)
    gender = models.CharField(max_length=1, null=True, blank=True)  # 'M','F','U'
    address = models.CharField(max_length=200, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    user_status = models.CharField(max_length=20, default="ACTIVE")

    class Meta:
        db_table = "tb_user"


class RobotDevice(models.Model):
    robot_id = models.CharField(
        max_length=36,
        primary_key=True,
        default=generate_uuid,
        editable=False,
    )
    user = models.ForeignKey(User, on_delete=models.CASCADE, db_column="user_id")
    model_name = models.CharField(max_length=50)
    serial_no = models.CharField(max_length=50, unique=True)
    last_seen = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "tb_robot_device"


class ConversationSession(models.Model):
    session_id = models.CharField(
        max_length=36,
        primary_key=True,
        default=generate_uuid,
        editable=False,
    )
    user = models.ForeignKey(User, on_delete=models.CASCADE, db_column="user_id")
    robot = models.ForeignKey(
        RobotDevice, on_delete=models.SET_NULL, null=True, blank=True, db_column="robot_id"
    )
    started_at = models.DateTimeField(auto_now_add=True)
    ended_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        db_table = "tb_conversation_session"


class ConversationMessage(models.Model):
    message_id = models.BigAutoField(primary_key=True)
    session = models.ForeignKey(
        ConversationSession,
        on_delete=models.CASCADE,
        db_column="session_id",
        related_name="messages",
    )
    speaker = models.CharField(max_length=20)  # 'USER' or 'ROBOT'
    stt_text = models.TextField(null=True, blank=True)       # 사용자 발화
    response_text = models.TextField(null=True, blank=True)  # 로봇 응답
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "tb_conversation_message"


class EmotionEvent(models.Model):
    emo_event_id = models.CharField(
        max_length=36,
        primary_key=True,
        default=generate_uuid,
        editable=False,
    )
    user = models.ForeignKey(User, on_delete=models.CASCADE, db_column="user_id")
    label = models.CharField(max_length=10)  # lonely / depressed / tired ...
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "tb_emotion_event"


class DailyReport(models.Model):
    report_id = models.CharField(
        max_length=36,
        primary_key=True,
        default=generate_uuid,
        editable=False,
    )
    user = models.ForeignKey(User, on_delete=models.CASCADE, db_column="user_id")
    report_date = models.DateField()
    emotion_score = models.DecimalField(max_digits=5, decimal_places=2, null=True, blank=True)
    summary_text = models.TextField(null=True, blank=True)
    stats_json = models.JSONField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "tb_daily_report"
        unique_together = ("user", "report_date")


# backend/api/models.py
from django.utils import timezone

# 위쪽에 User, RobotDevice, ConversationSession, ConversationMessage, EmotionEvent 등 이미 있다고 가정


class DailyEmotionSummary(models.Model):
    """
    어르신 1명 기준, 하루 동안의 감정 통계/요약을 저장.
    """

    # ★ 필드 이름이 반드시 'user' 여야 합니다 (ForeignKey to User)
    user = models.ForeignKey("User", on_delete=models.CASCADE, related_name="daily_emotion_summaries")
    date = models.DateField(default=timezone.localdate)

    total_count = models.IntegerField(default=0)
    happy_count = models.IntegerField(default=0)
    sad_count = models.IntegerField(default=0)
    angry_count = models.IntegerField(default=0)
    worried_count = models.IntegerField(default=0)
    lonely_count = models.IntegerField(default=0)
    tired_count = models.IntegerField(default=0)
    pain_count = models.IntegerField(default=0)
    surprised_count = models.IntegerField(default=0)
    neutral_count = models.IntegerField(default=0)

    risk_level = models.IntegerField(default=0)  # 0=정상, 1=주의, 2=위험
    summary_text = models.TextField(null=True, blank=True)

    class Meta:
        unique_together = ("user", "date")

    def __str__(self):
        return f"DailyEmotionSummary(user={self.user_id}, date={self.date})"


