from django.db import models

class Conversation(models.Model):
    text = models.TextField()                  # 어르신 발화
    negative = models.FloatField(default=0.0)  # 부정 비율
    depression = models.FloatField(default=0.0)
    anxiety = models.FloatField(default=0.0)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.created_at} | {self.text[:20]}"
