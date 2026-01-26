# api/urls.py
from django.urls import path
from . import views

urlpatterns = [
    # (구) 폐기된 conversation 엔드포인트 (있어도 무방)
    path("conversation/", views.conversation),

    # 보호자 웹 페이지/인증
    path("caregiver/dashboard/", views.caregiver_dashboard_page, name="caregiver_dashboard"),
    path("caregiver/login/", views.caregiver_login, name="caregiver_login"),
    path("caregiver/signup/", views.caregiver_signup, name="caregiver_signup"),
    path("caregiver/logout/", views.caregiver_logout, name="caregiver_logout"),

    # 보호자 대시보드에서 실제 호출하는 API
    path("caregiver/summary/today/", views.caregiver_summary_today, name="caregiver_summary_today"),
    path("caregiver/summary/date/", views.caregiver_summary_by_date, name="caregiver_summary_by_date"),

    # 최근 발화 요약 조회(원문 없음)
    path("caregiver/utterances/recent/", views.caregiver_recent_utterances, name="caregiver_recent_utterances"),

    # 일정 CRUD (대시보드에서 실제 사용)
    path("schedule/", views.schedule_view),

    # 오늘/내일/가까운 일정 말하기
    path("ask/", views.ask_view),

    # 음성 대화/로봇 기능
    path("voice-chat/", views.voice_chat, name="voice_chat"),
    path("caregiver/state/", views.caregiver_state, name="caregiver_state"),
    path("robot/alerts/", views.robot_alerts, name="robot_alerts"),
    path("tts/", views.text_to_tts, name="text_to_tts"),

    # ✅ 휴대폰 말벗 UI 페이지
    path("talk/", views.talk_page, name="talk_page"),
]
