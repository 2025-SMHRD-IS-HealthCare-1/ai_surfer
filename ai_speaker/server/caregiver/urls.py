# backend/caregiver/urls.py

from django.urls import path
from api import views as api_views

urlpatterns = [
    # 보호자 로그인/회원가입/로그아웃
    path("login/", api_views.caregiver_login, name="caregiver_login"),
    path("signup/", api_views.caregiver_signup, name="caregiver_signup"),
    path("logout/", api_views.caregiver_logout, name="caregiver_logout"),

    # 보호자/관리자 공통 대시보드 (한 명의 어르신 화면)
    path("dashboard/", api_views.caregiver_dashboard_page, name="caregiver_dashboard"),

    # ★ 관리자용: 전체 어르신 목록 화면
    path(
        "admin/patients/",
        api_views.caregiver_admin_patient_list,
        name="caregiver_admin_patient_list",
    ),
]
