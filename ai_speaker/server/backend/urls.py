# backend/backend/urls.py

from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path("admin/", admin.site.urls),

    # API 엔드포인트
    path("api/", include("api.urls")),

    # 보호자/관리자 웹 화면은 caregiver 앱의 urls 에서 관리
    path("caregiver/", include("caregiver.urls")),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
