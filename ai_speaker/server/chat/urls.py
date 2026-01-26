from django.urls import path
from .views import conversation_api, test_view

urlpatterns = [
    path("conversation/", conversation_api),
    path("test/", test_view),
]
