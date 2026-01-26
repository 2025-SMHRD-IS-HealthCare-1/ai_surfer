from rest_framework.decorators import api_view
from rest_framework.response import Response
from django.http import HttpResponse

@api_view(["GET", "POST"])
def conversation_api(request):
    print("✅ conversation_api 진입")

    if request.method == "GET":
        return Response({"status": "GET OK"})

    text = request.data.get("text", "")
    print("📩 받은 텍스트:", text)

    return Response({
        "status": "POST OK",
        "received_text": text
    })

def test_view(request):
    return HttpResponse("OK")
