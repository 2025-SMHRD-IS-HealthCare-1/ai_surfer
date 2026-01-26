import os
import django

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "backend.settings")
django.setup()

from api.models import User
from api.langchain_service import chat_with_elder


def main():
    # 테스트용 사용자 가져오기 또는 생성
    user = User.objects.first()
    if user is None:
        user = User.objects.create(user_name="테스트어르신")

    print("[USER] 오늘은 몸이 안 좋네요.")
    reply1 = chat_with_elder(user, "오늘은 몸이 안 좋네요.")
    print("[AI]  ", reply1)

    print("\n[USER] 어제도 잠을 잘 못 잤어요.")
    reply2 = chat_with_elder(user, "어제도 잠을 잘 못 잤어요.")
    print("[AI]  ", reply2)

    print("\n[USER] 그래도 얘기하니까 조금 나아지는 것 같아요.")
    reply3 = chat_with_elder(user, "그래도 얘기하니까 조금 나아지는 것 같아요.")
    print("[AI]  ", reply3)


if __name__ == "__main__":
    main()
