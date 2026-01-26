from datetime import date

def get_today():
    # 서버 기준 날짜 (운영에서는 timezone을 명확히 Asia/Seoul로 맞추는 것을 권장)
    return date.today()

def render_relative_date(event_date, today=None):
    today = today or get_today()
    diff = (event_date - today).days

    if diff == 0:
        return "오늘"
    elif diff == 1:
        return "내일"
    elif diff == -1:
        return "어제"
    else:
        return event_date.strftime("%m월 %d일")
