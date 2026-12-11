FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# 의존성 먼저 설치하여 도커 레이어 캐시 활용
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 애플리케이션 소스만 명시적으로 복사 (.env 등 민감 파일 이미지 포함 방지)
COPY prim_algorithm.py main.py ./

EXPOSE 8080

# Cloud Run 주입 PORT 환경 변수를 사용해 0.0.0.0 바인딩
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}"]
