"""
네비게이션 도로망 프림(Prim) MST 탐색 시각화 FastAPI 백엔드 서버 (Cloud Run 배포용).

- 같은 디렉터리의 `prim_algorithm.py` 모듈을 명시적으로 import해 핵심 MST 연산을 위임합니다.
- Pydantic v2 모델로 정점·간선·시작 거점 입력값을 엄격하게 검증합니다.
- Google Apps Script(GAS) 웹앱 출처 CORS와 `/health` 헬스체크 엔드포인트를 제공합니다.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator

# 같은 폴더의 프림 알고리즘 모듈 명시적 임포트
from prim_algorithm import generate_navigation_road_network, run_prim_mst


# ==============================================================================
# Pydantic 입력/출력 스키마 정의 및 유효성 검증
# ==============================================================================


class VertexInput(BaseModel):
    """네비게이션 거점(교차로/지점) 노드 입력 모델."""

    id: str = Field(..., min_length=1, max_length=24, description="거점 고유 ID (예: V0)")
    label: Optional[str] = Field(default=None, max_length=40, description="거점 표시 이름 (예: 중앙 교차로)")
    zone: Optional[str] = Field(default=None, max_length=40, description="권역 구분 라벨")
    x: Optional[float] = Field(default=None, description="SVG X 좌표 (생략 시 자동 배치)")
    y: Optional[float] = Field(default=None, description="SVG Y 좌표 (생략 시 자동 배치)")

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("거점 ID는 비어 있을 수 없습니다.")
        return cleaned


class EdgeInput(BaseModel):
    """두 거점을 잇는 무방향 도로 간선 입력 모델."""

    u: str = Field(..., min_length=1, max_length=24, description="출발 거점 ID")
    v: str = Field(..., min_length=1, max_length=24, description="도착 거점 ID")
    weight: float = Field(..., gt=0, le=100000, description="도로 연결 비용 (거리/시간, 양수)")

    @field_validator("u", "v")
    @classmethod
    def strip_endpoint(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("간선의 양 끝 거점 ID는 비어 있을 수 없습니다.")
        return cleaned

    @model_validator(mode="after")
    def validate_no_self_loop(self) -> "EdgeInput":
        if self.u == self.v:
            raise ValueError(f"자기 자신으로 연결되는 도로 간선({self.u}-{self.v})은 허용되지 않습니다.")
        return self


class PrimRunRequest(BaseModel):
    """프림 알고리즘 탐색 실행 요청 모델."""

    vertices: List[VertexInput] = Field(..., min_length=2, max_length=30, description="거점 목록 (2~30개)")
    edges: List[EdgeInput] = Field(..., min_length=1, max_length=200, description="도로 간선 목록")
    start_vertex: str = Field(..., min_length=1, max_length=24, description="탐색 출발 거점 ID")

    @field_validator("start_vertex")
    @classmethod
    def strip_start(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("출발 거점 ID를 입력해야 합니다.")
        return cleaned

    @model_validator(mode="after")
    def validate_graph_integrity(self) -> "PrimRunRequest":
        # 1) 정점 ID 중복 여부 검사
        seen_ids = set()
        for vertex in self.vertices:
            if vertex.id in seen_ids:
                raise ValueError(f"중복된 거점 ID가 존재합니다: {vertex.id}")
            seen_ids.add(vertex.id)

        # 2) 출발 거점이 정점 목록에 존재하는지 검사
        if self.start_vertex not in seen_ids:
            raise ValueError(f"출발 거점 '{self.start_vertex}'이(가) 거점 목록에 존재하지 않습니다.")

        # 3) 모든 간선의 끝점이 정점 목록에 존재하는지 검사
        for edge in self.edges:
            if edge.u not in seen_ids or edge.v not in seen_ids:
                raise ValueError(
                    f"간선 ({edge.u}-{edge.v})에 거점 목록에 없는 정점이 포함되어 있습니다."
                )

        return self


class GenerateNetworkRequest(BaseModel):
    """도로망 생성 요청 모델 (사용자가 '도로망 생성' 버튼 클릭 시 호출)."""

    node_count: int = Field(default=6, ge=4, le=10, description="생성할 거점 수 (4~10)")
    seed: Optional[int] = Field(default=None, description="재현용 난수 시드 (선택)")


# ==============================================================================
# 유틸리티: 좌표가 없는 사용자 입력 거점의 자동 레이아웃 좌표 계산
# ==============================================================================


def _ensure_vertex_coordinates(vertices: List[VertexInput]) -> List[Dict[str, Any]]:
    """
    사용자가 수동 입력한 거점에 SVG 좌표(x, y)가 없는 경우,
    TopoPrim 3-Tier(960x310) 캔버스에 보기 좋게 자동 좌표를 부여합니다.
    """
    count = len(vertices)
    col_x = [165, 480, 795]
    zone_names = ["ZONE 01 · ACCESS", "ZONE 02 · CORE", "ZONE 03 · HUB"]
    normalized: List[Dict[str, Any]] = []

    col_buckets: Dict[int, List[int]] = {0: [], 1: [], 2: []}
    per_col = max(1, math.ceil(count / 3))
    for idx in range(count):
        col = min(2, idx // per_col)
        col_buckets[col].append(idx)

    for idx, v in enumerate(vertices):
        col = min(2, idx // per_col)
        bucket = col_buckets[col]
        row_pos = bucket.index(idx)
        y_step = 240.0 / (len(bucket) + 1)
        auto_x = float(col_x[col])
        auto_y = round(35.0 + y_step * (row_pos + 1), 1)

        normalized.append(
            {
                "id": v.id,
                "label": v.label.strip() if v.label and v.label.strip() else f"거점 {v.id}",
                "zone": v.zone.strip() if v.zone and v.zone.strip() else zone_names[col],
                "x": v.x if v.x is not None else auto_x,
                "y": v.y if v.y is not None else auto_y,
            }
        )
    return normalized


# ==============================================================================
# FastAPI 애플리케이션 및 CORS 설정
# ==============================================================================

app = FastAPI(
    title="TopoPrim Navigation MST API",
    description="프림(Prim) 알고리즘 기반 네비게이션 도로망 최소 신장 트리 탐색 및 단계별 히스토그램 API",
    version="1.0.0",
)

# Google Apps Script 웹앱 및 로컬 개발 환경 CORS 허용
ALLOWED_ORIGINS = [
    "https://script.google.com",
    "https://script.googleusercontent.com",
    "http://localhost:3000",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"https://.*\.googleusercontent\.com",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ==============================================================================
# API 엔드포인트
# ==============================================================================


@app.get("/")
def root_status() -> Dict[str, Any]:
    """루트 상태 확인 엔드포인트 (Cloud Run 스모크 테스트용)."""
    return {
        "status": "ok",
        "service": "prim-navigation-mst",
        "message": "TopoPrim FastAPI 서버가 정상 작동 중입니다.",
    }


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """GAS 웹앱 초기 연결 확인 및 수동 연결하기 버튼용 헬스체크 엔드포인트."""
    return {
        "status": "ok",
        "connected": True,
        "service": "prim-navigation-mst",
        "gemini_key_loaded": bool(os.getenv("GEMINI_API_KEY")),
    }


@app.post("/api/prim/run")
def execute_prim_endpoint(payload: PrimRunRequest) -> Dict[str, Any]:
    """
    사용자가 입력한 거점·도로 간선·출발 거점으로 프림(Prim) 알고리즘을 수행하고
    단계별 스냅샷, Key 히스토그램, 실행 시간 및 시간 복잡도 메타데이터를 반환합니다.
    """
    try:
        vertices = _ensure_vertex_coordinates(payload.vertices)
        edges = [{"u": e.u, "v": e.v, "weight": round(float(e.weight), 3)} for e in payload.edges]
        return run_prim_mst(
            vertices=vertices,
            edges=edges,
            start_vertex=payload.start_vertex,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"프림 알고리즘 실행 중 오류 발생: {exc}") from exc


@app.post("/api/prim/generate")
def generate_and_run_endpoint(payload: GenerateNetworkRequest) -> Dict[str, Any]:
    """
    사용자가 UI에서 '도로망 생성' 버튼을 눌렀을 때 연결된 네비게이션 도로망을 생성하고,
    즉시 프림 알고리즘 탐색 결과(스냅샷 + 히스토그램 + 메타데이터)까지 함께 반환합니다.
    """
    try:
        generated = generate_navigation_road_network(
            node_count=payload.node_count,
            seed=payload.seed,
        )
        return run_prim_mst(
            vertices=generated["vertices"],
            edges=generated["edges"],
            start_vertex=generated["start_vertex"],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"도로망 생성 중 오류 발생: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    # Cloud Run 표준 환경 변수 PORT(기본값 8080) 바인딩
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
