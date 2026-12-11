"""
프림(Prim) 알고리즘 핵심 연산 및 단계별 스냅샷 생성 모듈.

주요 거점(교차로·지점)과 가중치 도로 간선으로 구성된 무방향 그래프에서
최소 신장 트리(MST)를 탐색하며, 각 단계(Step)별 상태 스냅샷,
히스토그램용 Key 배열, 실제 실행 시간 및 시간 복잡도 메타데이터를 생성합니다.
"""

from __future__ import annotations

import heapq
import math
import random
import time
from typing import Any, Dict, List, Optional, Set, Tuple


def _compute_complexity_metrics(
    v_count: int,
    e_count: int,
    operations: int,
    heap_ops: int,
    relax_ops: int,
) -> Dict[str, Any]:
    """
    현재 단계까지의 누적 연산 횟수를 기반으로 O(E log V) 및 O(V^2) 이론적 상한 대비
    진행률과 복잡도 메타데이터를 계산합니다.
    """
    # log2(V)는 V >= 2에서 양수, 0 나눗셈 방지를 위해 최소값 1.0 적용
    log2_v = math.log2(v_count) if v_count > 1 else 1.0
    e_log_v_bound = max(1.0, round(e_count * log2_v, 2))
    v_squared_bound = max(1, v_count * v_count)

    # 이론적 기준치 대비 누적 연산 비율 (시각화 진행 바용, 0~100% 범위로 보정)
    e_log_v_ratio = round((operations / e_log_v_bound) * 100.0, 1)
    v_squared_ratio = round((operations / v_squared_bound) * 100.0, 1)

    return {
        "v_count": v_count,
        "e_count": e_count,
        "formula_heap": "O(E log V)",
        "formula_matrix": "O(V^2)",
        "o_e_log_v_bound": e_log_v_bound,
        "o_v_squared_bound": v_squared_bound,
        "o_e_log_v_progress_pct": min(100.0, e_log_v_ratio),
        "o_v_squared_progress_pct": min(100.0, v_squared_ratio),
        "o_e_log_v_ratio": e_log_v_ratio,
        "o_v_squared_ratio": v_squared_ratio,
        "operations": operations,
        "heap_ops": heap_ops,
        "relax_ops": relax_ops,
    }


def _build_key_histogram(
    vertex_ids: List[str],
    vertex_labels: Dict[str, str],
    key_map: Dict[str, float],
    parent_map: Dict[str, Optional[str]],
    visited_set: Set[str],
    newly_selected: Optional[str],
    updated_vertices: Set[str],
) -> List[Dict[str, Any]]:
    """
    프론트엔드 막대 히스토그램 시각화를 위해 각 정점의 현재 최소 연결 비용(key)과
    상태(미방문 / 후보 / 선택됨 / MST 포함)를 정규화된 배열로 구성합니다.
    """
    histogram: List[Dict[str, Any]] = []
    for vid in vertex_ids:
        raw_key = key_map[vid]
        is_inf = math.isinf(raw_key)

        if vid == newly_selected:
            status = "선택됨"
            status_code = "selected"
        elif vid in visited_set:
            status = "MST 포함"
            status_code = "mst"
        elif not is_inf:
            status = "후보"
            status_code = "candidate"
        else:
            status = "미방문"
            status_code = "unvisited"

        histogram.append(
            {
                "vertex": vid,
                "label": vertex_labels.get(vid, vid),
                "key": None if is_inf else round(raw_key, 3),
                "is_infinite": is_inf,
                "parent": parent_map[vid],
                "status": status,
                "status_code": status_code,
                "in_mst": vid in visited_set,
                "updated": vid in updated_vertices,
            }
        )
    return histogram


def _collect_candidate_edges(
    edges: List[Dict[str, Any]],
    visited_set: Set[str],
    mst_edge_keys: Set[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    """
    현재 MST에 포함된 정점 집합(visited)과 미방문 정점 집합 사이를 연결하는
    컷(Cut) 후보 간선 목록을 추출합니다.
    """
    candidates: List[Dict[str, Any]] = []
    for edge in edges:
        u, v, w = edge["u"], edge["v"], edge["weight"]
        edge_key = (min(u, v), max(u, v))
        if edge_key in mst_edge_keys:
            continue
        # 한쪽 끝점은 MST 내부, 다른 쪽 끝점은 MST 외부인 간선만 후보로 분류
        if (u in visited_set) ^ (v in visited_set):
            candidates.append({"u": u, "v": v, "weight": w})
    return candidates


def run_prim_mst(
    vertices: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    start_vertex: str,
) -> Dict[str, Any]:
    """
    우선순위 큐(최소 힙) 기반 프림(Prim) 알고리즘을 수행하고,
    각 단계별 상태 스냅샷과 메타데이터를 반환합니다.

    Args:
        vertices: 거점 정보 리스트 (각 항목은 id, label, x, y 등을 포함)
        edges: 무방향 가중치 도로 간선 리스트 (u, v, weight)
        start_vertex: 탐색을 시작할 출발 거점 ID

    Returns:
        스냅샷 배열(snapshots), 최종 MST 요약(summary), 그래프 메타데이터를 포함한 딕셔너리
    """
    total_start_ns = time.perf_counter_ns()

    vertex_ids: List[str] = [v["id"] for v in vertices]
    vertex_labels: Dict[str, str] = {v["id"]: v.get("label", v["id"]) for v in vertices}
    v_count = len(vertex_ids)
    e_count = len(edges)

    # 인접 리스트 구성 (동일 정점 쌍에 중복 간선이 있다면 더 작은 가중치를 우선 사용)
    adjacency: Dict[str, List[Tuple[str, float]]] = {vid: [] for vid in vertex_ids}
    for edge in edges:
        u = edge["u"]
        v = edge["v"]
        w = float(edge["weight"])
        adjacency[u].append((v, w))
        adjacency[v].append((u, w))

    # 알고리즘 상태 테이블 초기화
    key_map: Dict[str, float] = {vid: math.inf for vid in vertex_ids}
    parent_map: Dict[str, Optional[str]] = {vid: None for vid in vertex_ids}
    visited_set: Set[str] = set()
    visited_order: List[str] = []
    mst_edges: List[Dict[str, Any]] = []
    mst_edge_keys: Set[Tuple[str, str]] = set()
    total_cost: float = 0.0

    # 누적 연산 카운터 (비교·힙 연산·완화 연산 추적)
    operations = 0
    heap_ops = 0
    relax_ops = 0

    snapshots: List[Dict[str, Any]] = []
    cumulative_elapsed_ms = 0.0

    # ------------------------------------------------------------------
    # Step 0: 초기 상태 (출발 거점의 key만 0으로 설정, 아직 MST 편입 전)
    # ------------------------------------------------------------------
    step_start_ns = time.perf_counter_ns()
    key_map[start_vertex] = 0.0
    # 최소 힙 원소: (가중치, 정점 ID)
    min_heap: List[Tuple[float, str]] = [(0.0, start_vertex)]
    operations += 1
    heap_ops += 1
    step0_elapsed_ms = round((time.perf_counter_ns() - step_start_ns) / 1_000_000.0, 4)
    cumulative_elapsed_ms = round(cumulative_elapsed_ms + step0_elapsed_ms, 4)

    snapshots.append(
        {
            "step": 0,
            "action": "init",
            "description": (
                f"초기화: 출발 거점 {start_vertex}({vertex_labels[start_vertex]})의 "
                f"최소 연결 비용(Key)을 0으로 설정하고 탐색을 준비합니다."
            ),
            "selected_vertex": None,
            "selected_edge": None,
            "visited": list(visited_order),
            "key": {vid: (None if math.isinf(key_map[vid]) else round(key_map[vid], 3)) for vid in vertex_ids},
            "key_histogram": _build_key_histogram(
                vertex_ids, vertex_labels, key_map, parent_map, visited_set, None, {start_vertex}
            ),
            "parent": dict(parent_map),
            "total_cost": round(total_cost, 3),
            "mst_edges": list(mst_edges),
            "candidate_edges": [],
            "updated_vertices": [start_vertex],
            "elapsed_ms": step0_elapsed_ms,
            "cumulative_elapsed_ms": cumulative_elapsed_ms,
            "operations": operations,
            "complexity": _compute_complexity_metrics(v_count, e_count, operations, heap_ops, relax_ops),
        }
    )

    # ------------------------------------------------------------------
    # Step 1 ~ V: 최소 힙에서 미방문 최소 비용 거점을 탐욕적으로 선택해 MST 확장
    # ------------------------------------------------------------------
    step_index = 0
    while min_heap and len(visited_set) < v_count:
        step_start_ns = time.perf_counter_ns()

        # 이미 방문한 정점의 구버전 힙 항목은 건너뜀
        current_weight, current_vertex = heapq.heappop(min_heap)
        operations += 1
        heap_ops += 1
        if current_vertex in visited_set:
            continue

        step_index += 1
        visited_set.add(current_vertex)
        visited_order.append(current_vertex)

        # 출발 정점이 아니면 직전 연결 거점(parent)과의 간선을 MST에 확정
        selected_edge: Optional[Dict[str, Any]] = None
        parent_v = parent_map[current_vertex]
        if parent_v is not None:
            selected_edge = {
                "u": parent_v,
                "v": current_vertex,
                "weight": round(current_weight, 3),
            }
            mst_edges.append(selected_edge)
            mst_edge_keys.add((min(parent_v, current_vertex), max(parent_v, current_vertex)))
            total_cost += current_weight

        # 방금 편입된 정점과 인접한 미방문 거점들의 최소 연결 비용(Key) 완화(Relaxation)
        updated_vertices: Set[str] = set()
        for neighbor, weight in adjacency[current_vertex]:
            operations += 1  # 인접 간선 검사 연산
            if neighbor in visited_set:
                continue
            relax_ops += 1
            if weight < key_map[neighbor]:
                key_map[neighbor] = weight
                parent_map[neighbor] = current_vertex
                heapq.heappush(min_heap, (weight, neighbor))
                operations += 1
                heap_ops += 1
                updated_vertices.add(neighbor)

        step_elapsed_ms = round((time.perf_counter_ns() - step_start_ns) / 1_000_000.0, 4)
        cumulative_elapsed_ms = round(cumulative_elapsed_ms + step_elapsed_ms, 4)

        candidate_edges = _collect_candidate_edges(edges, visited_set, mst_edge_keys)

        # 단계별 한글 설명 문구 생성
        if selected_edge is None:
            updated_text = ", ".join(sorted(updated_vertices)) if updated_vertices else "없음"
            description = (
                f"Step {step_index}: 출발 거점 {current_vertex}({vertex_labels[current_vertex]})를 "
                f"MST에 편입하고 인접 거점 Key를 갱신했습니다. (갱신: {updated_text})"
            )
        else:
            updated_text = ", ".join(sorted(updated_vertices)) if updated_vertices else "없음"
            description = (
                f"Step {step_index}: 최소 비용 도로 {selected_edge['u']} → {selected_edge['v']} "
                f"(비용 {selected_edge['weight']}) 확정 · 누적 비용 {round(total_cost, 3)} "
                f"(Key 갱신: {updated_text})"
            )

        snapshots.append(
            {
                "step": step_index,
                "action": "expand_mst",
                "description": description,
                "selected_vertex": current_vertex,
                "selected_edge": selected_edge,
                "visited": list(visited_order),
                "key": {vid: (None if math.isinf(key_map[vid]) else round(key_map[vid], 3)) for vid in vertex_ids},
                "key_histogram": _build_key_histogram(
                    vertex_ids,
                    vertex_labels,
                    key_map,
                    parent_map,
                    visited_set,
                    current_vertex,
                    updated_vertices,
                ),
                "parent": dict(parent_map),
                "total_cost": round(total_cost, 3),
                "mst_edges": list(mst_edges),
                "candidate_edges": candidate_edges,
                "updated_vertices": sorted(updated_vertices),
                "elapsed_ms": step_elapsed_ms,
                "cumulative_elapsed_ms": cumulative_elapsed_ms,
                "operations": operations,
                "complexity": _compute_complexity_metrics(v_count, e_count, operations, heap_ops, relax_ops),
            }
        )

    total_elapsed_ms = round((time.perf_counter_ns() - total_start_ns) / 1_000_000.0, 4)
    is_connected = len(visited_set) == v_count
    unreachable_vertices = [vid for vid in vertex_ids if vid not in visited_set]

    return {
        "status": "ok",
        "graph": {
            "vertices": vertices,
            "edges": edges,
            "start_vertex": start_vertex,
        },
        "snapshots": snapshots,
        "summary": {
            "is_connected": is_connected,
            "unreachable_vertices": unreachable_vertices,
            "total_steps": len(snapshots) - 1,
            "visited_count": len(visited_set),
            "vertex_count": v_count,
            "edge_count": e_count,
            "mst_edge_count": len(mst_edges),
            "expected_mst_edge_count": max(0, v_count - 1),
            "total_cost": round(total_cost, 3),
            "mst_edges": mst_edges,
            "total_elapsed_ms": total_elapsed_ms,
            "total_operations": operations,
            "complexity": _compute_complexity_metrics(v_count, e_count, operations, heap_ops, relax_ops),
        },
    }


def generate_navigation_road_network(
    node_count: int = 6,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    사용자가 '도로망 생성' 버튼을 명시적으로 눌렀을 때 호출되는
    연결된 네비게이션 거점 도로망 생성 함수입니다.

    모든 거점이 반드시 하나의 연결 성분을 이루도록 스패닝 백본을 먼저 생성한 뒤,
    추가 교차로 간선을 무작위 가중치(1~15분/km)로 부여합니다.
    """
    rng = random.Random(seed)
    clamped_count = max(4, min(10, node_count))

    hub_names = [
        "중앙 교차로",
        "북부 IC",
        "시청 로터리",
        "강변 분기점",
        "테크노 허브",
        "물류 터미널",
        "남부 나들목",
        "공항 진입로",
        "역세권 광장",
        "동부 톨게이트",
    ]
    zone_tags = [
        "ZONE 01 · ACCESS",
        "ZONE 01 · ACCESS",
        "ZONE 02 · CORE",
        "ZONE 02 · CORE",
        "ZONE 03 · HUB",
        "ZONE 03 · HUB",
        "ZONE 02 · CORE",
        "ZONE 03 · HUB",
        "ZONE 01 · ACCESS",
        "ZONE 03 · HUB",
    ]

    # 3열(ZONE 01~03) 그리드 기반 SVG 좌표(960x310 뷰박스) 배치로 가독성 확보
    col_x = [165, 480, 795]
    vertices: List[Dict[str, Any]] = []
    for idx in range(clamped_count):
        col = min(2, idx // max(1, math.ceil(clamped_count / 3)))
        rows_in_col = [i for i in range(clamped_count) if min(2, i // max(1, math.ceil(clamped_count / 3))) == col]
        row_pos = rows_in_col.index(idx)
        row_total = len(rows_in_col)
        y_step = 240 / (row_total + 1)
        y_coord = round(35 + y_step * (row_pos + 1))

        vertices.append(
            {
                "id": f"V{idx}",
                "label": hub_names[idx % len(hub_names)],
                "zone": zone_tags[idx % len(zone_tags)],
                "x": col_x[col],
                "y": y_coord,
            }
        )

    edge_map: Dict[Tuple[str, str], int] = {}

    # 1) 연결성 보장을 위한 무작위 스패닝 트리 백본 간선 추가
    for idx in range(1, clamped_count):
        prev_idx = rng.randint(max(0, idx - 2), idx - 1)
        u, v = f"V{prev_idx}", f"V{idx}"
        key = (min(u, v), max(u, v))
        edge_map[key] = rng.randint(1, 12)

    # 2) 네비게이션 우회 경로 비교를 위한 추가 간선(약 V + 3개 수준) 생성
    target_edges = min(clamped_count * (clamped_count - 1) // 2, clamped_count + max(3, clamped_count // 2))
    attempts = 0
    while len(edge_map) < target_edges and attempts < 100:
        attempts += 1
        i = rng.randint(0, clamped_count - 1)
        j = rng.randint(0, clamped_count - 1)
        if i == j or abs(i - j) > 3:
            continue
        u, v = f"V{min(i, j)}", f"V{max(i, j)}"
        if (u, v) not in edge_map:
            edge_map[(u, v)] = rng.randint(2, 15)

    edges = [
        {"u": u, "v": v, "weight": w}
        for (u, v), w in sorted(edge_map.items())
    ]

    return {
        "vertices": vertices,
        "edges": edges,
        "start_vertex": "V0",
    }


if __name__ == "__main__":
    # 모듈 단독 실행 시에만 동작하는 간단한 검증 코드 (import 시 자동 실행 방지)
    sample = generate_navigation_road_network(node_count=6, seed=42)
    result = run_prim_mst(sample["vertices"], sample["edges"], sample["start_vertex"])
    print("총 단계:", result["summary"]["total_steps"], "총 비용:", result["summary"]["total_cost"])
