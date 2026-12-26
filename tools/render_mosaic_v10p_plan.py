#!/usr/bin/env python3
"""Render deterministic views and locks for MOSAIC-V10P-PRODGRADE-20261226; --check is read-only."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SSOT_DIR = ROOT / "docs/ssot/mosaic-v1.0p-prodgrade-20261226"


def canonical_topology_sha256(dag: dict) -> str:
    payload = {
        "node_ids": [n["id"] for n in dag["nodes"]],
        "edges": [
            {
                "id": n["id"],
                "required_inputs": n["required_inputs"],
                "decision_dependencies": n["decision_dependencies"],
                "depends_on": n["depends_on"],
            }
            for n in dag["nodes"]
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def esc(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def bullets(items: list[object]) -> str:
    return "\n".join(f"- {item}" for item in items)


def render_node(node: dict) -> str:
    lines: list[str] = [
        f"# {node['id']} — {node['title']}",
        "",
        f"**목표:** {node['objective']}",
        "",
        f"**계획 상태:** `{node['execution_state']}` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.",
        "",
        f"**원천:** `DAG.json`의 `{node['id']}`. 이 문서는 `tools/render_mosaic_v10p_plan.py`로 자동 생성된 뷰다. "
        f"**실행 기록 경로:** `{node['record_directory']}/`.",
        "",
        "## 선행 입력과 의존성",
        "",
        bullets(node["inputs"]),
        "",
        "| producer | port | 진입 조건 |",
        "|---|---|---|",
    ]
    if node["required_inputs"]:
        for req in node["required_inputs"]:
            lines.append(f"| {req['node']} | `{req['port']}` | {esc(req['admission'])} |")
    else:
        lines.append("| 없음 | 없음 | 루트 기준 입력에서 시작 |")
    dec = ", ".join(node["decision_dependencies"]) or "없음"
    lines += [
        "",
        f"**판정만 합류하는 노드(`decision_dependencies`):** {dec}.",
        "",
        "## 출력 계약",
        "",
        "| port | 의미 |",
        "|---|---|",
    ]
    for out in node["outputs"]:
        lines.append(f"| `{out['port']}` | {esc(out['description'])} |")

    for heading, key in [
        ("가정·적용 범위", "assumptions"),
        ("범위 밖 목표", "non_goals"),
        ("현재 소스 접점", "source_paths"),
        ("신규 파일 위치 — proposed", "proposed_paths"),
        ("인터페이스·계산식 — proposed", "interfaces"),
    ]:
        lines += ["", f"## {heading}", "", bullets(node[key])]

    lines += [
        "",
        "## 수용 기준",
        "",
        "| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |",
        "|---|---|---|",
    ]
    for acc in node["acceptance"]:
        lines.append(f"| {acc['id']} | {esc(acc['criterion'])} | {esc(acc['method'])} |")

    lines += [
        "",
        "## 실패·복구",
        "",
        "| 분류 | 조건 | 반환/수정 |",
        "|---|---|---|",
    ]
    for fm in node["failure_modes"]:
        lines.append(f"| `{esc(fm['class'])}` | {esc(fm['condition'])} | {esc(fm['response'])} |")

    lines += [
        "",
        f"**Fallback:** {node['fallback']}",
        "",
        "## 유한 자원·종료 규약",
        "",
        "```json",
        json.dumps(node["resource_limits"], ensure_ascii=False, indent=2),
        "```",
        "",
    ]
    for k, v in node["completion_contract"].items():
        lines.append(f"- `{k}`: {v}")

    for heading, key in [
        ("이론 R1–R5 스케치", "theory_sketch"),
        ("코딩 C1–C5 스케치", "coding_sketch"),
    ]:
        lines += [
            "",
            f"## {heading}",
            "",
            "각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`에 기록한다.",
            "",
        ]
        for step in node[key]:
            lines.append(f"- [ ] **{step['id']}.** {step['action']} 산출: `{step['artifact']}`")

    lines += ["", "## 실행·검증 명령", ""]
    for cmd in node["verification_commands"]:
        lines += [
            f"단계: `{cmd['phase']}`. 기대 판정: {cmd['expected']}",
            "",
            "```bash",
            cmd["command"],
            "```",
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


def render_mermaid(nodes: list[dict]) -> str:
    lines = ["flowchart TD"]
    for node in nodes:
        short_id = node["id"].split("-")[1]
        lines.append(f'  {short_id}["{node["id"]} {node["short_label"]}"]')
    for node in nodes:
        dst = node["id"].split("-")[1]
        required_producers = sorted({req["node"] for req in node["required_inputs"]})
        for src in required_producers:
            lines.append(f"  {src.split('-')[1]} --> {dst}")
        for src in node["decision_dependencies"]:
            lines.append(f"  {src.split('-')[1]} -.-> {dst}")
    return "\n".join(lines) + "\n"


def render_plan(dag: dict, mmd: str, node_bodies: list[str]) -> str:
    nodes = dag["nodes"]
    header = [
        "# MOSAIC-ODE v1.0p 프로덕션 품질 업그레이드 계획 (`PRODGRADE_PLAN_KO`)",
        "",
        f"**Plan ID:** `{dag['plan_id']}` · **버전:** `{dag['plan_version']}` · **동결 부모 계획:** `{', '.join(dag['parent_frozen_plans'])}` (`{dag['parent_closeout_commit']}` `SCOPED_RC`).",
        "",
        f"**LLM 실행 정책:** `{dag['llm_execution_policy']}` — 모든 구현·리서치·독립 C9 리뷰는 Gemini(`Model=\"inherit\"`) 단독으로 수행하며 Bonsai 27B 및 모든 로컬 LLM(`127.0.0.1`)을 배제한다.",
        "",
        "## 전역 불변식",
        "",
        f"- 고정 **{dag['node_limit']}개 노드**(`M10P-N01`–`M10P-N06`), 각 이론 R5 + 코딩 C5 = **총 60개 유한 스케치**; 최초 계획 스냅샷은 모두 `NOT_RUN`.",
        "- 동결된 v1.0(`HOLD`) 및 v1.0r(`SCOPED_RC`) 원장 해시는 일체 변경하지 않는다(`tests/test_v10_closeout.py`, `tests/test_v10r_closeout.py`).",
        "- 모든 스텝 수락 권한은 `FP64` 원 방정식 잔차·독립 오차·제약조건 게이트에 귀속된다.",
        "- 모든 수치 `.cu` 커널은 `--fmad=false`로 컴파일하며 `libmosaic_cuda_fast.so`/`libmosaic_nvrtc_fast.so`는 zero-`libtorch`를 유지한다.",
        "",
        "## 고정 6-노드 DAG",
        "",
        "```mermaid",
        mmd.rstrip(),
        "```",
        "",
        "## 노드 요약표",
        "",
        "| ID | 목표 | 선행 노드 | 출력 포트 | 계획 상태 |",
        "|---|---|---|---|---|",
    ]
    for node in nodes:
        deps = ", ".join(node["depends_on"]) or "없음"
        ports = ", ".join(f"`{o['port']}`" for o in node["outputs"])
        header.append(
            f"| [{node['id']}]({node['node_contract_file']}) | {esc(node['title'])} | {deps} | {ports} | `{node['execution_state']}` |"
        )

    embedded_parts: list[str] = []
    for body in node_bodies:
        shifted = [
            ("#" + line if idx == 0 or line.startswith("## ") else line)
            for idx, line in enumerate(body.splitlines())
        ]
        embedded_parts.append("\n".join(shifted))

    return "\n".join(header) + "\n\n---\n\n" + "\n\n---\n\n".join(embedded_parts) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Read-only drift check")
    args = parser.parse_args()

    dag = json.loads((SSOT_DIR / "DAG.json").read_text(encoding="utf-8"))
    nodes = dag["nodes"]

    pending_files: dict[Path, str] = {}

    topo_lock = {
        "plan_id": dag["plan_id"],
        "node_ids": [n["id"] for n in nodes],
        "node_limit": dag["node_limit"],
        "sha256": canonical_topology_sha256(dag),
        "scope": "Topology and edge lock; exact SSOT payload files are bound by PLAN_MANIFEST.json",
        "new_nodes_permitted": False,
    }
    pending_files[SSOT_DIR / "TOPOLOGY_LOCK.json"] = json.dumps(topo_lock, ensure_ascii=False, indent=2) + "\n"

    mmd = render_mermaid(nodes)
    pending_files[SSOT_DIR / "DAG.mmd"] = mmd

    node_bodies: list[str] = []
    for node in nodes:
        body = render_node(node)
        node_bodies.append(body)
        pending_files[SSOT_DIR / node["node_contract_file"]] = body

    pending_files[SSOT_DIR / "PRODGRADE_PLAN_KO.md"] = render_plan(dag, mmd, node_bodies)

    manifest_entries: dict[str, str] = {}
    all_paths = set(pending_files.keys())
    for existing in SSOT_DIR.rglob("*"):
        if existing.is_file() and existing.name != "PLAN_MANIFEST.json":
            all_paths.add(existing)
    for file_path in sorted(all_paths, key=lambda p: str(p.relative_to(SSOT_DIR))):
        rel = str(file_path.relative_to(SSOT_DIR))
        content_bytes = (
            pending_files[file_path].encode("utf-8")
            if file_path in pending_files
            else file_path.read_bytes()
        )
        manifest_entries[rel] = hashlib.sha256(content_bytes).hexdigest()

    manifest = {
        "schema_version": "1.0.0",
        "plan_id": dag["plan_id"],
        "plan_version": dag["plan_version"],
        "topology_sha256": topo_lock["sha256"],
        "file_count": len(manifest_entries),
        "files_sha256": manifest_entries,
    }
    pending_files[SSOT_DIR / "PLAN_MANIFEST.json"] = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"

    changed: list[str] = []
    for path, content in sorted(pending_files.items(), key=lambda kv: str(kv[0])):
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            changed.append(str(path.relative_to(ROOT)))
            if not args.check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")

    print(
        json.dumps(
            {"mode": "check" if args.check else "render", "mismatched_or_updated": changed},
            ensure_ascii=False,
        )
    )
    if args.check and changed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
