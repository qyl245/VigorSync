"""人工验收脚本：验证 Session 产物清单与文件的同步逻辑。

覆盖场景：
1. finalize 后登记 live 产物（存在 -> ready，缺失 -> missing）
2. 对账器：文件补齐后自愈为 ready
3. 对账器：文件删除后标记 missing，恢复后回到 ready
4. delete_media 将 manifest 标记为 tombstoned
5. 删除 session 后目录、清单、待删队列全部清空
6. 文件被占用时删除失败 -> pending_deletions 入队 -> 释放后自动重试成功
7. 孤儿目录默认只检测、不删除

用法（core-api 需已启动）：
    python scripts/manual_check.py
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import time
import uuid
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_URL = os.getenv("VIGORYSYNC_CORE_URL", "http://127.0.0.1:8011").rstrip("/")
DB_PATH = Path(
    os.getenv("VIGORYSYNC_CORE_DB", ROOT / "webdata" / "core" / "core.db")
)
SESSION_ROOT = Path(
    os.getenv("VIGORYSYNC_SESSION_ROOT", ROOT / "webdata" / "sessions")
)
PAIRING_CODE = os.getenv("VIGORYSYNC_PAIRING_CODE", "482913")
INTERNAL_TOKEN = os.getenv("VIGORYSYNC_LIVE_INTERNAL_TOKEN", "")

results: list[tuple[str, bool, str]] = []
created_sessions: list[str] = []
orphan_dirs: list[Path] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    suffix = f"  ({detail})" if detail else ""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{suffix}")


def http(
    method: str,
    path: str,
    body: dict | None = None,
    *,
    token: str | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    merged = {"Content-Type": "application/json"}
    if token:
        merged["Authorization"] = f"Bearer {token}"
    if INTERNAL_TOKEN:
        merged["X-Internal-Token"] = INTERNAL_TOKEN
    merged.update(headers or {})
    request = urllib.request.Request(
        CORE_URL + path,
        data=data,
        headers=merged,
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            payload = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            payload = {"raw": raw.decode(errors="replace")}
        return exc.code, payload


def db_connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def set_status(session_id: str, status: str) -> None:
    for attempt in range(10):
        try:
            with db_connect() as connection:
                connection.execute(
                    "UPDATE sessions SET status = ? WHERE session_id = ?",
                    (status, session_id),
                )
                connection.commit()
            return
        except sqlite3.OperationalError:
            if attempt == 9:
                raise
            time.sleep(0.3)


def manifest(session_id: str) -> dict[str, dict]:
    with db_connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM session_artifacts
            WHERE session_id = ?
            """,
            (session_id,),
        ).fetchall()
    return {row["artifact_id"]: dict(row) for row in rows}


def pending_count() -> int:
    with db_connect() as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS count FROM pending_deletions"
        ).fetchone()
    return int(row["count"])


def reconcile() -> dict:
    status, payload = http("POST", "/dev/v1/maintenance/reconcile")
    if status != 200:
        raise RuntimeError(f"reconcile failed: {status} {payload}")
    return payload


def claim_token() -> str:
    status, payload = http(
        "POST",
        "/api/v1/pairing/claim",
        {
            "pairing_code": PAIRING_CODE,
            "device_name": "manual-check",
            "platform": "windows",
        },
    )
    if status != 200:
        raise RuntimeError(f"pairing failed: {status} {payload}")
    return payload["token"]


def create_session(token: str) -> str:
    status, payload = http(
        "POST",
        "/api/v1/sessions",
        {
            "exercise": "squat",
            "view": "front",
            "target_reps": 5,
            "notes": "manual-check",
        },
        token=token,
        headers={"Idempotency-Key": f"manual-{uuid.uuid4()}"},
    )
    if status != 200:
        raise RuntimeError(f"create session failed: {status} {payload}")
    return payload["session_id"]


def prepare_files(session_id: str) -> dict[str, str]:
    base = SESSION_ROOT / session_id
    (base / "input").mkdir(parents=True, exist_ok=True)
    (base / "live").mkdir(parents=True, exist_ok=True)
    video = base / "input" / "source.mp4"
    video.write_bytes(b"\x00" * 4096)
    landmarks = base / "input" / "landmarks.jsonl"
    landmarks.write_text(
        json.dumps({"t": 0, "score": 0.9}) + "\n",
        encoding="utf-8",
    )
    summary = base / "live" / "summary.json"
    summary.write_text(
        json.dumps({"reps": 3, "duration_s": 4.0}),
        encoding="utf-8",
    )
    # events 故意不创建，用于验证 missing
    events = base / "live" / "events.jsonl"
    return {
        "video_path": str(video),
        "landmarks_path": str(landmarks),
        "events_path": str(events),
        "summary_path": str(summary),
    }


def run(token: str) -> int:
    # --- 场景 1：finalize 登记产物 ---
    session_id = create_session(token)
    created_sessions.append(session_id)
    artifacts = prepare_files(session_id)
    set_status(session_id, "stopping")
    status, payload = http(
        "POST",
        f"/api/v1/internal/sessions/{session_id}/finalize",
        {"artifacts": artifacts, "summary": {"reps": 3, "duration_s": 4.0}},
    )
    check("finalize 被接受", status == 200, f"status={status} {payload}")
    time.sleep(0.5)

    items = manifest(session_id)
    check(
        "登记 4 项 live 产物",
        set(items) >= {"video", "landmarks", "events", "summary"},
        f"实际={sorted(items)}",
    )
    check(
        "存在的视频为 ready",
        items.get("video", {}).get("state") == "ready",
        f"state={items.get('video', {}).get('state')}",
    )
    check(
        "缺失的事件为 missing",
        items.get("events", {}).get("state") == "missing",
        f"state={items.get('events', {}).get('state')}",
    )

    # --- 场景 2：补齐文件后自愈 ---
    Path(artifacts["events_path"]).write_text(
        json.dumps({"t": 100, "rep": 1}) + "\n",
        encoding="utf-8",
    )
    reconcile()
    items = manifest(session_id)
    check(
        "补齐文件后自愈为 ready",
        items.get("events", {}).get("state") == "ready",
        f"state={items.get('events', {}).get('state')}",
    )

    # --- 场景 3：文件丢失 / 恢复 ---
    video = Path(artifacts["video_path"])
    backup = video.with_suffix(".mp4.bak")
    video.rename(backup)
    reconcile()
    items = manifest(session_id)
    check(
        "文件丢失后标记 missing",
        items.get("video", {}).get("state") == "missing",
        f"state={items.get('video', {}).get('state')}",
    )
    backup.rename(video)
    reconcile()
    items = manifest(session_id)
    check(
        "文件恢复后回到 ready",
        items.get("video", {}).get("state") == "ready",
        f"state={items.get('video', {}).get('state')}",
    )

    # --- 场景 4：delete_media 更新 manifest ---
    status, payload = http(
        "DELETE",
        f"/api/v1/sessions/{session_id}/media",
        token=token,
    )
    items = manifest(session_id)
    check(
        "delete_media 后视频为 tombstoned",
        status == 200
        and items.get("video", {}).get("state") == "tombstoned"
        and not video.exists(),
        f"status={status} state={items.get('video', {}).get('state')}",
    )

    # --- 场景 5：删除 session 全链路清理 ---
    set_status(session_id, "completed")
    status, payload = http(
        "DELETE",
        f"/api/v1/sessions/{session_id}",
        token=token,
    )
    time.sleep(0.5)
    check("删除 session 成功", status == 200, f"status={status} {payload}")
    check(
        "session 目录已移除",
        not (SESSION_ROOT / session_id).exists(),
    )
    check("manifest 已清空", manifest(session_id) == {})
    check("待删队列为空", pending_count() == 0, f"pending={pending_count()}")
    created_sessions.remove(session_id)

    # --- 场景 6：文件占用导致删除失败，释放后重试 ---
    retry_id = create_session(token)
    created_sessions.append(retry_id)
    retry_dir = SESSION_ROOT / retry_id
    (retry_dir / "input").mkdir(parents=True, exist_ok=True)
    retry_video = retry_dir / "input" / "source.mp4"
    retry_video.write_bytes(b"\x00" * 4096)
    set_status(retry_id, "completed")
    handle = retry_video.open("rb")
    try:
        status, payload = http(
            "DELETE",
            f"/api/v1/sessions/{retry_id}",
            token=token,
        )
    finally:
        handle.close()
    check("文件被占用时删除仍返回成功", status == 200, f"status={status}")
    check("目录暂时保留", retry_dir.exists())
    check("失败项进入待删队列", pending_count() >= 1, f"pending={pending_count()}")
    time.sleep(2.2)
    reconcile()
    check(
        "释放后自动重试清空",
        not retry_dir.exists() and pending_count() == 0,
        f"exists={retry_dir.exists()} pending={pending_count()}",
    )
    created_sessions.remove(retry_id)

    # --- 场景 7：孤儿目录默认保留 ---
    orphan = SESSION_ROOT / f"s_manual_orphan_{uuid.uuid4().hex[:8]}"
    orphan.mkdir(parents=True, exist_ok=True)
    stale = time.time() - 3600
    os.utime(orphan, (stale, stale))
    orphan_dirs.append(orphan)
    before = pending_count()
    stats = reconcile()
    check("孤儿目录默认不删除", orphan.exists())
    check(
        "孤儿目录未入待删队列",
        pending_count() == before,
        f"pending={pending_count()}",
    )
    check(
        "对账统计能识别孤儿目录",
        stats["stats"].get("orphan_sessions", 0) >= 1,
        f"stats={stats['stats']}",
    )

    return 0 if all(ok for _, ok, _ in results) else 1


def cleanup(token: str | None) -> None:
    for session_id in list(created_sessions):
        try:
            set_status(session_id, "completed")
            http(
                "DELETE",
                f"/api/v1/sessions/{session_id}",
                token=token,
            )
        except Exception:
            pass
    for path in orphan_dirs:
        shutil.rmtree(path, ignore_errors=True)


def main() -> int:
    if not DB_PATH.is_file():
        print(f"找不到数据库：{DB_PATH}")
        return 2
    if not SESSION_ROOT.is_dir():
        print(f"找不到 session 目录：{SESSION_ROOT}")
        return 2
    token: str | None = None
    try:
        token = claim_token()
        run(token)
    except Exception as exc:  # noqa: BLE001
        check("脚本执行", False, repr(exc))
    finally:
        cleanup(token)
        passed = sum(1 for _, ok, _ in results if ok)
        print()
        print(f"结果：{passed}/{len(results)} 通过")
        if passed != len(results):
            print("失败项：")
            for name, ok, detail in results:
                if not ok:
                    print(f"  - {name} {detail}")
    return 0 if results and all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
