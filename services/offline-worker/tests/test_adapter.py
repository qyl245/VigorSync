from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from vigorsync_offline import app as adapter


class OfflineWorkerAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.old_session_root = adapter._SESSION_ROOT
        self.old_jobs_dir = adapter.vls_config.JOBS_DIR
        self.old_uploads_dir = adapter.vls_config.UPLOADS_DIR
        self.old_db_path = adapter.vls_config.DB_PATH
        self.old_enqueue = adapter.vls_manager.enqueue

        adapter._SESSION_ROOT = self.root / "sessions"
        adapter.vls_config.JOBS_DIR = self.root / "jobs"
        adapter.vls_config.UPLOADS_DIR = self.root / "uploads"
        adapter.vls_config.DB_PATH = self.root / "app.db"
        adapter._SESSION_ROOT.mkdir()
        adapter.vls_config.JOBS_DIR.mkdir()
        adapter.vls_config.UPLOADS_DIR.mkdir()
        adapter.vls_db.init_db()
        adapter.vls_manager.enqueue = lambda _: None
        self.client = TestClient(adapter.app)

    def tearDown(self) -> None:
        self.client.close()
        adapter._SESSION_ROOT = self.old_session_root
        adapter.vls_config.JOBS_DIR = self.old_jobs_dir
        adapter.vls_config.UPLOADS_DIR = self.old_uploads_dir
        adapter.vls_config.DB_PATH = self.old_db_path
        adapter.vls_manager.enqueue = self.old_enqueue
        self.temp.cleanup()

    def payload(
        self,
        source: Path,
        realtime_events: Path | None = None,
    ) -> dict[str, str]:
        payload = {
            "job_id": "job_0123456789abcdef",
            "session_id": "s_0123456789abcdef01234567",
            "source_path": str(source),
            "exercise": "pushup",
            "view": "side_right",
            "rotation": "none",
        }
        if realtime_events is not None:
            payload["realtime_events_path"] = str(realtime_events)
        return payload

    def test_environment_path_treats_blank_value_as_unset(self) -> None:
        default = self.root / "default"
        with patch.dict(
            adapter.os.environ,
            {"VIGORYSYNC_TEST_ROOT": "   "},
            clear=False,
        ):
            resolved = adapter._environment_path(
                "VIGORYSYNC_TEST_ROOT",
                default,
            )
        self.assertEqual(default.resolve(), resolved)

    def test_environment_path_uses_configured_value(self) -> None:
        configured = self.root / "configured"
        with patch.dict(
            adapter.os.environ,
            {"VIGORYSYNC_TEST_ROOT": str(configured)},
            clear=False,
        ):
            resolved = adapter._environment_path(
                "VIGORYSYNC_TEST_ROOT",
                self.root / "default",
            )
        self.assertEqual(configured.resolve(), resolved)

    def test_internal_enqueue_is_authenticated_and_idempotent(self) -> None:
        session_dir = adapter._SESSION_ROOT / "s_0123456789abcdef01234567"
        (session_dir / "input").mkdir(parents=True)
        source = session_dir / "input" / "source.mp4"
        source.write_bytes(b"video")
        events = session_dir / "live" / "events.jsonl"
        events.parent.mkdir()
        events.write_text(
            '{"type":"form.alert","t_ms":1200,"payload":'
            '{"code":"pushup_hip_sag","severity":"high",'
            '"message":"收紧核心"}}\n',
            encoding="utf-8",
        )
        headers = {"X-Internal-Token": adapter._OFFLINE_TOKEN}

        denied = self.client.post(
            "/internal/v1/jobs",
            json=self.payload(source),
        )
        self.assertEqual(401, denied.status_code)

        first = self.client.post(
            "/internal/v1/jobs",
            headers=headers,
            json=self.payload(source, events),
        )
        second = self.client.post(
            "/internal/v1/jobs",
            headers=headers,
            json=self.payload(source, events),
        )
        self.assertEqual(202, first.status_code, first.text)
        self.assertEqual(first.json(), second.json())
        self.assertTrue(
            (adapter.vls_config.JOBS_DIR / "job_0123456789abcdef" / "input").is_dir()
        )
        self.assertEqual(
            events.read_bytes(),
            (
                adapter.vls_config.JOBS_DIR
                / "job_0123456789abcdef"
                / "input"
                / "realtime-events.jsonl"
            ).read_bytes(),
        )

    def test_source_must_stay_inside_session_root(self) -> None:
        outside = self.root / "outside.mp4"
        outside.write_bytes(b"video")
        response = self.client.post(
            "/internal/v1/jobs",
            headers={"X-Internal-Token": adapter._OFFLINE_TOKEN},
            json=self.payload(outside),
        )
        self.assertEqual(400, response.status_code)

    def test_realtime_events_must_stay_inside_session(self) -> None:
        session_dir = adapter._SESSION_ROOT / "s_0123456789abcdef01234567"
        (session_dir / "input").mkdir(parents=True)
        source = session_dir / "input" / "source.mp4"
        source.write_bytes(b"video")
        outside = self.root / "outside-events.jsonl"
        outside.write_text("{}\n", encoding="utf-8")
        response = self.client.post(
            "/internal/v1/jobs",
            headers={"X-Internal-Token": adapter._OFFLINE_TOKEN},
            json=self.payload(source, outside),
        )
        self.assertEqual(400, response.status_code)
        self.assertEqual(
            "realtime_events_outside_session",
            response.json()["detail"],
        )

    def _plank_payload(
        self,
        landmarks: Path,
        summary: Path,
    ) -> dict[str, object]:
        return {
            "job_id": "job_plank_0123456789abcdef",
            "session_id": "s_0123456789abcdef01234567",
            "landmarks_path": str(landmarks),
            "summary_path": str(summary),
            "target_seconds": 60,
            "view": "side_left",
        }

    def _plank_session_files(self) -> tuple[Path, Path]:
        session_dir = adapter._SESSION_ROOT / "s_0123456789abcdef01234567"
        (session_dir / "input").mkdir(parents=True)
        (session_dir / "live").mkdir()
        landmarks = session_dir / "input" / "landmarks.jsonl"
        landmarks.write_text("{}\n", encoding="utf-8")
        summary = session_dir / "live" / "summary.json"
        summary.write_text(
            '{"exercise": "plank", "view": "side_left", "duration_s": 30.0}',
            encoding="utf-8",
        )
        return landmarks, summary

    def test_plank_job_is_authenticated_and_produces_result(self) -> None:
        landmarks, summary = self._plank_session_files()
        payload = self._plank_payload(landmarks, summary)
        headers = {"X-Internal-Token": adapter._OFFLINE_TOKEN}

        denied = self.client.post("/internal/v1/plank-jobs", json=payload)
        self.assertEqual(401, denied.status_code)

        first = self.client.post(
            "/internal/v1/plank-jobs",
            headers=headers,
            json=payload,
        )
        self.assertEqual(202, first.status_code, first.text)
        self.assertTrue(first.json()["job_id"].startswith("job_plank_"))
        second = self.client.post(
            "/internal/v1/plank-jobs",
            headers=headers,
            json=payload,
        )
        self.assertEqual(202, second.status_code, second.text)

        job_id = str(payload["job_id"])
        status = self.client.get(
            f"/internal/v1/plank-jobs/{job_id}",
            headers=headers,
        ).json()
        for _ in range(100):
            if status["status"] in {"succeeded", "failed"}:
                break
            time.sleep(0.05)
            status = self.client.get(
                f"/internal/v1/plank-jobs/{job_id}",
                headers=headers,
            ).json()
        self.assertIn(status["status"], {"succeeded", "failed"}, status)
        if status["status"] == "succeeded":
            result = self.client.get(
                f"/internal/v1/plank-jobs/{job_id}/result",
                headers=headers,
            )
            self.assertEqual(200, result.status_code, result.text)
            self.assertEqual(0, result.json()["sample"]["rep_count"])

    def test_plank_job_requires_prefix(self) -> None:
        landmarks, summary = self._plank_session_files()
        payload = self._plank_payload(landmarks, summary)
        payload["job_id"] = "job_0123456789abcdef"
        response = self.client.post(
            "/internal/v1/plank-jobs",
            headers={"X-Internal-Token": adapter._OFFLINE_TOKEN},
            json=payload,
        )
        self.assertEqual(400, response.status_code)
        self.assertEqual(
            "invalid_plank_job_id",
            response.json()["detail"],
        )


if __name__ == "__main__":
    unittest.main()
