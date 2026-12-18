"""뷰어 저장 흐름 테스트 (Streamlit AppTest): AI 처리는 저장하지 않고, '결과 저장'이 전처리 + AI를 한 번에 저장한다.

실제 Firebase 대신 메모리 DB, 실제 저장소 대신 임시 폴더를 쓰고, AI 모델은 가짜 결과로 바꿔서 빠르게 돈다.
실행 (프로젝트 루트에서): uv run python -m unittest tests.test_viewer_save
"""

import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import streamlit as st
from streamlit.testing.v1 import AppTest

from service_modules import ai_processing, db, dicom_store, reading
from service_modules.dicom_store import STATUS_ERROR
from service_modules.session import Session
from tests.dicom_samples import SERIES, SOP, STUDY, make_dicom
from tests.fake_firestore import FakeDB, run_in_transaction

VIEWER = str(Path(__file__).resolve().parent.parent / "views" / "viewer.py")
RAD = types.SimpleNamespace(uid="rad1", email="rad1@test", get_role="radiographer")
DOC = types.SimpleNamespace(uid="docA", email="docA@test", get_role="doctor")
FAKE_CTR = {"ctr": 0.52, "heart_width": 26, "thorax_width": 50,
            "heart_line": [10, 30, 35, 30], "thorax_line": [5, 40, 54, 40]}


def fake_ai(image):
    """AI 대신: 입력(전처리된 영상)을 RGB로 바꿔 돌려준다. 호출 기록으로 무엇이 입력됐는지 확인한다."""
    fake_ai.inputs.append(image)
    return image.convert("RGB"), dict(FAKE_CTR)


class TestViewerSave(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()
        fake_ai.inputs = []
        self.db = FakeDB()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        patches = [
            mock.patch.object(db, "get_db", lambda: self.db),
            mock.patch.object(db, "_run_in_transaction", run_in_transaction),
            mock.patch.object(dicom_store, "dicom_root", lambda: root),
            mock.patch.object(Session, "_verify_with_firebase", lambda self: None),
            mock.patch.object(ai_processing, "is_ready", lambda: True),
            mock.patch.object(ai_processing, "process", fake_ai),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

        dicom_store.store_dicom(make_dicom(), "a.dcm", RAD)
        reading.claim(STUDY, DOC)
        self.at = self.open_viewer()

    def open_viewer(self):
        now = time.time()
        study = db.get_study(STUDY)
        at = AppTest.from_file(VIEWER, default_timeout=60)
        at.session_state["session"] = Session(uid=DOC.uid, email=DOC.email, id_token="x", refresh_token="x",
                                              expires_at=now + 3600, profile={"role": "doctor"},
                                              last_verified=now, last_activity=now)
        at.session_state["viewer_actor_uid"] = DOC.uid
        at.session_state["viewer_patient"] = {"patient_key": study["patient_key"], "patient_id": study["patient_id"],
                                              "patient_name": study["patient_name"], "studies": [study]}
        for key, value in {"viewports": None, "vp_active": 0, "ctl_bound": None,
                           "note_study": None, "rd_study": None}.items():  # 워크리스트에서 환자를 열 때의 초기화
            at.session_state[key] = value
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    # ------------------------------------------------------------ 도우미

    def click(self, label):
        next(b for b in self.at.button if b.label == label).click().run()
        self.assertFalse(self.at.exception, self.at.exception)

    def counts(self):
        return tuple(len(list(self.db.collection(c).stream())) for c in ("instances", "series", "processing_logs"))

    def logs(self):
        return [d.to_dict() for d in self.db.collection("processing_logs").stream()]

    def messages(self, kind):
        return [e.value for e in getattr(self.at, kind)]

    # ------------------------------------------------------------ 테스트

    def test_ai_preview_saves_nothing(self):
        before = self.counts()
        self.click("AI 처리")
        self.assertTrue(self.at.session_state["viewports"][0]["ai"])
        self.assertEqual(self.counts(), before)
        self.assertIn("AI 해제", [b.label for b in self.at.button])
        self.assertTrue(any("결과 저장" in m for m in self.messages("info")))

    def test_ai_runs_on_preprocessed_image(self):
        self.at.slider(key="gamma_val").set_value(0.5).run()
        self.click("AI 처리")
        original = dicom_store.load_instance_image(SOP)
        self.assertNotEqual(list(fake_ai.inputs[-1].getdata()), list(original.getdata()))  # 원본이 아닌 감마 적용 영상

    def test_save_stores_preprocessing_and_ai_together(self):
        self.at.slider(key="gamma_val").set_value(0.5).run()
        self.click("AI 처리")
        self.at.checkbox(key="roi_enabled").check().run()
        self.click("결과 저장")

        self.assertEqual(self.counts(), (2, 2, 1))  # 원본 + 결과 영상, 원본 + 결과 시리즈, 이력 1건
        log = self.logs()[0]
        self.assertEqual(log["algorithm"], "intensity_ai")
        self.assertEqual((log["params"]["gamma"], log["params"]["ai"]), (0.5, ai_processing.model_name()))
        self.assertEqual(log["features"]["ctr"], FAKE_CTR["ctr"])
        self.assertIn("mean", log["features"])
        self.assertEqual(log["roi"], [0, 0, 64, 64])
        result = db.get_instance(log["result_sop_uid"])
        self.assertEqual(result["source_sop_uid"], SOP)
        self.assertEqual(db.get_series(log["result_series_uid"])["derived_from"], SERIES)

    def test_same_settings_saved_once_and_new_settings_saved_separately(self):
        self.click("AI 처리")
        self.click("결과 저장")
        saved = self.counts()
        self.click("결과 저장")
        self.assertEqual(self.counts(), saved)
        self.assertTrue(any("이미 같은 설정" in m for m in self.messages("error")))

        self.at.slider(key="gamma_val").set_value(1.5).run()
        self.click("결과 저장")
        self.assertEqual(self.counts(), (saved[0] + 1, saved[1] + 1, saved[2] + 1))

    def test_save_without_ai_records_settings_only(self):
        self.at.slider(key="gamma_val").set_value(0.5).run()
        self.click("결과 저장")
        self.assertEqual(self.counts(), (1, 1, 1))
        log = self.logs()[0]
        self.assertEqual(log["algorithm"], "intensity")
        self.assertNotIn("ai", log["params"])
        self.assertIsNone(log["result_sop_uid"])

    def test_image_failure_rolls_back_record(self):
        self.click("AI 처리")
        failed = {"status": STATUS_ERROR, "message": "디스크 오류"}
        # 버튼 콜백은 버튼을 그린 실행의 함수가 불리므로, 패치한 뒤 한 번 다시 그려야 한다
        with mock.patch.object(dicom_store, "store_derived_image", return_value=failed):
            self.at.run()
            self.click("결과 저장")
        self.assertEqual(self.counts(), (1, 1, 0))  # 영상 없는 이력이 남지 않는다
        self.assertTrue(any("처리 이력도 저장하지 않았습니다" in m for m in self.messages("error")))
        self.at.run()
        self.click("결과 저장")  # 되돌렸으므로 같은 설정으로 다시 저장할 수 있다
        self.assertEqual(self.counts(), (2, 2, 1))

    def test_compare_mode_zoom_renders(self):
        self.at.slider(key="zoom_val").set_value(2.0).run()
        self.assertFalse(self.at.exception, self.at.exception)


if __name__ == "__main__":
    unittest.main()
