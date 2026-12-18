"""DICOM 저장 테스트: 업로드 입력 검사(손상 파일·UID·중복), 메타데이터 실패 시 파일 되돌리기,
처리 결과 영상 저장(설정별 UID·중복·원본 연결).

실행 (프로젝트 루트에서): uv run python -m unittest tests.test_dicom_store
"""

import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pydicom
from google.api_core import exceptions as google_exceptions
from PIL import Image

from service_modules import db, dicom_store
from service_modules.dicom_store import STATUS_DUPLICATE, STATUS_ERROR, STATUS_SAVED
from service_modules.reading import INITIAL_STATUS
from tests.dicom_samples import SERIES, SOP, STUDY, make_dicom
from tests.fake_firestore import FakeDB, run_in_transaction

RAD = types.SimpleNamespace(uid="rad1", email="rad1@test", get_role="radiographer")
DOC = types.SimpleNamespace(uid="docA", email="docA@test", get_role="doctor")


class StoreTestBase(unittest.TestCase):
    def setUp(self):
        self.db = FakeDB()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patches = [
            mock.patch.object(db, "get_db", lambda: self.db),
            mock.patch.object(db, "_run_in_transaction", run_in_transaction),
            mock.patch.object(dicom_store, "dicom_root", lambda: self.root),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def count(self, collection):
        return len(list(self.db.collection(collection).stream()))

    def files(self):
        return sorted(p for p in self.root.rglob("*") if p.is_file())


class TestUploadValidation(StoreTestBase):
    def test_not_dicom_is_rejected(self):
        result = dicom_store.store_dicom(b"\x89PNG not a dicom", "photo.png", RAD)
        self.assertEqual(result["status"], STATUS_ERROR)
        self.assertIn("DICOM", result["message"])
        self.assertEqual((self.files(), self.count("instances")), ([], 0))

    def test_invalid_uid_is_rejected(self):
        result = dicom_store.store_dicom(make_dicom(sop="not-a-uid"), "bad.dcm", RAD)
        self.assertEqual(result["status"], STATUS_ERROR)
        self.assertIn("UID", result["message"])
        self.assertEqual((self.files(), self.count("instances")), ([], 0))

    def test_valid_upload_saves_file_and_metadata(self):
        result = dicom_store.store_dicom(make_dicom(), "a.dcm", RAD)
        self.assertEqual(result["status"], STATUS_SAVED)
        self.assertEqual(self.files(), [self.root / STUDY / SERIES / f"{SOP}.dcm"])

        instance = db.get_instance(SOP)
        self.assertEqual(instance["storage_path"], f"{STUDY}/{SERIES}/{SOP}.dcm")
        self.assertEqual(instance["uploaded_by"], RAD.uid)
        study = db.get_study(STUDY)
        self.assertEqual(study["read_status"], INITIAL_STATUS)
        self.assertEqual((study["num_series"], study["num_instances"]), (1, 1))
        self.assertEqual([h["action"] for h in db.list_status_history(STUDY)], ["register"])

    def test_duplicate_upload_is_skipped(self):
        dicom_store.store_dicom(make_dicom(), "a.dcm", RAD)
        result = dicom_store.store_dicom(make_dicom(), "a-again.dcm", RAD)
        self.assertEqual(result["status"], STATUS_DUPLICATE)
        self.assertEqual(db.get_study(STUDY)["num_instances"], 1)
        self.assertEqual(len(db.list_status_history(STUDY)), 1)

    def test_metadata_failure_removes_written_file(self):
        with mock.patch.object(db, "save_dicom_metadata", side_effect=google_exceptions.ServiceUnavailable("down")):
            result = dicom_store.store_dicom(make_dicom(), "a.dcm", RAD)
        self.assertEqual(result["status"], STATUS_ERROR)
        self.assertEqual(self.files(), [])  # DB에 없는 파일이 남지 않는다


class TestDerivedImage(StoreTestBase):
    def setUp(self):
        super().setUp()
        dicom_store.store_dicom(make_dicom(), "a.dcm", RAD)
        self.image = Image.new("RGB", (64, 64), (0, 200, 0))

    def store(self, key, description="AI seg+CTR"):
        return dicom_store.store_derived_image(SOP, self.image, DOC, settings_key=key,
                                               description=description, ai_model="model v1")

    def test_saved_as_new_series_linked_to_source(self):
        result = self.store("gamma=0.5")
        self.assertEqual(result["status"], STATUS_SAVED)
        self.assertEqual((result["series_uid"], result["sop_uid"]), dicom_store.derived_uids(SERIES, SOP, "gamma=0.5"))

        series = db.get_series(result["series_uid"])
        self.assertEqual((series["derived_from"], series["ai_model"], series["study_uid"]), (SERIES, "model v1", STUDY))
        self.assertEqual(db.get_instance(result["sop_uid"])["source_sop_uid"], SOP)
        self.assertEqual(db.get_study(STUDY)["num_series"], 2)

        ds = pydicom.dcmread(self.root / db.get_instance(result["sop_uid"])["storage_path"])
        self.assertEqual(ds.SourceImageSequence[0].ReferencedSOPInstanceUID, SOP)
        self.assertEqual(ds.PhotometricInterpretation, "RGB")
        self.assertEqual(ds.PatientID, "MOCK-001")  # 원본과 같은 환자·검사로 묶인다

    def test_same_settings_is_duplicate_and_new_settings_is_new_series(self):
        first = self.store("gamma=0.5")
        again = self.store("gamma=0.5")
        other = self.store("gamma=1.0")
        self.assertEqual(again["status"], STATUS_DUPLICATE)
        self.assertEqual(again["sop_uid"], first["sop_uid"])
        self.assertEqual(other["status"], STATUS_SAVED)
        self.assertNotEqual(other["series_uid"], first["series_uid"])
        self.assertEqual(self.count("instances"), 3)  # 원본 1 + 결과 2

    def test_description_is_cut_to_dicom_limit(self):
        result = self.store("k", description="X" * 100)
        self.assertEqual(len(db.get_series(result["series_uid"])["description"]), 64)

    def test_derived_image_does_not_change_reading_status(self):
        self.store("k")
        self.assertEqual(db.get_study(STUDY)["read_status"], INITIAL_STATUS)
        self.assertEqual(len(db.list_status_history(STUDY)), 1)


if __name__ == "__main__":
    unittest.main()
