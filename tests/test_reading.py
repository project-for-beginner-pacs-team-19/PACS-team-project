"""판독 흐름 규칙 테스트: 상태 전이, 역할·담당자 권한, 판독문·메모·처리 이력, 중복 방지.

실행 (프로젝트 루트에서): uv run python -m unittest tests.test_reading
"""

import types
import unittest
from unittest import mock

from service_modules import db, reading
from service_modules.reading import COMPLETED, READING, WAITING, ReadingError
from tests.fake_firestore import FakeDB, run_in_transaction

STUDY = "1.2.3"


def actor(uid, role):
    return types.SimpleNamespace(uid=uid, email=f"{uid}@test", get_role=role)


DOC_A = actor("docA", "doctor")
DOC_B = actor("docB", "doctor")
ADMIN = actor("admin1", "admin")
RADIOGRAPHER = actor("rad1", "radiographer")


class ReadingTestBase(unittest.TestCase):
    def setUp(self):
        self.db = FakeDB()
        self.db.collection("studies").document(STUDY).set({"patient_id": "P1", "read_status": reading.INITIAL_STATUS})
        patches = [
            mock.patch.object(db, "get_db", lambda: self.db),
            mock.patch.object(db, "_run_in_transaction", run_in_transaction),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def study(self):
        return reading.get_study(STUDY)

    def status(self):
        return reading.status_of(self.study())

    def assertDenied(self, fn, *args, contains=""):
        with self.assertRaises(ReadingError) as ctx:
            fn(*args)
        self.assertIn(contains, ctx.exception.message)


class TestStatusTransitions(ReadingTestBase):
    def test_registered_study_is_waiting(self):
        self.assertEqual(self.status(), WAITING)

    def test_missing_status_field_is_treated_as_waiting(self):
        self.assertEqual(reading.status_of({}), WAITING)

    def test_claim_locks_study_to_reader(self):
        reading.claim(STUDY, DOC_A)
        study = self.study()
        self.assertEqual(study["read_status"], READING)
        self.assertEqual(study["reader_uid"], "docA")

    def test_second_reader_cannot_claim_or_act_on_locked_study(self):
        reading.claim(STUDY, DOC_A)
        self.assertDenied(reading.claim, STUDY, DOC_B, contains="docA@test")
        self.assertDenied(reading.save_report, STUDY, DOC_B, "f", "i", contains="판독 중인 검사")
        self.assertDenied(reading.complete, STUDY, DOC_B, "f", "i")
        self.assertDenied(reading.release, STUDY, DOC_B)
        self.assertEqual(self.study()["reader_uid"], "docA")

    def test_non_reader_roles_cannot_claim(self):
        self.assertDenied(reading.claim, STUDY, ADMIN, contains="판독의만")
        self.assertDenied(reading.claim, STUDY, RADIOGRAPHER, contains="판독의만")
        self.assertEqual(self.status(), WAITING)

    def test_release_returns_to_waiting_and_keeps_draft(self):
        reading.claim(STUDY, DOC_A)
        reading.save_report(STUDY, DOC_A, "소견", "결론")
        reading.release(STUDY, DOC_A)
        self.assertEqual(self.status(), WAITING)
        self.assertIsNone(self.study()["reader_uid"])
        self.assertEqual(reading.get_report(STUDY)["impression"], "결론")
        reading.claim(STUDY, DOC_B)  # 다른 판독의가 이어받을 수 있다
        self.assertEqual(self.study()["reader_uid"], "docB")

    def test_admin_force_release_requires_reason(self):
        reading.claim(STUDY, DOC_A)
        self.assertDenied(reading.force_release, STUDY, ADMIN, "  ", contains="사유")
        self.assertDenied(reading.force_release, STUDY, DOC_B, "사유", contains="관리자만")
        reading.force_release(STUDY, ADMIN, "담당자 부재")
        self.assertEqual(self.status(), WAITING)
        last = reading.list_status_history(STUDY)[-1]
        self.assertEqual((last["action"], last["reason"], last["actor_uid"]), ("force_release", "담당자 부재", "admin1"))

    def test_force_release_only_while_reading(self):
        self.assertDenied(reading.force_release, STUDY, ADMIN, "사유", contains="판독 중인 검사만")

    def test_complete_requires_impression_and_finalizes_report(self):
        reading.claim(STUDY, DOC_A)
        self.assertDenied(reading.complete, STUDY, DOC_A, "소견만", "  ", contains="결론")
        self.assertEqual(self.status(), READING)
        reading.complete(STUDY, DOC_A, "소견", "결론")
        self.assertEqual(self.status(), COMPLETED)
        report = reading.get_report(STUDY)
        self.assertEqual((report["status"], report["impression"], report["finalized_by"]), ("final", "결론", "docA@test"))

    def test_completed_study_rejects_edits_but_allows_addendum(self):
        reading.claim(STUDY, DOC_A)
        reading.complete(STUDY, DOC_A, "소견", "결론")
        self.assertDenied(reading.save_report, STUDY, DOC_A, "수정", "수정", contains="완료된 검사")
        self.assertDenied(reading.add_note, STUDY, DOC_A, "메모")
        self.assertDenied(reading.release, STUDY, DOC_A)
        self.assertDenied(reading.claim, STUDY, DOC_B)
        self.assertDenied(reading.add_addendum, STUDY, DOC_B, " ", contains="내용")
        reading.add_addendum(STUDY, DOC_B, "추가 소견")
        self.assertEqual(reading.get_report(STUDY)["impression"], "결론")  # 확정본은 그대로
        self.assertEqual(reading.get_report(STUDY)["addendum_count"], 1)
        kinds = [r["kind"] for r in reading.list_revisions(STUDY)]
        self.assertEqual(kinds, ["final", "addendum"])
        self.assertDenied(reading.add_addendum, STUDY, ADMIN, "관리자 추가", contains="판독의만")

    def test_status_history_records_every_transition(self):
        reading.claim(STUDY, DOC_A)
        reading.release(STUDY, DOC_A)
        reading.claim(STUDY, DOC_B)
        reading.complete(STUDY, DOC_B, "", "결론")
        reading.add_addendum(STUDY, DOC_A, "추가")
        actions = [(h["action"], h["from_status"], h["to_status"]) for h in reading.list_status_history(STUDY)]
        self.assertEqual(actions, [
            ("claim", WAITING, READING),
            ("release", READING, WAITING),
            ("claim", WAITING, READING),
            ("complete", READING, COMPLETED),
            ("addendum", COMPLETED, COMPLETED),
        ])

    def test_failed_action_writes_nothing(self):
        reading.claim(STUDY, DOC_A)
        before = dict(self.db.docs)
        self.assertDenied(reading.complete, STUDY, DOC_A, "소견", "")
        self.assertDenied(reading.claim, STUDY, DOC_B)
        self.assertEqual(self.db.docs, before)

    def test_unknown_study(self):
        self.assertDenied(reading.claim, "9.9.9", DOC_A, contains="찾을 수 없습니다")


class TestReportNotesAndProcessing(ReadingTestBase):
    def setUp(self):
        super().setUp()
        reading.claim(STUDY, DOC_A)

    def test_draft_revisions_and_unchanged_save_rejected(self):
        reading.save_report(STUDY, DOC_A, "소견1", "")
        reading.save_report(STUDY, DOC_A, "소견2", "결론")
        self.assertDenied(reading.save_report, STUDY, DOC_A, " 소견2 ", "결론", contains="변경된 내용이 없습니다")
        revisions = reading.list_revisions(STUDY)
        self.assertEqual([(r["kind"], r["findings"]) for r in revisions], [("draft", "소견1"), ("draft", "소견2")])
        self.assertEqual(reading.get_report(STUDY)["status"], "draft")

    def test_notes_only_by_current_reader(self):
        reading.add_note(STUDY, DOC_A, "우상엽 결절 확인 필요", sop_uid="1.2.3.4")
        self.assertDenied(reading.add_note, STUDY, DOC_B, "다른 사람 메모")
        self.assertDenied(reading.add_note, STUDY, DOC_A, "   ", contains="내용")
        notes = reading.list_notes(STUDY)
        self.assertEqual([(n["text"], n["sop_uid"], n["actor_uid"]) for n in notes],
                         [("우상엽 결절 확인 필요", "1.2.3.4", "docA")])

    def _record(self, who=DOC_A, gamma=0.5, roi=(0, 0, 10, 10)):
        return reading.record_processing(
            STUDY, who, series_uid="1.2.3.1", sop_uid="1.2.3.1.1", algorithm="gamma", version="1",
            params={"gamma": gamma}, roi=roi, features={"mean": 1.0, "std": 2.0, "variance": 4.0},
        )

    def test_processing_record_saved_with_params_roi_features_actor(self):
        self._record()
        logs = reading.list_processing(STUDY)
        self.assertEqual(len(logs), 1)
        log = logs[0]
        self.assertEqual((log["algorithm"], log["params"], log["roi"], log["actor_uid"]),
                         ("gamma", {"gamma": 0.5}, [0, 0, 10, 10], "docA"))
        self.assertEqual(log["features"]["mean"], 1.0)
        self.assertIsNotNone(log["at"])

    def test_same_processing_saved_once(self):
        self._record()
        self.assertDenied(self._record, contains="이미 같은 설정")
        self._record(gamma=0.6)  # 설정이 다르면 새 기록
        self._record(roi=(1, 1, 10, 10))
        self.assertEqual(len(reading.list_processing(STUDY)), 3)

    def test_discard_removes_only_own_record(self):
        log_id = self._record()
        self.assertDenied(reading.discard_processing, log_id, DOC_B, contains="본인")
        self.assertEqual(len(reading.list_processing(STUDY)), 1)
        reading.discard_processing(log_id, DOC_A)
        self.assertEqual(reading.list_processing(STUDY), [])
        reading.discard_processing(log_id, DOC_A)  # 이미 없으면 조용히 넘어간다
        self._record()  # 지운 뒤에는 같은 설정으로 다시 저장할 수 있다

    def test_processing_only_by_current_reader(self):
        self.assertDenied(self._record, DOC_B)
        reading.ensure_can_process(STUDY, DOC_A)
        self.assertDenied(reading.ensure_can_process, STUDY, DOC_B)


class TestAnnotations(ReadingTestBase):
    def setUp(self):
        super().setUp()
        reading.claim(STUDY, DOC_A)

    def _add(self, who=DOC_A, roi=(10, 20, 60, 80), label="결절", text="우상엽 결절"):
        reading.add_annotation(STUDY, who, series_uid="1.2.3.1", sop_uid="1.2.3.1.1", roi=roi, label=label, text=text)

    def test_add_and_list(self):
        self._add()
        anns = reading.list_annotations(STUDY)
        self.assertEqual([(a["label"], a["text"], a["roi"], a["sop_uid"], a["actor_uid"]) for a in anns],
                         [("결절", "우상엽 결절", [10, 20, 60, 80], "1.2.3.1.1", "docA")])

    def test_invalid_input_rejected(self):
        self.assertDenied(self._add, DOC_A, (10, 20, 60, 80), "없는종류", contains="병변 종류")
        self.assertDenied(self._add, DOC_A, (60, 20, 10, 80), contains="영역")
        self.assertDenied(self._add, DOC_A, (-1, 0, 10, 10), contains="영역")
        self.assertDenied(self._add, DOC_A, None, contains="영역")
        self.assertEqual(reading.list_annotations(STUDY), [])

    def test_only_current_reader_can_annotate(self):
        self.assertDenied(self._add, DOC_B)
        reading.complete(STUDY, DOC_A, "", "결론")
        self.assertDenied(self._add, DOC_A, contains="완료된 검사")

    def test_delete_keeps_record(self):
        self._add()
        ann_id = reading.list_annotations(STUDY)[0]["id"]
        reading.delete_annotation(STUDY, DOC_A, ann_id)
        self.assertEqual(reading.list_annotations(STUDY), [])
        kept = reading.list_annotations(STUDY, include_deleted=True)
        self.assertEqual((len(kept), kept[0]["deleted"], kept[0]["deleted_by"]), (1, True, "docA@test"))
        self.assertDenied(reading.delete_annotation, STUDY, DOC_A, ann_id, contains="이미 삭제")

    def test_only_author_can_delete(self):
        self._add()
        ann_id = reading.list_annotations(STUDY)[0]["id"]
        reading.release(STUDY, DOC_A)
        reading.claim(STUDY, DOC_B)  # 다른 판독의가 이어받아도 남의 주석은 못 지운다
        self.assertDenied(reading.delete_annotation, STUDY, DOC_B, ann_id, contains="본인이 작성한")
        self.assertEqual(len(reading.list_annotations(STUDY)), 1)


class TestAllowedActions(unittest.TestCase):
    def test_matrix(self):
        waiting = {"read_status": WAITING}
        reading_a = {"read_status": READING, "reader_uid": "docA"}
        completed = {"read_status": COMPLETED, "reader_uid": "docA"}
        allowed = reading.allowed_actions
        self.assertEqual(allowed(waiting, DOC_A), {"claim"})
        self.assertEqual(allowed(reading_a, DOC_A),
                         {"release", "save_report", "complete", "note", "annotate", "process"})
        self.assertEqual(allowed(reading_a, DOC_B), set())
        self.assertEqual(allowed(completed, DOC_B), {"addendum"})
        self.assertEqual(allowed(reading_a, ADMIN), {"force_release"})
        self.assertEqual(allowed(waiting, ADMIN), set())
        self.assertEqual(allowed(reading_a, RADIOGRAPHER), set())


if __name__ == "__main__":
    unittest.main()
