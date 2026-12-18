"""테스트용 메모리 Firestore. 실제 Firebase 없이 서비스 함수의 규칙을 검사하기 위한 최소 구현.

지원: collection/document/하위 collection, get/set(merge)/update/delete, where('==')/order_by/limit/stream,
      batch, transaction(쓰기를 모았다가 commit 때 반영 → 도중에 예외가 나면 아무것도 반영되지 않음),
      SERVER_TIMESTAMP / Increment / ArrayUnion
"""

import datetime
import itertools

from firebase_admin import firestore

_ids = itertools.count(1)
_clock = itertools.count(1)


def _now():
    return datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc) + datetime.timedelta(seconds=next(_clock))


def _apply(current, data, merge):
    out = dict(current or {}) if merge else {}
    for key, value in data.items():
        if value is firestore.SERVER_TIMESTAMP:
            out[key] = _now()
        elif isinstance(value, firestore.Increment):
            out[key] = (out.get(key) or 0) + value.value
        elif isinstance(value, firestore.ArrayUnion):
            out[key] = list(dict.fromkeys([*(out.get(key) or []), *value.values]))
        else:
            out[key] = value
    return out


class FakeSnapshot:
    def __init__(self, ref, data):
        self.reference = ref
        self.id = ref.id
        self._data = data
        self.exists = data is not None

    def to_dict(self):
        return dict(self._data) if self._data is not None else None


class FakeDocRef:
    def __init__(self, db, path):
        self._db = db
        self.path = path
        self.id = path[-1]

    def get(self, transaction=None):
        return FakeSnapshot(self, self._db.docs.get(self.path))

    def collection(self, name):
        return FakeCollection(self._db, self.path + (name,))

    def set(self, data, merge=False):
        self._db.docs[self.path] = _apply(self._db.docs.get(self.path), data, merge)

    def update(self, data):
        if self.path not in self._db.docs:
            raise ValueError(f"no document to update: {self.path}")
        self._db.docs[self.path] = _apply(self._db.docs[self.path], data, merge=True)

    def delete(self):
        self._db.docs.pop(self.path, None)


class FakeCollection:
    def __init__(self, db, path, filters=()):
        self._db = db
        self.path = path
        self._filters = filters

    def document(self, doc_id=None):
        return FakeDocRef(self._db, self.path + (doc_id or f"auto{next(_ids)}",))

    def where(self, field, op, value):
        assert op == "==", "fake supports '==' only"
        return FakeCollection(self._db, self.path, self._filters + ((field, value),))

    def order_by(self, *args, **kwargs):
        return self

    def limit(self, n):
        return self

    def stream(self):
        for path, data in list(self._db.docs.items()):
            if len(path) == len(self.path) + 1 and path[:-1] == self.path:
                if all(data.get(f) == v for f, v in self._filters):
                    yield FakeSnapshot(FakeDocRef(self._db, path), data)


class FakeWriteBatch:
    """batch와 transaction 공용: 쓰기를 모았다가 commit에서 한 번에 반영."""

    def __init__(self):
        self._ops = []

    def set(self, ref, data, merge=False):
        self._ops.append(lambda: ref.set(data, merge=merge))

    def update(self, ref, data):
        self._ops.append(lambda: ref.update(data))

    def commit(self):
        for op in self._ops:
            op()
        self._ops = []


class FakeDB:
    def __init__(self):
        self.docs = {}  # (collection, doc, [collection, doc, ...]) → dict

    def collection(self, name):
        return FakeCollection(self, (name,))

    def batch(self):
        return FakeWriteBatch()

    def transaction(self):
        return FakeWriteBatch()


def run_in_transaction(db, work):
    """db._run_in_transaction 대체: work가 끝까지 성공했을 때만 쓰기를 반영한다."""
    tx = db.transaction()
    result = work(tx)
    tx.commit()
    return result
