# 교육용 흉부 X-ray 웹 PACS

흉부 X-ray(CR/DX) DICOM을 등록·조회하고, 영상처리·AI 분할(CTR 측정)·판독 흐름을 연결한 **교육용** 웹 PACS 프로토타입입니다.
모든 영상은 공개 데이터 기반 모의 케이스이며, 분석 수치는 교육용 참고값으로 실제 진단에 쓰지 않습니다.

- 구현: Python 3.13 · Streamlit
- 로그인: Firebase Authentication (이메일/비밀번호)
- DB: Cloud Firestore (메타데이터·상태·판독문·이력)
- 영상 파일: 서버 로컬 디스크 (`[storage] dicom_root`)
- 배포: JCloud

## 주요 기능

| 역할 | 페이지 | 할 수 있는 일 |
|---|---|---|
| 방사선사 (`radiographer`) | 방사선사 페이지 | DICOM 업로드(손상·UID·중복 검사), 최근 등록 검사 조회 |
| 판독의 (`doctor`) | 뷰어 | 워크리스트 검색·필터, 판독 시작/포기/완료/추가 판독, 영상 뷰어·영상처리·ROI 분석, AI 폐·심장 분할 + CTR, 메모, 병변 주석, 처리 이력 |
| 관리자 (`admin`) | 관리자 페이지 | 계정 생성·활성/비활성·삭제, 관리자/로그인 로그, 업로드 내역, 판독 현황, 판독 잠금 해제(사유 필수) |

- **판독 상태**: 판독 대기 → (판독 시작, 판독의) → 판독 중 → (판독 완료, 담당 판독의·결론 필수) → 판독 완료 → (추가 판독)
  - 판독 중 → 판독 대기: 판독 포기(담당 판독의) 또는 잠금 해제(관리자, 사유 필수)
  - 규칙: `service_modules/reading.py` (`allowed_actions`, 모든 변경은 Firestore 트랜잭션 안에서 상태 재확인)
- **영상처리**: Window/Level, 히스토그램 평활화(전역·CLAHE), 감마 보정, 언샤프 마스킹, AI 폐·심장 분할(OpenCXR) + CTR
  - 코드: `service_modules/image_processing.py`, `service_modules/ai_processing.py`
  - 처리 순서: W/L → 평활화 → 감마 → 밝기·대비·반전 → 언샤프 마스킹 → (AI 분할)
  - `AI 처리`는 미리 보기만 하고, `결과 저장`이 전처리 설정·AI 결과 영상(새 시리즈)·ROI 통계·CTR을 처리 이력 한 건으로 함께 저장
  - 원본은 덮어쓰지 않으며, 결과 영상은 원본과 같은 검사의 파생 시리즈(Secondary Capture)로 저장되어 원본과 연결됨

## 폴더 구조

```
app.py                      진입점: 로그인 여부·역할에 따라 페이지 선택
views/                      화면 (login, admin, radiographer, viewer, no_access)
service_modules/
  session.py                Firebase 로그인·세션·역할 가드
  db.py                     Firestore 접근 (컬렉션 구조는 이 파일 맨 위 설명 참고)
  dicom_store.py            DICOM 저장·조회, 결과 영상(파생 시리즈) 저장
  reading.py                판독 상태 전이·판독문·메모·주석·처리 이력 규칙
  image_processing.py       감마, 평활화/CLAHE, 언샤프 마스킹, ROI 통계
  ai_processing.py          OpenCXR 폐·심장 분할, CTR 측정
  admin_logic.py, audit.py  계정 관리, 감사 로그
tests/                      단위·화면 테스트 (Firebase 없이 메모리 DB로 실행)
css/, .streamlit/config.toml  화면 스타일·테마
```

## 로컬 실행

### 1. 의존성 설치

[uv](https://docs.astral.sh/uv/)를 사용합니다.

```bash
uv sync
```

- AI 모델(OpenCXR) 가중치(약 750MB)는 처음 `AI 처리`를 누를 때 자동으로 내려받습니다 (`.venv` 안에 저장).
  처음 한 번은 몇 분 걸릴 수 있습니다.

### 2. Firebase 설정

1. Firebase 프로젝트를 만들고 **Authentication(이메일/비밀번호)** 과 **Cloud Firestore**를 켭니다.
2. Firestore 보안 규칙: 앱 서버만 Admin SDK로 접근하므로(Admin SDK는 규칙을 거치지 않음) 클라이언트 직접 접근은 모두 막습니다.
   설정 파일은 `firebase_setting/`에 있습니다 (`firestore.rules`, `firestore.indexes.json`, `firebase.json`).
   - 콘솔: Firestore Database → 규칙 탭에 `firebase_setting/firestore.rules` 내용을 붙여 넣고 게시
   - 또는 CLI: `cd firebase_setting && firebase deploy --only firestore --project <프로젝트ID>`
   - 복합 인덱스가 필요한 쿼리가 없어 `firestore.indexes.json`은 비어 있습니다.
3. 프로젝트 설정 → 서비스 계정 → **새 비공개 키 생성**으로 서비스 계정 JSON을 받습니다.
4. 프로젝트 설정 → 일반 → **웹 API 키**를 확인합니다.

### 3. `.streamlit/secrets.toml` 작성

이 파일은 비밀정보라 저장소에 포함하지 않습니다 (`.gitignore`).

```toml
[firebase]
api_key = "웹 API 키"

[firebase_service_account]
# 서비스 계정 JSON의 필드를 그대로 옮깁니다.
type = "service_account"
project_id = "..."
private_key_id = "..."
private_key = "-----BEGIN PRIVATE KEY-----\n...\n-----END PRIVATE KEY-----\n"
client_email = "..."
client_id = "..."
auth_uri = "https://accounts.google.com/o/oauth2/auth"
token_uri = "https://oauth2.googleapis.com/token"
universe_domain = "googleapis.com"

[storage]
dicom_root = "storage/dicom"   # 상대경로면 프로젝트 루트 기준. 앱 재시작 후에도 남는 위치여야 함
```

### 4. 첫 관리자 계정 만들기

계정 생성은 관리자 페이지에서 하므로, 첫 관리자 한 명만 직접 만듭니다.

1. Firebase 콘솔 → Authentication → 사용자 추가 (이메일·비밀번호)
2. Firestore → `users` 컬렉션에 문서 추가: 문서 ID = 그 사용자의 UID, 필드 `role: "admin"`, `name: "관리자"`
3. 이후 방사선사·판독의 계정은 관리자 페이지 → 사용자 관리 → 계정 생성에서 만듭니다.

### 5. 실행

```bash
uv run streamlit run app.py
```

브라우저에서 `http://localhost:8501` 접속 후 로그인합니다.

## 테스트

Firebase 없이 메모리 DB(`tests/fake_firestore.py`)와 합성 DICOM(`tests/dicom_samples.py`)으로 실행됩니다.
화면 테스트는 AI 모델 대신 가짜 결과를 써서 TensorFlow 없이 돕니다.

```bash
uv run python -m unittest discover -s tests
```

| 파일 | 확인 내용 |
|---|---|
| `test_image_processing.py`, `test_equalize_ctr.py` | 감마·평활화·CLAHE·언샤프 마스킹·ROI 통계·CTR 계산 |
| `test_reading.py` | 판독 상태 전이, 역할·담당자 권한, 판독문·메모·주석·처리 이력, 중복 방지 |
| `test_dicom_store.py` | 업로드 입력 검사(손상 파일·UID·중복), 저장 실패 시 되돌리기, 결과 영상 저장 |
| `test_viewer_save.py` | 뷰어: AI 미리 보기는 저장하지 않음, 결과 저장 시 전처리+AI 일괄 저장, 중복 거절, 실패 시 이력 되돌리기 |

## 시연 데이터 준비

1. 공개 흉부 X-ray DICOM(정면 PA/AP, CR/DX)을 준비합니다. 출처·이용 조건은 아래 '데이터 출처'에 기록합니다.
2. 방사선사 계정으로 로그인 → DICOM 파일 여러 개를 선택해 업로드합니다.
3. 판독의 계정으로 로그인 → 워크리스트에서 환자 선택 → `판독 시작` 후 영상처리·AI·저장·판독을 진행합니다.

역할별 테스트 계정 정보는 저장소에 넣지 않고 LMS 제출란에 적습니다.

## JCloud 배포

1. 인스턴스 생성 후, ssh -i (키페어) ubuntu@s.jedutools.io -p 포트 를 통하여 접속
2. sudo apt update && sudo apt install -y git  으로 git을 설치
3. sudo snap install astral-uv --classic       으로 uv를 설치
4. 인스턴스에 저장소(https://github.com/project-for-beginner-pacs-team-19/PACS-team-project.git)를 클론
5. `uv sync`
6. `.streamlit/secrets.toml` 작성 (`dicom_root`는 인스턴스의 영구 저장 경로)
7. 실행: `uv run streamlit run app.py --server.port <포트> --server.address 0.0.0.0`
   (세션이 끊겨도 유지되도록 `nohup`/`tmux`/`systemd` 등으로 실행)
8. 첫 `AI 처리` 전에 모델 가중치 다운로드(약 750MB)가 가능한 디스크·네트워크인지 확인
9. 복구: 프로세스 재시작만으로 복구됨 (영상은 `dicom_root`, 기록은 Firestore에 영구 저장)

- 서비스 URL: (http://s.jedutools.io:52239/)

## 데이터 출처
• Data Source: RSNA Pneumonia Detection Challenge (RSNA / NIH Clinical Center)
• License / Terms: Non-commercial research and educational use only (Subject to RSNA & Kaggle Competition Terms of Use)
- 실제 환자정보와 비공개 병원 자료는 사용하지 않습니다.
- 모든 케이스는 교육용 모의 케이스입니다.

## 모델 출처
• OpenCXR
• Copyright Diagnostic Image Analysis Group (DIAG), Radboud University Medical Center
Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
Repository: https://github.com/DIAGNijmegen/opencxr

## 지원 범위와 한계

- 지원 형식: DICOM(.dcm)만 지원합니다 (PNG/JPEG 미지원). 압축 전송 구문은 `pylibjpeg`로 해석 가능한 범위에서 지원합니다.
- 여러 프레임 영상은 첫 프레임만 표시합니다.
- AI 분할·CTR은 흉부 정면 X-ray(CR/DX) 전용이며, CTR은 분할 마스크로 잰 픽셀 단위 교육용 참고값입니다.
  분할 경계, 특히 심장 경계와 입력 전처리에 따라 CTR이 0.5 기준을 넘나들 수 있습니다.
- DICOM 네트워크 표준(C-STORE/C-FIND 등)과 장비 연동은 구현 범위에 포함하지 않습니다.
