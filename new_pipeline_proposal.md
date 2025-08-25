# 새로운 주식 분석 자동화 파이프라인 제안

이 문서는 기존 `stock_analysis_project.py` 파일의 한계를 개선하고, 유지보수성과 확장성을 높이기 위한 새로운 파이프라인 구조를 제안합니다.

## 1. 제안하는 디렉터리 구조

```
C:/gemini_cli_with_stock/
├── api_handlers/
│   ├── __init__.py
│   ├── google_handler.py
│   └── kiwoom_handler.py
├── data_processing/
│   ├── __init__.py
│   ├── data_collector.py
│   └── feature_generator.py
├── models/
│   ├── __init__.py
│   ├── gemini_manager.py
│   └── lgbm_model.py
├── analysis/
│   ├── __init__.py
│   ├── backtest.py
│   └── report_generator.py
├── stock_lists/
│   └── ...
├── logs/
│   └── ...
├── config.py
├── utils.py
├── main.py
└── requirements.txt
```

## 2. 파일별 역할 정의

각 파일은 `stock_analysis_project.py`의 특정 기능들을 담당하게 됩니다.

| 파일 경로 | 포함될 클래스 및 함수 | 역할 |
| --- | --- | --- |
| `config.py` | `AppConfig`, `logging` 설정 | 프로젝트의 모든 설정 변수와 로깅 구성을 중앙에서 관리합니다. |
| `api_handlers/google_handler.py` | `GoogleSheetAndDriveHandler` | Google Sheets 및 Drive API와의 모든 상호작용을 담당합니다. |
| `api_handlers/kiwoom_handler.py` | `KiwoomRESTAPIHandler` | 키움증권 REST API와의 상호작용 및 인증을 담당합니다. |
| `data_processing/data_collector.py` | `find_latest_note`, `download_note_content`, `parse_note_content`, `update_stock_list_from_fdr`, `map_tickers_to_symbols`, `get_stock_data_batches` | 외부 소스(Google Drive, fdr, yfinance)로부터 원본 데이터를 수집하는 모든 함수를 포함합니다. |
| `data_processing/feature_generator.py` | `calculate_indicators`, `generate_labels` | 수집된 원본 데이터를 바탕으로 기술적 지표, 레이블 등 머신러닝에 사용될 피처를 생성합니다. |
| `models/gemini_manager.py` | `GeminiModelManager` | Gemini AI 모델의 생명주기를 관리하고, 모델 전환 및 초기화를 담당합니다. |
| `models/lgbm_model.py` | `prepare_data_for_ml`, `calculate_sentiment_score`, `train_and_predict_with_lightgbm` | LightGBM 모델을 위한 데이터를 준비, 훈련, 예측하는 모든 과정을 담당합니다. |
| `analysis/backtest.py` | `run_backtest` | 생성된 추천 신호를 기반으로 과거 데이터에 대한 성과를 검증(백테스트)합니다. |
| `analysis/report_generator.py` | `generate_comprehensive_report` | 모든 분석 결과를 종합하여 최종 보고서를 생성하고 업로드합니다. |
| `utils.py` | `connect_to_services`, `init_env` | 여러 모듈에서 공통으로 사용될 수 있는 유틸리티성 함수(서비스 연결, 환경 초기화 등)를 포함합니다. |
| `main.py` | `main` | 전체 파이프라인의 실행 흐름을 제어합니다. 각 모듈의 함수를 순서대로 호출하여 분석을 완료합니다. |
| `requirements.txt` | - | `pip install -r requirements.txt` 명령어를 통해 프로젝트에 필요한 모든 라이브러리를 한 번에 설치할 수 있도록 의존성을 관리합니다. |

## 3. 주요 개선점 및 아이디어

1.  **명확한 역할 분리 (Separation of Concerns)**: 각 모듈이 하나의 특정 기능만 담당하도록 하여 코드의 이해와 테스트를 용이하게 합니다. 예를 들어, API 연동 코드는 `api_handlers`에, 데이터 처리 코드는 `data_processing`에 모아 관리합니다.
2.  **의존성 관리 (`requirements.txt`)**: 프로젝트에 필요한 모든 라이브러리 목록을 `requirements.txt` 파일로 관리하여, 다른 환경에서도 쉽게 동일한 개발 환경을 구축할 수 있도록 합니다.
3.  **타입 힌트 (Type Hinting) 적용**: 모든 함수와 메서드에 타입 힌트를 명시하여 코드의 가독성을 높이고, 잠재적인 타입 관련 버그를 사전에 방지합니다.
4.  **강화된 에러 처리**: 각 모듈의 함수마다 구체적인 `try...except` 블록을 추가하여, 특정 부분(예: API 요청 실패, 파일 읽기 실패)에서 오류가 발생하더라도 전체 프로세스가 중단되지 않고 우아하게 실패를 처리하도록 개선할 수 있습니다.
5.  **단위 테스트 (Unit Testing) 도입**: `tests/` 디렉터리를 추가하고 각 모듈의 핵심 기능에 대한 단위 테스트를 작성하여, 코드 변경 시 기능이 올바르게 작동하는지 자동으로 검증하고 안정성을 높일 수 있습니다.
6.  **비동기 처리 도입 (`asyncio`)**: yfinance 등 여러 종목의 데이터를 네트워크를 통해 동시에 가져오는 I/O 바운드 작업에 `asyncio`를 적용하여 데이터 수집 속도를 크게 향상시킬 수 있습니다.

이 제안서는 현재 코드의 문제점을 해결하고, 앞으로 더 복잡한 기능을 추가하더라도 유연하게 대처할 수 있는 안정적이고 확장 가능한 파이프라인을 구축하는 것을 목표로 합니다.
