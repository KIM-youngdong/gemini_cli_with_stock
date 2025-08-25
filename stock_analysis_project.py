import os
from dotenv import load_dotenv
import datetime
from datetime import datetime, timedelta
import json
import sys
import re
import logging
import yfinance as yf
import pandas as pd
import gspread
import requests
import time
from bs4 import BeautifulSoup
import FinanceDataReader as fdr
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score
import io
import lightgbm as lgb
import google.generativeai as genai
from arch import arch_model

# Google Drive API 및 Google Sheets API 연동 라이브러리
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload
from googleapiclient.errors import HttpError

# --- 환경 설정 및 로깅 ---
BASE_PATH = os.getcwd()
BATCH_SIZE_FOR_PROCESSING = 10
BATCH_DELAY_SECONDS = 10

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr.encoding != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8')

log_path = os.path.join(os.getenv("BASE_PATH", "."), 'logs')
os.makedirs(log_path, exist_ok=True)
log_filename = os.path.join(log_path, 'stock_analysis.log')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler(log_filename, mode='a', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logging.getLogger('googleapiclient').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

load_dotenv(dotenv_path='stock_analysis_project.env')

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

SCOPES = ['https://www.googleapis.com/auth/drive.readonly',
          'https://www.googleapis.com/auth/spreadsheets',
          'https://www.googleapis.com/auth/drive.metadata.readonly',
          'https://www.googleapis.com/auth/drive.file']
# AppConfig는 Google API 스코프를 정의하기 위해 필요합니다.
class AppConfig:
    # .env 파일에서 직접 설정 변수를 가져옵니다.
    BASE_PATH = os.getenv("BASE_PATH")
    KIWOOM_REST_APP_KEY = os.getenv("KIWOOM_REST_APP_KEY")
    KIWOOM_REST_SECRET_KEY = os.getenv("KIWOOM_REST_SECRET_KEY")
    GOOGLE_OAUTH_CLIENT_ID = os.getenv("GOOGLE_OAUTH_CLIENT_ID")
    GOOGLE_SHEETS_SPREADSHEET_ID = os.getenv("GOOGLE_SHEETS_SPREADSHEET_ID")
    SCOPES = ['https://www.googleapis.com/auth/drive.readonly',
              'https://www.googleapis.com/auth/spreadsheets',
              'https://www.googleapis.com/auth/drive.metadata.readonly',
              'https://www.googleapis.com/auth/drive.file']
    JANGJEON_NOTE_FOLDER_ID = os.getenv("JANGJEON_NOTE_FOLDER_ID")
    # (추가) 데이터 저장용 폴더 ID
    RAW_STOCK_DATA_FOLDER_ID = os.getenv("GOOGLE_DRIVE_RAW_STOCK_DATA_FOLDER_ID")
    TECHNICAL_INDICATORS_FOLDER_ID = os.getenv("GOOGLE_DRIVE_TECHNICAL_INDICATORS_FOLDER_ID")
    COMBINED_DATA_FOLDER_ID = os.getenv("GOOGLE_DRIVE_COMBINED_DATA_FOLDER_ID")
    RECOMMENDATIONS_FOLDER_ID = os.getenv("GOOGLE_DRIVE_RECOMMENDATIONS_FOLDER_ID")

# --- 키움증권 REST API 핸들러 클래스 ---
class KiwoomRESTAPIHandler:
    def __init__(self, app_key, secret_key, api_mode='real'):
        self.app_key = app_key
        self.secret_key = secret_key
        self.access_token = None
        self.token_expiry = None
        self.api_mode = api_mode
        self.logger = logging.getLogger('KiwoomRESTAPIHandler')
        self.base_headers = {"Content-Type": "application/json;charset=UTF-8"}
        
        if self.api_mode == 'virtual':
            self.base_url = "https://mockapi.kiwoom.com"
            self.token_url = f"{self.base_url}/oauth2/token"
            self.logger.info(f"키움 REST API 모드: 모의투자 (Virtual). 기본 URL: {self.base_url}")
        else:
            self.base_url = "https://api.kiwoom.com"
            self.token_url = f"{self.base_url}/oauth2/token"
            self.logger.info(f"키움 REST API 모드: 실전투자 (Real). 기본 URL: {self.base_url}")

    def get_access_token(self):
        if self.access_token and self.token_expiry and datetime.now() < self.token_expiry:
            self.logger.info("기존 토큰이 유효하여 재사용합니다.")
            return True

        self.logger.info("새로운 접근 토큰 발급을 시도합니다...")
        
        payload = {"appkey": self.app_key, "secretkey": self.secret_key}
        if self.api_mode == 'real':
            payload["grant_type"] = "client_credentials"
            
        try:
            response = requests.post(self.token_url, headers=self.base_headers, data=json.dumps(payload))
            response.raise_for_status()
            
            token_data = response.json()
            self.access_token = token_data.get("token") or token_data.get("access_token")
            expires_dt_str = token_data.get("expires_dt")
            
            if self.access_token and expires_dt_str:
                self.token_expiry = datetime.strptime(expires_dt_str, '%Y%m%d%H%M%S')
                self.logger.info("토큰 발급 성공.")
                return True
            else:
                self.logger.error(f"토큰 발급 실패: 응답에 token 또는 expires_dt가 없습니다. 응답 내용: {token_data}")
                return False

        except requests.exceptions.RequestException as e:
            self.logger.error(f"토큰 발급 중 오류 발생: {e}")
            return False
        
class GeminiModelManager:
    """
    Manages the lifecycle of Gemini models, including fetching, selecting, and falling back.
    """
    def __init__(self, logger):
        self.logger = logger
        self.available_models = self._get_available_models()
        self.current_model_index = 0
        self.model = self._initialize_model()
    
    def _get_available_models(self) -> list[str]:
        self.logger.info("사용 가능한 Gemini 텍스트 생성 모델 목록을 조회합니다...")
        candidate_models = []
        try:
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    if 'tts' in m.name or 'embedding' in m.name or 'aqa' in m.name:
                        continue
                    candidate_models.append(m.name)
            
            pro_models = sorted([m for m in candidate_models if 'pro' in m], reverse=True)
            flash_models = sorted([m for m in candidate_models if 'flash' in m], reverse=True)
            other_models = sorted([m for m in candidate_models if 'pro' not in m and 'flash' not in m],
reverse=True)
            
            sorted_models = pro_models + flash_models + other_models
            self.logger.info(f"사용 가능한 텍스트 모델 후보: {sorted_models}")
            return sorted_models
        except Exception as e:
            self.logger.error(f"Gemini 모델 목록을 조회하는 중 오류 발생: {e}")
            return []
    
    def _initialize_model(self):
        if self.current_model_index >= len(self.available_models):
            self.logger.error("사용 가능한 모델이 더 이상 없습니다.")
            return None
        
        model_name = self.available_models[self.current_model_index]
        try:
            self.logger.info(f"모델 '{model_name}' 초기화를 시도합니다...")
            model = genai.GenerativeModel(model_name)
            self.logger.info(f"성공적으로 '{model_name}' 모델을 초기화했습니다. 이 모델을 사용합니다.")
            return model
        except Exception as e:
            self.logger.warning(f"모델 '{model_name}' 초기화 실패: {e}")
            return self.switch_to_next_model()
    
    def get_model(self):
        return self.model
    
    def switch_to_next_model(self):
        self.current_model_index += 1
        self.model = self._initialize_model()
        return self.model

class GoogleSheetAndDriveHandler:
    """
    Google Sheets 및 Drive API와 상호작용하기 위한 유틸리티 클래스입니다.
    이 클래스는 스프레드시트 생성, 데이터 업로드/다운로드, 파일 검색 및 다운로드,
    폴더 생성 등의 기능을 제공합니다.
    """

    def __init__(self, scopes):
        """
        초기화 함수.
        :param scopes: 사용할 Google API 스코프 목록.
        """
        self.scopes = scopes
        self.sheets_service = None
        self.drive_service = None
        self.logger = logging.getLogger(__name__)

    def authenticate(self):
        """
        Google API 인증을 수행합니다.
        필요 시 인증 플로우를 시작하고, 자격 증명을 저장합니다.
        """
        creds = None
        # 토큰 파일이 있는지 확인
        if os.path.exists('token.json'):
            creds = Credentials.from_authorized_user_file('token.json', self.scopes)

        # 유효한 자격 증명이 없으면 새로 인증
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file('credentials.json', self.scopes)
                creds = flow.run_local_server(port=0)
            # 새 토큰 저장
            with open('token.json', 'w') as token:
                token.write(creds.to_json())

        try:
            self.sheets_service = build('sheets', 'v4', credentials=creds)
            self.drive_service = build('drive', 'v3', credentials=creds)
            self.logger.info("Google API 서비스가 성공적으로 초기화되었습니다.")
            return True
        except Exception as e:
            self.logger.error(f"Google API 서비스 초기화 중 오류 발생: {e}")
            return False

    def create_or_get_spreadsheet(self, spreadsheet_name, folder_id=None):
        """
        지정된 이름의 스프레드시트를 찾거나, 없으면 새로 생성합니다.
        새로 생성된 스프레드시트는 선택적으로 특정 폴더에 저장할 수 있습니다.
        """
        if not self.sheets_service or not self.drive_service:
            self.logger.error("오류: Google 서비스가 초기화되지 않았습니다.")
            return None

        self.logger.info(f"'{spreadsheet_name}' 스프레드시트를 '{folder_id}' 폴더에서 찾고 있습니다...")
        try:
            if folder_id:
                query = f"name='{spreadsheet_name}' and mimeType='application/vnd.google-apps.spreadsheet' and '{folder_id}' in parents and trashed=false"
            else:
                query = f"name='{spreadsheet_name}' and mimeType='application/vnd.google-apps.spreadsheet' and trashed=false"

            results = self.drive_service.files().list(q=query,
                                                      spaces='drive',
                                                      fields='files(id, name)').execute()
            items = results.get('files', [])

            if items:
                spreadsheet_id = items[0]['id']
                self.logger.info(f"'{spreadsheet_name}' 스프레드시트를 찾았습니다. ID: {spreadsheet_id}")
                return spreadsheet_id
            else:
                self.logger.info(f"'{spreadsheet_name}' 스프레드시트가 없습니다. 새로 생성합니다.")
                
                file_metadata = {
                    'name': spreadsheet_name,
                    'mimeType': 'application/vnd.google-apps.spreadsheet',
                }
                if folder_id:
                    file_metadata['parents'] = [folder_id]

                new_spreadsheet = self.drive_service.files().create(body=file_metadata, fields='id').execute()
                spreadsheet_id = new_spreadsheet.get('id')
                self.logger.info(f"'{spreadsheet_name}' 스프레드시트가 성공적으로 생성되었습니다. ID: {spreadsheet_id}")
                return spreadsheet_id

        except HttpError as error:
            self.logger.error(f"스프레드시트 검색 또는 생성 중 HTTP 오류 발생: {error}")
            return None
        except Exception as e:
            self.logger.error(f"스프레드시트 검색 또는 생성 중 알 수 없는 오류 발생: {e}")
            return None
        

    def download_file_from_google_drive(self, file_id, file_name):
        """
        Google Drive에서 텍스트 파일을 다운로드합니다.
        :param file_id: 다운로드할 파일의 ID
        :param file_name: 저장할 파일 이름 (로컬 저장용)
        :return: 파일 내용 (문자열) 또는 None
        """
        if not self.drive_service:
            self.logger.error("오류: Google Drive 서비스가 초기화되지 않았습니다.")
            return None

        try:
            file_metadata = self.drive_service.files().get(fileId=file_id, fields='mimeType').execute()
            mime_type = file_metadata.get('mimeType')

            if mime_type.startswith('application/vnd.google-apps.'):
                self.logger.info(f"Google Docs Editors 파일 '{file_name}' ({mime_type})을 일반 텍스트로 변환하여 다운로드합니다.")
                request = self.drive_service.files().export_media(fileId=file_id, mimeType='text/plain')
            else:
                self.logger.info(f"일반 파일 '{file_name}' ({mime_type})을 다운로드합니다.")
                request = self.drive_service.files().get_media(fileId=file_id)

            fh = io.BytesIO()
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while done is False:
                status, done = downloader.next_chunk()

            fh.seek(0)
            file_content = fh.read().decode('utf-8')
            self.logger.info(f"Google Drive 파일 '{file_name}' 다운로드 완료.")
            return file_content
        except HttpError as error:
            self.logger.error(f"Google Drive 파일 '{file_name}' 다운로드 실패: {error}")
            return None
        except Exception as e:
            self.logger.error(f"알 수 없는 오류로 Google Drive 파일 '{file_name}' 다운로드 실패: {e}")
            return None

    def get_latest_dated_file_id_in_folder(self, folder_id, file_prefix, date_format="%Y-%m-%d"):
        """
        Google Drive 특정 폴더에서 가장 최신 날짜의 파일 ID를 찾습니다.
        :param folder_id: 파일을 검색할 폴더의 ID
        :param file_prefix: 파일 이름의 접두사 (예: "NOTEBOOK_JANGJEON")
        :param date_format: 파일 이름에 사용된 날짜 형식 (예: "%Y-%m-%d")
        :return: 가장 최신 날짜 파일의 ID (문자열) 또는 None
        """
        if not self.drive_service:
            self.logger.error("오류: Google Drive 서비스가 초기화되지 않았습니다.")
            return None

        self.logger.info(f"Google Drive 폴더 '{folder_id}'에서 '{file_prefix}' 접두사를 가진 최신 날짜 파일 검색 중...")
        try:
            query = f"'{folder_id}' in parents and name contains '{file_prefix}' and mimeType != 'application/vnd.google-apps.folder' and trashed = false"
            results = self.drive_service.files().list(
                q=query,
                fields="files(id, name)",
                orderBy="name desc",
                pageSize=100
            ).execute()

            items = results.get('files', [])
            latest_file_id = None
            latest_date = None

            for item in items:
                file_name = item['name']
                date_str_match = None

                parts = file_name.split('_', 1)
                if len(parts) > 0:
                    try:
                        datetime.strptime(parts[0], date_format)
                        date_str_match = parts[0]
                    except ValueError:
                        pass

                if date_str_match:
                    try:
                        current_date = datetime.strptime(date_str_match, date_format).date()
                        if latest_date is None or current_date > latest_date:
                            latest_date = current_date
                            latest_file_id = item['id']
                            self.logger.info(f"   새로운 최신 파일 발견: {file_name} (ID: {item['id']})")
                    except ValueError:
                        continue

            if latest_file_id:
                self.logger.info(f"가장 최신 날짜의 '{file_prefix}' 파일 ID: {latest_file_id}")
                return latest_file_id
            else:
                self.logger.warning(f"경고: Google Drive 폴더 '{folder_id}'에서 '{file_prefix}' 접두사를 가진 최신 날짜 파일을 찾을 수 없습니다.")
                return None

        except HttpError as error:
            self.logger.error(f"Google Drive 폴더 '{folder_id}'에서 파일 검색 실패: {error}")
            return None
        except Exception as e:
            self.logger.error(f"알 수 없는 오류로 Google Drive 파일 다운로드 실패: {e}")
            return None

    def load_data_from_google_sheets(self, spreadsheet_id, sheet_name):
        """
        Google Sheets에서 특정 시트의 데이터를 DataFrame으로 로드합니다.
        :param spreadsheet_id: 스프레드시트 ID
        :param sheet_name: 시트 이름 (종목 코드)
        :return: pandas DataFrame 또는 빈 DataFrame
        """
        if not self.sheets_service:
            self.logger.error("오류: Google Sheets 서비스가 초기화되지 않았습니다.")
            return pd.DataFrame()

        try:
            result = self.sheets_service.spreadsheets().values().get(
                spreadsheetId=spreadsheet_id, range=sheet_name).execute()
            values = result.get('values', [])

            if not values:
                self.logger.warning(f"경고: Google Sheets '{sheet_name}' 시트에서 데이터를 찾을 수 없습니다.")
                return pd.DataFrame()

            headers = values[0]
            data = values[1:]

            df = pd.DataFrame(data, columns=headers)

            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
                df = df.dropna(subset=['Date'])
                df = df.set_index('Date')
                df = df.sort_index()

            for col in ['Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')

            df = df.dropna(subset=['Close'])

            self.logger.info(f"Google Sheets '{sheet_name}' 시트에서 {len(df)}개 데이터 로드 완료.")
            return df
        except HttpError as error:
            if error.resp.status == 400:
                self.logger.warning(f"경고: Google Sheets '{sheet_name}' 시트를 찾을 수 없습니다. 시트 이름 또는 권한을 확인하세요.")
            else:
                self.logger.error(f"Google Sheets '{sheet_name}' 데이터 로드 실패: {error}")
            return pd.DataFrame()
        except Exception as e:
            self.logger.error(f"알 수 없는 오류로 Google Sheets '{sheet_name}' 데이터 로드 실패: {e}")
            return pd.DataFrame()

    def upload_dataframe_to_google_sheets(self, spreadsheet_id, sheet_name, df):
        """
        DataFrame을 Google Sheets의 특정 시트에 '추가'(append)합니다.
        :param spreadsheet_id: 스프레드시트 ID
        :param sheet_name: 시트 이름 (종목 코드 또는 "All_Stocks")
        :param df: 업로드할 pandas DataFrame
        :return: 성공 여부 (True/False)
        """
        if not spreadsheet_id or not isinstance(spreadsheet_id, str):
            self.logger.error("오류: 유효하지 않은 스프레드시트 ID가 전달되었습니다. 업로드를 중단합니다.")
            return False

        if not self.sheets_service:
            self.logger.error("오류: Google Sheets 서비스가 초기화되지 않았습니다.")
            return False

        if df.empty:
            self.logger.warning(f"경고: 업로드할 DataFrame이 비어있습니다. Google Sheets '{sheet_name}'에 업로드하지 않습니다.")
            return False

        df_to_upload = df.reset_index() if 'Date' in df.index.names else df
        
        if 'Date' in df_to_upload.columns:
            df_to_upload['Date'] = df_to_upload['Date'].dt.strftime('%Y-%m-%d')
        
        try:
            spreadsheet_metadata = self.sheets_service.spreadsheets().get(spreadsheetId=spreadsheet_id).execute()
            existing_sheet_names = {sheet['properties']['title'] for sheet in spreadsheet_metadata.get('sheets', [])}
            
            if sheet_name not in existing_sheet_names:
                self.logger.info(f"Google Sheets에 시트 '{sheet_name}'이(가) 존재하지 않습니다. 새로 생성합니다.")
                add_sheet_request = {
                    'addSheet': {
                        'properties': {
                            'title': sheet_name
                        }
                    }
                }
                self.sheets_service.spreadsheets().batchUpdate(
                    spreadsheetId=spreadsheet_id,
                    body={'requests': [add_sheet_request]}
                ).execute()
                self.logger.info(f"시트 '{sheet_name}' 생성 완료.")
                time.sleep(1)

            result = self.sheets_service.spreadsheets().values().get(
                spreadsheetId=spreadsheet_id, range=sheet_name).execute()
            existing_values = result.get('values', [])
            
            if not existing_values:
                values = [df_to_upload.columns.tolist()] + df_to_upload.values.tolist()
                range_to_append = f"{sheet_name}!A1"
            else:
                values = df_to_upload.values.tolist()
                range_to_append = f"{sheet_name}!A{len(existing_values) + 1}"
            
            body = {
                'values': values
            }
            
            result = self.sheets_service.spreadsheets().values().append(
                spreadsheetId=spreadsheet_id,
                range=range_to_append,
                valueInputOption='RAW',
                insertDataOption='INSERT_ROWS',
                body=body
            ).execute()

            self.logger.info(f"Google Sheets '{sheet_name}'에 {result.get('updates', {}).get('updatedRows')} 행 추가 완료.")
            return True

        except HttpError as error:
            self.logger.error(f"Google Sheets '{sheet_name}' 업로드 실패: {error}")
            self.logger.error(f"오류 상세: {error.content}")
            return False
        except Exception as e:
            self.logger.error(f"알 수 없는 오류로 Google Sheets '{sheet_name}' 업로드 실패: {e}")
            return False

    def upload_file_to_google_drive(self, file_path, folder_id=None, mime_type='text/plain'):
        """
        파일을 Google Drive에 업로드합니다.
        :param file_path: 업로드할 파일의 로컬 경로
        :param folder_id: 파일을 업로드할 대상 폴더의 ID (선택 사항)
        :param mime_type: 파일의 MIME 타입
        :return: 업로드된 파일의 ID (문자열) 또는 None
        """
        if not self.drive_service:
            self.logger.error(f"오류: Google Drive 서비스가 초기화되지 않아 '{file_path}' 파일을 업로드할 수 없습니다.")
            return None
        try:
            file_name = os.path.basename(file_path)
            file_metadata = {'name': file_name}
            if folder_id:
                file_metadata['parents'] = [folder_id]
            
            media = MediaFileUpload(file_path, mimetype=mime_type, resumable=True)
            file = self.drive_service.files().create(body=file_metadata, media_body=media, fields='id').execute()
            self.logger.info(f"파일 '{file_name}'가 Google Drive에 성공적으로 업로드되었습니다. 파일 ID: {file.get('id')}")
            return file.get('id')
        except Exception as e:
            self.logger.error(f"오류: Google Drive에 '{file_name}' 파일을 업로드하는 중 오류 발생: {e}")
            return None

    def create_google_spreadsheet(self, title, folder_id=None):
        """
        새로운 Google 스프레드시트를 생성하고, 선택적으로 특정 폴더에 저장합니다.
        :param title: 스프레드시트 제목
        :param folder_id: 스프레드시트를 저장할 대상 폴더의 ID (선택 사항)
        :return: 생성된 스프레드시트의 ID (문자열) 또는 None
        """
        if not self.sheets_service:
            self.logger.error("오류: Google Sheets 서비스가 초기화되지 않아 스프레드시트를 생성할 수 없습니다.")
            return None
        try:
            spreadsheet_body = {
                'properties': {'title': title}
            }
            
            spreadsheet = self.sheets_service.spreadsheets().create(body=spreadsheet_body, fields='spreadsheetId').execute()
            self.logger.info(f"Google 스프레드시트 '{title}'이(가) 생성되었습니다. ID: {spreadsheet.get('spreadsheetId')}")
            
            if folder_id and self.drive_service:
                try:
                    self.drive_service.files().update(
                        fileId=spreadsheet.get('spreadsheetId'),
                        addParents=folder_id,
                        fields='id, parents'
                    ).execute()
                except Exception as e:
                    self.logger.warning(f"경고: 스프레드시트 '{title}'을(를) 폴더 '{folder_id}'로 이동하는 중 오류 발생: {e}")

            return spreadsheet.get('spreadsheetId')
        except HttpError as error:
            self.logger.error(f"오류: Google 스프레드시트 생성 중 HTTP 오류 발생: {error}")
            return None
        except Exception as e:
            self.logger.error(f"알 수 없는 오류: Google 스프레드시트 생성 중 오류 발생: {e}")
            return None

    def get_or_create_google_drive_folder(self, folder_name, parent_folder_id=None):
        """
        Google Drive에서 특정 이름의 폴더를 찾거나 새로 생성하고 해당 ID를 반환합니다.
        :param folder_name: 찾거나 생성할 폴더의 이름
        :param parent_folder_id: 부모 폴더의 ID (선택 사항)
        :return: 폴더의 ID (문자열) 또는 None
        """
        if not self.drive_service:
            self.logger.error("오류: Google Drive 서비스가 초기화되지 않아 폴더를 찾거나 생성할 수 없습니다.")
            return None

        self.logger.info(f"Google Drive에서 폴더 '{folder_name}' 검색 중...")
        try:
            query = f"name='{folder_name}' and mimeType='application/vnd.google-apps.folder' and trashed = false"
            if parent_folder_id:
                query += f" and '{parent_folder_id}' in parents"
            
            results = self.drive_service.files().list(q=query, spaces='drive', fields='files(id, name)').execute()
            items = results.get('files', [])
            
            if items:
                self.logger.info(f"폴더 '{folder_name}' (ID: {items[0]['id']})를 찾았습니다.")
                return items[0]['id']
            else:
                self.logger.info(f"폴더 '{folder_name}'를 찾을 수 없습니다. 새로 생성합니다.")
                file_metadata = {
                    'name': folder_name,
                    'mimeType': 'application/vnd.google-apps.folder'
                }
                if parent_folder_id:
                    file_metadata['parents'] = [parent_folder_id]
                
                folder = self.drive_service.files().create(body=file_metadata, fields='id').execute()
                self.logger.info(f"폴더 '{folder_name}'가 생성되었습니다. ID: {folder.get('id')}")
                return folder.get('id')
        except HttpError as error:
            self.logger.error(f"오류: Google Drive 폴더 '{folder_name}' 검색/생성 중 HTTP 오류 발생: {error}")
            return None
        except Exception as e:
            self.logger.error(f"알 수 없는 오류: Google Drive 폴더 '{folder_name}' 검색/생성 중 오류 발생: {e}")
            return None

    def save_data_to_google_sheets(self, spreadsheet_id, data_to_save):
        """
        데이터프레임 딕셔너리를 구글 시트에 저장합니다.
        새로운 배치 처리 로직을 포함하여, 대량의 시트 저장을 효율적으로 처리합니다.
        
        :param spreadsheet_id: 데이터를 저장할 스프레드시트 ID
        :param data_to_save: 저장할 데이터 (딕셔너리 또는 DataFrame)
        :return: 성공 여부 (True/False)
        """
        success = True

        if isinstance(data_to_save, dict):
            # 종목별 데이터 (Raw_Stock_Data, Technical_Indicators)의 경우
            items_to_process = list(data_to_save.items())
            total_items = len(items_to_process)
            self.logger.info(f"총 {total_items}개의 종목 데이터를 {BATCH_SIZE_FOR_PROCESSING}개씩 나누어 저장합니다.")

            for i in range(0, total_items, BATCH_SIZE_FOR_PROCESSING):
                batch = items_to_process[i:i + BATCH_SIZE_FOR_PROCESSING]
                self.logger.info(f"\n--- 저장 배치 #{i // BATCH_SIZE_FOR_PROCESSING + 1} ({len(batch)}개) 시작 ---")

                for sheet_name, df in batch:
                    try:
                        # DataFrame의 NaN 값을 처리 (API 오류 방지)
                        df_to_upload = df.copy()
                        df_to_upload = df_to_upload.replace({float('nan'): None})
                        
                        # Date 컬럼이 존재하는지 확인하고, Datetime 타입을 문자열로 변환
                        if 'Date' in df_to_upload.columns:
                            if pd.api.types.is_datetime64_any_dtype(df_to_upload['Date']):
                                df_to_upload['Date'] = df_to_upload['Date'].dt.strftime('%Y-%m-%d')
                        
                        # 시트 존재 여부 확인 및 생성
                        spreadsheet_metadata = self.sheets_service.spreadsheets().get(spreadsheetId=spreadsheet_id).execute()
                        existing_sheet_names = {sheet['properties']['title'] for sheet in spreadsheet_metadata.get('sheets', [])}
                        
                        if sheet_name not in existing_sheet_names:
                            self.logger.info(f"Google Sheets에 시트 '{sheet_name}'이(가) 존재하지 않습니다. 새로 생성합니다.")
                            add_sheet_request = {
                                'requests': [{
                                    'addSheet': {
                                        'properties': {
                                            'title': sheet_name
                                        }
                                    }
                                }]
                            }
                            self.sheets_service.spreadsheets().batchUpdate(
                                spreadsheetId=spreadsheet_id,
                                body=add_sheet_request
                            ).execute()
                            self.logger.info(f"시트 '{sheet_name}' 생성 완료.")
                            time.sleep(1) # API 요청 간 지연
                        
                        # 시트가 비어있는지 확인하여 헤더 포함 여부를 결정
                        range_to_check = f"'{sheet_name}'!A1"
                        result = self.sheets_service.spreadsheets().values().get(
                            spreadsheetId=spreadsheet_id, range=range_to_check).execute()
                        
                        if not result.get('values', []):
                            # 시트가 비어있으면 헤더와 데이터를 모두 추가
                            values_to_append = [df_to_upload.columns.tolist()] + df_to_upload.values.tolist()
                            self.logger.info(f"시트 '{sheet_name}'에 헤더와 데이터를 모두 추가합니다.")
                        else:
                            # 시트에 데이터가 있으면 마지막 날짜를 확인하고 새로운 데이터만 추가
                            self.logger.info(f"시트 '{sheet_name}'에 데이터가 있습니다. 최신 날짜를 확인하고 중복을 방지합니다.")
                            existing_values_result = self.sheets_service.spreadsheets().values().get(
                                spreadsheetId=spreadsheet_id, range=f"'{sheet_name}'!A:A").execute()
                            existing_dates_str = [row[0] for row in existing_values_result.get('values', []) if row and row[0] != 'Date']
                            
                            # 날짜 파싱 오류를 방지하기 위해 try-except 블록 추가
                            try:
                                last_date_str = existing_dates_str[-1]
                                last_sheet_date = datetime.strptime(last_date_str, '%Y-%m-%d').date()
                                
                                # 최신 날짜 이후의 데이터만 필터링
                                df_to_upload['Date'] = pd.to_datetime(df_to_upload['Date']).dt.date
                                new_rows_df = df_to_upload[df_to_upload['Date'] > last_sheet_date]
                                new_rows_df['Date'] = new_rows_df['Date'].astype(str) # 다시 문자열로 변환
                                values_to_append = new_rows_df.values.tolist()
                                
                            except (IndexError, ValueError) as e:
                                self.logger.warning(f"기존 날짜 데이터 처리 중 오류 발생: {e}. 모든 데이터를 추가합니다.")
                                values_to_append = df_to_upload.values.tolist()

                        # 'if not values_to_append' 대신 명확한 if 블록을 사용하여 코드 흐름을 개선
                        if values_to_append:
                            self.logger.info(f"'{sheet_name}' 시트에 새로운 데이터 {len(values_to_append)}개가 있습니다. 저장합니다.")
                            # 데이터 추가 (append)
                            body = {'values': values_to_append}
                            
                            result = self.sheets_service.spreadsheets().values().append(
                                spreadsheetId=spreadsheet_id,
                                range=f"'{sheet_name}'",
                                valueInputOption='USER_ENTERED',
                                insertDataOption='INSERT_ROWS',
                                body=body
                            ).execute()

                            self.logger.info(f"'{sheet_name}' 시트 저장 완료. {result.get('updates').get('updatedCells')} 셀 추가.")
                        else:
                            self.logger.info(f"'{sheet_name}' 시트에 새로운 데이터가 없습니다. 저장하지 않습니다.")
                        
                    except HttpError as err:
                        self.logger.error(f"Google Sheets '{sheet_name}' 업로드 실패: {err}")
                        self.logger.error(f"오류 상세: {err.content}")
                        success = False
                    except Exception as e:
                        self.logger.error(f"오류: '{sheet_name}' 시트 업로드 실패. 상세: {e}")
                        success = False
                
                if i + BATCH_SIZE_FOR_PROCESSING < total_items:
                    self.logger.info(f"\n--- 저장 배치 #{i // BATCH_SIZE_FOR_PROCESSING + 1} 완료. {BATCH_DELAY_SECONDS}초 대기합니다. ---")
                    time.sleep(BATCH_DELAY_SECONDS)
            
            if success:
                self.logger.info("모든 배치 작업이 성공적으로 완료되었습니다.")
        
        elif isinstance(data_to_save, pd.DataFrame):
            # 통합 데이터의 경우 'Sheet1'에 저장
            sheet_name = 'Sheet1'
            try:
                self.logger.info(f"스프레드시트에 통합 데이터({sheet_name})를 추가합니다.")
                
                # DataFrame의 NaN 값을 처리 (API 오류 방지)
                df_to_upload = data_to_save.copy()
                df_to_upload = df_to_upload.replace({float('nan'): None})
                
                # 시트가 비어있는지 확인하여 헤더 포함 여부를 결정
                range_to_check = f"'{sheet_name}'!A1"
                result = self.sheets_service.spreadsheets().values().get(
                    spreadsheetId=spreadsheet_id, range=range_to_check).execute()

                if not result.get('values', []):
                    values_to_append = [df_to_upload.columns.tolist()] + df_to_upload.values.tolist()
                    self.logger.info(f"시트 '{sheet_name}'에 헤더와 데이터를 모두 추가합니다.")
                else:
                    # 시트에 데이터가 있으면 마지막 날짜를 확인하고 새로운 데이터만 추가
                    self.logger.info(f"시트 '{sheet_name}'에 데이터가 있습니다. 최신 날짜를 확인하고 중복을 방지합니다.")
                    existing_values_result = self.sheets_service.spreadsheets().values().get(
                        spreadsheetId=spreadsheet_id, range=f"'{sheet_name}'!A:A").execute()
                    
                    # 날짜 컬럼을 기준으로 중복 확인
                    date_column_name = df_to_upload.columns[0]
                    existing_dates_str = [row[0] for row in existing_values_result.get('values', []) if row and row[0] != date_column_name]
                    
                    try:
                        last_date_str = existing_dates_str[-1]
                        last_sheet_date = datetime.strptime(last_date_str, '%Y-%m-%d').date()
                        
                        df_to_upload['Date'] = pd.to_datetime(df_to_upload[date_column_name]).dt.date
                        new_rows_df = df_to_upload[df_to_upload['Date'] > last_sheet_date]
                        new_rows_df = new_rows_df.drop('Date', axis=1) # 임시로 생성한 Date 컬럼 삭제
                        values_to_append = new_rows_df.values.tolist()
                        
                    except (IndexError, ValueError) as e:
                        self.logger.warning(f"기존 날짜 데이터 처리 중 오류 발생: {e}. 모든 데이터를 추가합니다.")
                        values_to_append = df_to_upload.values.tolist()
                
                # 'if not values_to_append' 대신 명확한 if 블록을 사용하여 코드 흐름을 개선
                if values_to_append:
                    self.logger.info(f"'{sheet_name}' 시트에 새로운 데이터 {len(values_to_append)}개가 있습니다. 저장합니다.")
                    # 데이터 추가 (append)
                    body = {'values': values_to_append}
                    
                    result = self.sheets_service.spreadsheets().values().append(
                        spreadsheetId=spreadsheet_id,
                        range=f"'{sheet_name}'",
                        valueInputOption='USER_ENTERED',
                        insertDataOption='INSERT_ROWS',
                        body=body
                    ).execute()

                    self.logger.info(f"'{sheet_name}' 시트에 데이터 추가 완료. {result.get('updates').get('updatedCells')} 셀 추가.")
                else:
                     self.logger.info(f"'{sheet_name}' 시트에 새로운 데이터가 없습니다. 저장하지 않습니다.")
            
            except HttpError as err:
                self.logger.error(f"Google Sheets '{sheet_name}' 업로드 실패: {err}")
                self.logger.error(f"오류 상세: {err.content}")
                success = False
            except Exception as e:
                self.logger.error(f"알 수 없는 오류로 Google Sheets '{sheet_name}' 업로드 실패: {e}")
                success = False
        else:
            self.logger.error(f"지원하지 않는 데이터 형식입니다: {type(data_to_save)}")
            success = False

        return success


# --- 서비스 연결 함수 ---
def connect_to_services():
    """
    모든 외부 서비스를 연결합니다.
    연결 성공 시 핸들러 객체를, 실패 시 None을 반환합니다.
    """
    kiwoom_handler = None
    google_handler = None

    # 키움 REST API 연결 시도
    logger.info("--- 키움증권 REST API 토큰 발급 시도 ---")
    kiwoom_app_key = AppConfig.KIWOOM_REST_APP_KEY
    kiwoom_secret_key = AppConfig.KIWOOM_REST_SECRET_KEY

    # .env 파일에 키가 올바르게 설정되었는지 확인
    if not kiwoom_app_key or kiwoom_app_key == "YOUR_KIWOOM_REST_APP_KEY":
        logger.error("키움 REST API 키가 .env 파일에 올바르게 설정되지 않았습니다.")
    else:
        # 1차 시도: 'real' 모드로 연결
        logger.info("\n--- 'real' 모드로 KiwoomRESTAPIHandler 초기화 및 토큰 발급 시도 ---")
        kiwoom_handler = KiwoomRESTAPIHandler(kiwoom_app_key, kiwoom_secret_key, api_mode='real')
        
        # try-except 블록을 사용하여 토큰 발급 실패를 더 안전하게 처리
        try:
            if not kiwoom_handler.get_access_token():
                logger.warning("\n--- 'real' 모드 토큰 발급 실패. 'virtual' 모드로 재시도 ---")
                
                # 2차 시도: 'virtual' 모드로 연결
                kiwoom_handler = KiwoomRESTAPIHandler(kiwoom_app_key, kiwoom_secret_key, api_mode='virtual')
                if not kiwoom_handler.get_access_token():
                    logger.error("키움 REST API 토큰 발급에 최종 실패했습니다. 키와 모드를 확인해 주세요.")
                    kiwoom_handler = None
                else:
                    logger.info("키움 REST API 'virtual' 모드 연결 성공")
            else:
                logger.info("키움 REST API 'real' 모드 연결 성공")
        except Exception as e:
            logger.error(f"키움 REST API 연결 중 예외 발생: {e}")
            kiwoom_handler = None

    # Google API 연결 시도
    logger.info("\n--- Google Sheets & Drive API 연결 시도 ---")
    google_handler = GoogleSheetAndDriveHandler(scopes=['https://www.googleapis.com/auth/spreadsheets', 'https://www.googleapis.com/auth/drive'])
    
    # try-except로 인증 실패 처리
    if not google_handler.authenticate():
        logger.error("Google Sheets & Drive API 연결에 실패했습니다.")
        google_handler = None

    return kiwoom_handler, google_handler

# --- 환경 변수 초기화 함수 ---
def init_env():
    """초기 디렉터리를 생성하고 환경 변수 로드 상태를 확인합니다."""
    # BASE_PATH가 유효한지 확인합니다.
    if not os.path.exists(AppConfig.BASE_PATH):
        logger.error(f"BASE_PATH '{AppConfig.BASE_PATH}'가 존재하지 않습니다.")
        return False
    
    try:
        stock_lists_path = os.path.join(AppConfig.BASE_PATH, 'stock_lists')
        logs_path = os.path.join(AppConfig.BASE_PATH, 'logs')
        
        # exist_ok=True를 사용하여 디렉터리가 이미 존재해도 에러가 발생하지 않도록 함
        os.makedirs(stock_lists_path, exist_ok=True)
        os.makedirs(logs_path, exist_ok=True)
        
        logger.info(f"기본 디렉터리 생성 완료: '{stock_lists_path}' 및 '{logs_path}'")
        return True
    except OSError as e:
        logger.error(f"디렉터리 생성 중 오류 발생: {e}")
        return False
    
# --- 기초 데이터 수집 ---

def find_latest_note(service, folder_id):
    """
    지정된 Google Drive 폴더에서 오늘 날짜의 'NOTEBOOK_JANGJEON' 파일을 찾고,
    없을 경우 가장 최근에 생성된 파일을 찾습니다.
    """
    if not service or not folder_id:
        logging.error("Google Drive 서비스 또는 폴더 ID가 유효하지 않습니다.")
        return None, None
        
    today_str = datetime.now().strftime('%Y-%m-%d')
    # 폴더 내에서 파일 이름에 'NOTEBOOK_JANGJEON'이 포함된 파일을 검색
    query = f"'{folder_id}' in parents and name contains 'NOTEBOOK_JANGJEON'"
    
    try:
        results = service.files().list(
            q=query,
            pageSize=10,  # 최신 파일 몇 개만 확인하도록 페이지 크기 설정
            fields="nextPageToken, files(id, name, createdTime)",
            orderBy="createdTime desc" # 최신 파일 순으로 정렬
        ).execute()
        
        files = results.get('files', [])
        
        if not files:
            logging.warning("장전 노트 파일이 발견되지 않았습니다.")
            return None, None
        
        # 1. 먼저 오늘 날짜의 파일이 있는지 확인
        for file in files:
            if today_str in file['name']:
                logging.info(f"오늘 날짜의 장전 노트 파일({file['name']})을 찾았습니다.")
                return file['id'], file['name']
        
        # 2. 오늘 날짜의 파일이 없다면, 가장 최신 파일을 반환
        latest_file = files[0]
        logging.warning(f"오늘 날짜의 파일이 없습니다. 최신 파일({latest_file['name']})을 사용합니다.")
        return latest_file['id'], latest_file['name']
        
    except HttpError as error:
        logging.error(f"Google Drive API 오류: {error}")
        return None

def download_note_content(service, file_id, file_name):
    """
    파일 ID를 사용하여 Google Drive에서 파일의 텍스트 콘텐츠를 다운로드합니다.
    Google Docs 파일은 일반 텍스트로 변환하여 다운로드합니다.
    """
    if not service or not file_id:
        logging.error("유효한 Google Drive 서비스 또는 파일 ID가 제공되지 않았습니다.")
        return None
    
    try:
        # 파일 메타데이터 가져오기
        file = service.files().get(fileId=file_id, fields='name, mimeType').execute()
        mime_type = file.get('mimeType')
        content_bytes = None
        
        # MIME 타입에 따라 적절한 다운로드 메서드 선택
        if mime_type.startswith('application/vnd.google-apps.'):
            logging.info(f"'{file_name}'은(는) Google Docs 파일입니다. 다운로드를 위해 텍스트로 변환합니다.")
            request = service.files().export_media(fileId=file_id, mimeType='text/plain')
            content_bytes = request.execute()
        elif 'text/plain' in mime_type:
            logging.info(f"'{file_name}'은(는) 텍스트 파일입니다. 다운로드합니다.")
            request = service.files().get_media(fileId=file_id)
            content_bytes = request.execute()
        else:
            logging.error(f"지원되지 않는 파일 형식입니다: {mime_type}")
            return None

        # 다운로드한 바이트 데이터를 UTF-8 문자열로 디코딩
        content = content_bytes.decode('utf-8').lstrip('\ufeff')
        logging.info(f"파일 콘텐츠 다운로드 완료: {file['name']}")
        return content

    except HttpError as error:
        logging.error(f"파일 다운로드 오류: {error}")
        return None
    

def parse_note_content(note_text):
    """
    메모 텍스트에서 모든 주요 섹션(1, 2, 3)과 종목 리스트(4)를 추출합니다.
    """
    parsed_sections = {}
    tickers_from_note = []
    tickers_by_detail = {}
    
    # 1. '4. 종목명 리스트' 섹션에서 종목 리스트를 추출합니다.
    list_section_pattern = re.compile(r'##\s*4\.\s*종목명\s*리스트\s*\n(.*?)(?=\n##|\Z)', re.DOTALL)
    list_matches = list_section_pattern.search(note_text)
    
    if list_matches:
        tickers_str = list_matches.group(1).strip()
        tickers_from_note = [t.strip() for t in re.split(r'[,/\s]+', tickers_str) if t.strip()]
    
    # 2. 모든 섹션을 추출합니다.
    section_pattern = re.compile(r'##\s*(.*?)\s*\n(.*?)(?=\n##|\Z)', re.DOTALL)
    matches = section_pattern.finditer(note_text)
    
    for match in matches:
        title = match.group(1).strip()
        content = match.group(2).strip()
        parsed_sections[title] = content
    
    # 3. '2. 국내 코스피·코스닥 관련 종목 추천' 섹션의 콘텐츠를 각 종목별로 분리합니다.
    if '2. 국내 코스피·코스닥 관련 종목 추천' in parsed_sections and tickers_from_note:
        recommendation_content = parsed_sections['2. 국내 코스피·코스닥 관련 종목 추천']
        
        # 종목 이름을 기준으로 텍스트를 나눕니다.
        ticker_pattern = '|'.join(re.escape(t) for t in tickers_from_note)
        split_content = re.split(fr'(\*\*(?:{ticker_pattern})\*\*)', recommendation_content)
        
        current_ticker = None
        for item in split_content:
            item = item.strip()
            if not item:
                continue
            
            match = re.search(r'\*\*([^\*]+)\*\*', item)
            if match and match.group(1) in tickers_from_note:
                current_ticker = match.group(1)
                tickers_by_detail[current_ticker] = item
            elif current_ticker:
                tickers_by_detail[current_ticker] += "\n" + item
    
    logging.info(f"추출된 섹션: {list(parsed_sections.keys())}")
    logging.info(f"추출된 종목명: {list(tickers_by_detail.keys())}")
    
    return parsed_sections, tickers_by_detail, tickers_from_note


def update_stock_list_from_fdr():
    """
    FinanceDataReader를 사용하여 KRX 종목 리스트를 가져오고 로컬 캐시 파일에 저장합니다.
    이 함수는 코스피(KOSPI)와 코스닥(KOSDAQ) 종목을 모두 포함합니다.
    """
    file_path = os.path.join(BASE_PATH, 'stock_lists', 'stock_list.json')

    try:
        # FinanceDataReader를 사용하여 전체 KRX 종목 리스트를 가져옵니다.
        df_krx = fdr.StockListing('KRX')
        
        # 종목명, 종목 코드, 시장 정보를 딕셔너리로 변환합니다.
        # 시장 정보(Market)를 포함하여 나중에 yfinance 심볼을 정확히 생성할 수 있습니다.
        stock_list = df_krx.set_index('Name')[['Code', 'Market']].to_dict('index')

        if not stock_list:
            raise ValueError("FinanceDataReader에서 종목 리스트를 가져오는 데 실패했습니다.")
            
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(stock_list, f, ensure_ascii=False, indent=4)
            
        logging.info("FinanceDataReader를 통해 KRX 종목 리스트 캐시가 성공적으로 업데이트되었습니다.")
        return stock_list
        
    except (ValueError, Exception) as e:
        logging.error(f"FinanceDataReader를 사용한 종목 리스트 업데이트 중 오류가 발생했습니다: {e}")
        # 오류 발생 시, 기존 캐시 파일이 있다면 사용합니다.
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                stock_list = json.load(f)
            logging.warning("업데이트에 실패했습니다. 기존 캐시 파일을 사용합니다.")
            return stock_list
        logging.error("사용할 기존 캐시 파일이 없습니다. 종목 리스트를 가져올 수 없습니다.")
        return {}


def map_tickers_to_symbols(tickers, stock_list):
    """
    메모에서 추출된 종목명 리스트를 yfinance에 필요한 종목 코드로 매핑합니다.
    코스피(.KS)와 코스닥(.KQ)을 구분하여 정확한 심볼을 생성합니다.
    
    인자:
        tickers (list): 메모에서 추출된 종목명 리스트.
        stock_list (dict): 종목명(Name)을 키로, 종목 코드(Code)와 시장(Market)을 값으로 매핑하는 딕셔너리.
    반환:
        tuple: (종목명과 yfinance 심볼을 매핑하는 딕셔너리, 매핑에 실패한 종목명 리스트).
    """
    stock_symbols_map = {}
    unmapped_tickers = [] # 매핑에 실패한 종목들을 저장할 리스트
    
    for ticker in tickers:
        stock_info = stock_list.get(ticker)
        
        if stock_info and 'Code' in stock_info and 'Market' in stock_info:
            code = stock_info['Code']
            market = stock_info['Market']
            
            try:
                # yfinance 심볼을 생성합니다.
                # 'KOSPI'는 '.KS', 'KOSDAQ'은 '.KQ' 접미사를 사용합니다.
                if market == 'KOSPI':
                    symbol = f"{int(code):06d}.KS"
                elif market == 'KOSDAQ':
                    symbol = f"{int(code):06d}.KQ"
                else:
                    logging.warning(f"알 수 없는 시장 정보 '{market}'입니다. 건너뜁니다.")
                    symbol = None
                
                if symbol:
                    stock_symbols_map[ticker] = symbol
                    logging.info(f"'{ticker}'가 '{symbol}'로 매핑되었습니다.")
                else:
                    stock_symbols_map[ticker] = None
                    unmapped_tickers.append(ticker) # 매핑 실패 시 추가
                    
            except (ValueError, TypeError) as e:
                logging.warning(f"'{ticker}'의 코드 '{code}'을(를) 숫자로 변환할 수 없습니다. 건너뜁니다. 오류: {e}")
                stock_symbols_map[ticker] = None
                unmapped_tickers.append(ticker) # 매핑 실패 시 추가
        else:
            logging.warning(f"'{ticker}'에 대한 종목 코드 또는 시장 정보를 찾을 수 없습니다. 건너뜁니다.")
            stock_symbols_map[ticker] = None
            unmapped_tickers.append(ticker) # 매핑 실패 시 추가
    
    return stock_symbols_map, unmapped_tickers # 매핑 실패 종목 리스트도 함께 반환


# --- 4. 주식 기본 데이터 수집 (yfinance) ---
def get_stock_data_batches(symbols_to_process: list, period: str = "3y", interval: str = "1d") -> dict:
    """
    yfinance를 사용하여 종목의 과거 가격 데이터를 가져옵니다.
    네트워크 오류를 위한 재시도 로직을 포함합니다.
    """
    logger.info(f"\n--- 4단계: yfinance 데이터 수집 시작 ({len(symbols_to_process)}개 종목) ---")
    all_stock_data = {}
    
    if not symbols_to_process:
        logger.warning("처리할 종목 리스트가 비어 있습니다. 4단계를 건너뜁니다.")
        return all_stock_data

    retries = 3
    delay = 5  # 초 단위
    
    while retries > 0:
        try:
            data = yf.download(
                symbols_to_process,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=True
            )
            
            if data.empty:
                logger.warning("yfinance 다운로드 결과가 비어 있습니다.")
                break

            for symbol in symbols_to_process:
                if len(symbols_to_process) == 1:
                    stock_df = data.copy()
                else:
                    stock_df = data.loc[:, (slice(None), symbol)].copy()
                    stock_df.columns = stock_df.columns.droplevel(1)

                if not stock_df.empty:
                    # 명시적으로 날짜를 컬럼으로 변환
                    stock_df.reset_index(inplace=True)
                    stock_df.rename(columns={'index': 'Date'}, inplace=True)
                    all_stock_data[symbol] = stock_df
                    logger.info(f"'{symbol}'의 데이터가 성공적으로 수집되었습니다.")
                else:
                    logger.warning(f"'{symbol}'에 대한 데이터가 없습니다. 건너뜁니다.")
            
            # 성공 시 루프를 종료합니다.
            break
            
        except Exception as e:
            logger.error(f"yfinance 데이터 다운로드 중 오류가 발생했습니다: {e}")
            retries -= 1
            if retries > 0:
                logger.warning(f"{delay}초 후에 재시도합니다. (남은 시도 횟수: {retries})")
                time.sleep(delay)
                delay *= 2 # 지수 백오프
            else:
                logger.error("모든 재시도 시도가 소진되었습니다. 4단계에 실패했습니다.")
                return {} # 실패 시 빈 딕셔너리 반환
    
    logger.info("\n--- 4단계 완료: 모든 종목 데이터 수집 완료 ---")
    return all_stock_data

# --- 5. 기술적 지표 생성 ---
def calculate_indicators(price_data: dict) -> dict:
    """
    각 종목의 가격 데이터프레임에 기술적 지표(MA, RSI, MACD 등)와 새로운 특징을 추가합니다.
    (수정) GARCH 변동성 지표를 추가합니다.
    """
    logger.info("\n--- 5단계: 기술적 지표 생성 시작 ---")
    
    technical_indicators = {}
    
    if not price_data:
        logger.warning("지표를 계산할 가격 데이터가 없습니다. 5단계를 건너뜁니다.")
        return technical_indicators
        
    for symbol, df in price_data.items():
        processed_df = df.copy()

        if processed_df.empty:
            logger.warning(f"'{symbol}'의 데이터가 비어 있습니다. 지표 계산을 건너뜁니다.")
            continue
            
        try:
            # 이동 평균(MA) 계산
            processed_df['MA_5'] = processed_df['Close'].rolling(window=5).mean()
            processed_df['MA_10'] = processed_df['Close'].rolling(window=10).mean()
            processed_df['MA_20'] = processed_df['Close'].rolling(window=20).mean()
            processed_df['MA_30'] = processed_df['Close'].rolling(window=30).mean()
            processed_df['MA_60'] = processed_df['Close'].rolling(window=60).mean()
            processed_df['MA_120'] = processed_df['Close'].rolling(window=120).mean()
            processed_df['MA_240'] = processed_df['Close'].rolling(window=240).mean()

            # RSI(상대 강도 지수) 계산
            delta = processed_df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).fillna(0)
            loss = (-delta.where(delta < 0, 0)).fillna(0)
            avg_gain = gain.ewm(com=13, adjust=False).mean()
            avg_loss = loss.ewm(com=13, adjust=False).mean()
            rs = avg_gain / avg_loss
            processed_df['RSI'] = 100 - (100 / (1 + rs))
            
            # MACD(이동 평균 수렴/발산) 계산
            exp1 = processed_df['Close'].ewm(span=12, adjust=False).mean()
            exp2 = processed_df['Close'].ewm(span=26, adjust=False).mean()
            processed_df['MACD'] = exp1 - exp2
            processed_df['Signal_Line'] = processed_df['MACD'].ewm(span=9, adjust=False).mean()
            
            # 볼린저 밴드 계산
            window = 20
            processed_df['Bollinger_MA'] = processed_df['Close'].rolling(window=window).mean()
            processed_df['Bollinger_STD'] = processed_df['Close'].rolling(window=window).std()
            processed_df['Bollinger_Upper'] = processed_df['Bollinger_MA'] + (processed_df['Bollinger_STD'] * 2)
            processed_df['Bollinger_Lower'] = processed_df['Bollinger_MA'] - (processed_df['Bollinger_STD'] * 2)

            # 스토캐스틱 오실레이터 계산
            period = 14
            processed_df['Low_14'] = processed_df['Low'].rolling(window=period).min()
            processed_df['High_14'] = processed_df['High'].rolling(window=period).max()
            processed_df['%K'] = 100 * ((processed_df['Close'] - processed_df['Low_14']) / (processed_df['High_14'] - processed_df['Low_14']))
            processed_df['%D'] = processed_df['%K'].rolling(window=3).mean()

            # 엔벨로프(20일 MA, 5% 편차 기준) 계산
            deviation = 0.05
            processed_df['Envelope_Upper'] = processed_df['MA_20'] * (1 + deviation)
            processed_df['Envelope_Lower'] = processed_df['MA_20'] * (1 - deviation)

            # OBV(On-Balance Volume) 계산
            volume_change = processed_df['Close'].diff().apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0)) * processed_df['Volume']
            processed_df['OBV'] = volume_change.cumsum()
            
            # GARCH 변동성 계산
            returns = processed_df['Close'].pct_change(fill_method=None).dropna() * 100 # GARCH는 백분율 수익률을 사용하는 것이 일반적
            if len(returns) > 20: # 최소 데이터 길이 확인
                garch_model = arch_model(returns, vol='Garch', p=1, q=1, dist='Normal')
                res = garch_model.fit(disp='off')
                processed_df['garch_volatility'] = res.conditional_volatility
            else:
                processed_df['garch_volatility'] = np.nan

            # 새로운 특징(Feature) 추가
            processed_df['Daily_Volatility'] = (processed_df['High'] - processed_df['Low']) / processed_df['Low']
            processed_df['Price_MA20_Deviation'] = (processed_df['Close'] - processed_df['MA_20']) / processed_df['MA_20']
            processed_df['OBV_10'] = processed_df['OBV'].rolling(window=10).mean()
            
            technical_indicators[symbol] = processed_df
            logger.info(f"'{symbol}'에 대한 기술적 지표가 계산되었습니다.")
            
        except Exception as e:
            logger.error(f"'{symbol}'의 지표 계산 중 오류가 발생했습니다: {e}")
            
    logger.info("\n--- 5단계 완료: 모든 종목에 대한 기술적 지표가 생성되었습니다. ---")
    return technical_indicators

# --- 5.5. 거래 신호 생성 (훈련 데이터셋을 위한 레이블링) ---
def generate_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    다음 날 종가가 오르는지 여부에 따라 레이블(1: 상승, 0: 하락/보합)을 생성합니다.
    """
    if df.empty:
        logger.warning("레이블을 생성할 데이터프레임이 비어 있습니다.")
        return df
    
    # 다음 날 종가가 현재 종가보다 높으면 1, 그렇지 않으면 0 (하락/보합)
    df['Label'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    # 다음 날 데이터가 없는 마지막 행을 제거합니다.
    return df.iloc[:-1].copy()

# --- 6. 머신러닝/딥러닝 + 하이브리드 방법 시작 (LightGBM) ---
def prepare_data_for_ml(technical_indicators: dict, stock_symbols_map: dict) -> tuple:
    """
    머신러닝 모델 훈련을 위한 데이터셋을 준비합니다.
    (수정) 데이터 누수 방지를 위해 감성 점수 로직을 제거하고, 예측 단계에서 처리하도록 변경합니다.
    """
    logger.info("\n--- 6단계: 머신러닝 모델 훈련을 위한 데이터 준비 시작 ---")
    
    combined_df = pd.DataFrame()
    # 종목 심볼을 이름으로 다시 매핑하기 위한 역방향 맵 생성
    symbol_to_name_map = {v: k for k, v in stock_symbols_map.items()}
    
    for symbol, df in technical_indicators.items():
        ticker_name = symbol_to_name_map.get(symbol)
        if not ticker_name:
            logger.warning(f"심볼 '{symbol}'에 해당하는 종목명을 찾을 수 없습니다. 건너뜁니다.")
            continue

        df['Ticker'] = ticker_name  # Ticker 컬럼에 종목명 저장
        
        labeled_df = generate_labels(df)
        combined_df = pd.concat([combined_df, labeled_df])
        
    features = [
        'MA_5', 'MA_10', 'MA_20', 'MA_30', 'MA_60', 'RSI', 'MACD', 'Signal_Line',
        'Bollinger_Upper', 'Bollinger_Lower', '%K', '%D', 'OBV',
        'Daily_Volatility', 'Price_MA20_Deviation', 'OBV_10', 'garch_volatility'
    ]
    
    combined_df.dropna(subset=features, inplace=True)
    
    if combined_df.empty:
        logger.warning("결합된 데이터프레임이 비어 있어 ML 훈련을 진행할 수 없습니다.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), []

    X = combined_df[features]
    y = combined_df['Label']
    
    logger.info(f"훈련 데이터셋이 준비되었습니다. 특징: {features}")
    # 훈련에 사용된 특징 리스트도 함께 반환
    return X, y, combined_df, features

def calculate_sentiment_score(ticker_name, tickers_by_detail):
    note_text = tickers_by_detail.get(ticker_name, "")
    score = 0
    if note_text:
        positive_keywords = ["상승", "성장", "강세", "호조", "수혜", "기대", "긍정", "확대", "증가", "개발"]
        negative_keywords = ["하락", "부진", "약세", "우려", "리스크", "하회", "축소", "감소", "둔화", "악재"]
        text = note_text.lower()
        score += sum(1 for keyword in positive_keywords if keyword in text)
        score -= sum(1 for keyword in negative_keywords if keyword in text)
    return score

def train_and_predict_with_lightgbm(X: pd.DataFrame, y: pd.Series, combined_df: pd.DataFrame, features: list, tickers_by_detail: dict) -> dict:
    """
    GridSearchCV를 사용하여 LightGBM 모델을 훈련시키고, 기술적 분석과 감성 점수를 결합하여 최종 추천을 생성합니다.
    """
    logger.info("\n--- GridSearchCV를 사용한 LightGBM 모델 훈련 및 예측 시작 ---")
    
    if X.empty or y.empty:
        logger.warning("훈련 데이터가 비어 있어 모델 훈련 및 예측을 수행할 수 없습니다.")
        return {}
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    model = lgb.LGBMClassifier(random_state=42)

    param_grid = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1],
        'num_leaves': [31, 50, 70],
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring='accuracy',
        cv=cv,
        verbose=1,
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    
    logger.info(f"GridSearchCV에 의해 발견된 최적의 하이퍼파라미터: {best_params}")
    
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    logger.info(f"최적 모델의 테스트 데이터셋 정확도: {accuracy:.4f}")
    
    latest_data = combined_df.groupby('Ticker').tail(1).copy()
    
    if latest_data.empty:
        logger.warning("예측에 사용할 수 있는 최신 데이터가 없습니다.")
        return {}
        
    latest_X = latest_data[features]
    
    predictions = best_model.predict(latest_X)
    
    latest_data['Predicted_Label'] = predictions
    
    # --- 감성 점수 계산 및 최종 추천 로직 ---
    latest_data['Sentiment_Score'] = latest_data['Ticker'].apply(lambda x: calculate_sentiment_score(x, tickers_by_detail))
    
    recommendations = {}
    for index, row in latest_data.iterrows():
        ticker_name = row['Ticker']
        predicted_label = row['Predicted_Label']
        sentiment_score = row['Sentiment_Score']
        
        # 최종 결정: 모델이 '매수'를 예측하고, 감성 점수가 0 이상일 때만 '매수' 추천
        if predicted_label == 1 and sentiment_score >= 0:
            final_recommendation = "매수"
        else:
            final_recommendation = "관망"
        
        recommendations[ticker_name] = final_recommendation
        
        logger.info(f"'{ticker_name}'에 대한 예측 결과: {final_recommendation} (모델 예측: {predicted_label}, 감성 점수: {sentiment_score})")
        
    return recommendations


def run_backtest(recommendations: dict, all_stock_data: dict, combined_df: pd.DataFrame, stock_symbols_map: dict, hold_days: int = 5):
    """
    모델의 추천 신호를 기반으로 간단한 백테스트를 수행합니다.
    :param recommendations: 모델의 최종 추천 딕셔너리 (key: 종목명, value: '매수'/'관망')
    :param all_stock_data: 모든 종목의 원본 가격 데이터 딕셔너리
    :param combined_df: 모든 종목의 기술적 지표 및 레이블이 포함된 통합 DataFrame
    :param stock_symbols_map: 종목명과 심볼을 매핑하는 딕셔너리
    :param hold_days: 가상 거래 시 보유 기간 (일)
    """
    logger.info(f"\n--- 8단계: {hold_days}일 보유 기준 백테스트 시작 ---")
    
    buy_signals = [ticker for ticker, signal in recommendations.items() if signal == "매수"]
    
    if not buy_signals:
        logger.warning("백테스트를 진행할 '매수' 추천 종목이 없습니다.")
        return

    trade_results = []
    for ticker_name in buy_signals:
        # (수정) 종목명으로 심볼을 올바르게 조회합니다.
        symbol = stock_symbols_map.get(ticker_name)
        if not symbol or symbol not in all_stock_data:
            logger.warning(f"'{ticker_name}'에 대한 심볼 또는 가격 데이터를 찾을 수 없어 백테스트를 건너뜁니다.")
            continue

        # (수정) 예측 날짜를 'Date' 컬럼에서 가져옵니다.
        prediction_date_rows = combined_df[combined_df['Ticker'] == ticker_name]
        if prediction_date_rows.empty:
            logger.warning(f"'{ticker_name}'에 대한 예측 날짜를 찾을 수 없습니다.")
            continue
        prediction_date = prediction_date_rows['Date'].max()
        
        price_df = all_stock_data[symbol]
        price_df['Date'] = pd.to_datetime(price_df['Date'])
        
        trade_dates = price_df[price_df['Date'] > prediction_date].copy()
        
        if len(trade_dates) < 1:
            logger.warning(f"'{ticker_name}'의 예측일 이후 거래 데이터가 없어 매수할 수 없습니다.")
            continue
            
        buy_date_row = trade_dates.iloc[0]
        buy_price = buy_date_row['Open']
        
        if len(trade_dates) < hold_days + 1:
            logger.warning(f"'{ticker_name}'의 보유 기간({hold_days}일)이 충분하지 않아 마지막 날에 매도합니다.")
            sell_date_row = trade_dates.iloc[-1]
        else:
            sell_date_row = trade_dates.iloc[hold_days]
            
        sell_price = sell_date_row['Close']
        
        if pd.isna(buy_price) or pd.isna(sell_price):
            logger.warning(f"'{ticker_name}'의 매수 또는 매도 가격이 유효하지 않아 거래를 건너뜁니다.")
            continue

        trade_return = (sell_price - buy_price) / buy_price
        trade_results.append({
            'Ticker': ticker_name,
            'Buy_Date': buy_date_row['Date'].strftime('%Y-%m-%d'),
            'Buy_Price': buy_price,
            'Sell_Date': sell_date_row['Date'].strftime('%Y-%m-%d'),
            'Sell_Price': sell_price,
            'Return': trade_return
        })

    if not trade_results:
        logger.info("백테스트를 수행할 거래가 없습니다.")
        return

    results_df = pd.DataFrame(trade_results)
    wins = results_df[results_df['Return'] > 0]
    win_rate = len(wins) / len(results_df) if len(results_df) > 0 else 0
    avg_return = results_df['Return'].mean()
    total_return = (1 + results_df['Return']).prod() - 1

    logger.info("\n--- 백테스트 결과 요약 ---")
    logger.info(f"총 거래 수: {len(results_df)}")
    logger.info(f"승률: {win_rate:.2%}")
    logger.info(f"평균 수익률 (산술): {avg_return:.2%}")
    logger.info(f"총 수익률 (기하): {total_return:.2%}")
    logger.info("\n--- 개별 거래 내역 ---")
    logger.info(results_df.to_string())

def generate_comprehensive_report(
    parsed_sections: dict,
    recommendations: dict,
    all_stock_data: dict,
    stock_symbols_map: dict,
    google_handler,
    report_template_path: str,
    output_folder_path: str,
    tickers_by_detail: dict
) -> str:
    """
    Generates a comprehensive stock analysis report in Markdown format using Gemini AI.
    """
    logger.info("\n--- 7단계: 종합 주식 분석 보고서 생성 시작 ---")

    try:
        with open(report_template_path, 'r', encoding='utf-8') as f:
            report_template = f.read()
    except FileNotFoundError:
        logger.error(f"보고서 템플릿 파일을 찾을 수 없습니다: {report_template_path}")
        return None

    # Initialize Gemini model
    model = genai.GenerativeModel('gemini-pro')

    # --- 1. 시장 요약 ---
    market_summary_prompt = f"""
    다음은 2025년 8월 21일~22일 주식 추천을 위한 헤드라인 및 미국/중국 증시 분석 내용입니다.
    이 내용을 바탕으로 '시장 요약' 섹션을 작성해주세요.
    핵심적인 시장 동향, 주요 이슈, 해외 증시 영향을 간결하게 요약해야 합니다.
    ---
    {parsed_sections.get('1. 헤드라인 및 미국/중국 증시 분석', '')}
    ---
    시장 요약:
    """
    try:
        market_summary_response = model.generate_content(market_summary_prompt)
        market_summary = market_summary_response.text.strip()
    except Exception as e:
        logger.error(f"Gemini 시장 요약 생성 중 오류 발생: {e}")
        market_summary = "시장 요약 생성에 실패했습니다."

    report_content = report_template.replace("📑 종합 주식 분석 보고서 (YYYY-MM-DD)", f"📑 종합 주식 분석 보고서 ({datetime.now().strftime('%Y-%m-%d')})")
    report_content = report_content.replace("* **코스피 지수:** OOOOp (전일 대비 +X.X%)", "") # Placeholder, will be filled by Gemini or removed
    report_content = report_content.replace("* **코스닥 지수:** OOOOp (전일 대비 –X.X%)", "") # Placeholder
    report_content = report_content.replace("* **주요 업종 동향:** 반도체 강세 / 2차전지 약세 / 바이오 혼조", "") # Placeholder
    report_content = report_content.replace("* **해외 증시 영향:** 나스닥 상승, 환율 안정", "") # Placeholder
    report_content = report_content.replace("## 📌 시장 요약\n\n", f"## 📌 시장 요약\n\n{market_summary}\n\n")

    # --- 2. 당일 급등 예상 종목 (Short-term Momentum) & 3. 세력 매집 중 종목 (Mid-to-Long Term Potential) ---
    # Combine recommendations with detailed notes
    short_term_momentum = []
    mid_long_term_potential = []
    top_picks = [] # For Best 3

    # Filter '매수' recommendations
    buy_recommendations = {k: v for k, v in recommendations.items() if v == "매수"}

    # Sort by sentiment score (higher sentiment, higher potential for short-term)
    # This is a heuristic, can be refined
    sorted_buy_recs = sorted(buy_recommendations.items(), key=lambda item: calculate_sentiment_score(item[0], tickers_by_detail), reverse=True)

    # Heuristic: Top 2-3 by sentiment for short-term, next 2-3 for mid-long term
    # This needs to be more robust, perhaps based on actual ML prediction confidence or other factors
    # For now, let's just pick top N for short-term and next N for mid-long term
    num_short_term = min(2, len(sorted_buy_recs))
    num_mid_long_term = min(2, len(sorted_buy_recs) - num_short_term)

    for i in range(num_short_term):
        ticker_name = sorted_buy_recs[i][0]
        detail_note = parsed_sections.get('2. 국내 코스피·코스닥 관련 종목 추천', '') # Use the full section for context
        # Find the specific detail for this ticker
        ticker_detail_match = re.search(fr'{ticker_name}\s*/.*?제안 사유:\s*(.*?)(?=\n\n|\Z)', detail_note, re.DOTALL)
        reason = ticker_detail_match.group(1).strip() if ticker_detail_match else "제안 사유 없음."

        # Get latest technical indicators
        symbol = stock_symbols_map.get(ticker_name)
        if symbol and symbol in all_stock_data:
            latest_data = all_stock_data[symbol].iloc[-1]
            tech_info = f"RSI: {latest_data.get('RSI', 'N/A'):.2f}, MACD: {latest_data.get('MACD', 'N/A'):.2f}"
        else:
            tech_info = "기술적 지표 정보 없음."

        prompt = f"""
        다음 주식 종목 '{ticker_name}'에 대한 정보와 분석 결과입니다.
        이 정보를 바탕으로 '급등 요인'과 '기술적 지표'를 포함한 간결한 설명을 작성해주세요.
        ---
        제안 사유: {reason}
        기술적 지표: {tech_info}
        ---
        설명:
        """
        try:
            gemini_response = model.generate_content(prompt)
            description = gemini_response.text.strip()
        except Exception as e:
            logger.error(f"Gemini 종목 설명 생성 중 오류 발생: {e}")
            description = "설명 생성 실패."

        short_term_momentum.append(f"1. **{ticker_name} ({symbol})**\n\n   * {description}\n   * 전략: 🔼 단타 매수, 익절 목표 5~10%")

    for i in range(num_short_term, num_short_term + num_mid_long_term):
        ticker_name = sorted_buy_recs[i][0]
        detail_note = parsed_sections.get('2. 국내 코스피·코스닥 관련 종목 추천', '')
        ticker_detail_match = re.search(fr'{ticker_name}\s*/.*?제안 사유:\s*(.*?)(?=\n\n|\Z)', detail_note, re.DOTALL)
        reason = ticker_detail_match.group(1).strip() if ticker_detail_match else "제안 사유 없음."

        symbol = stock_symbols_map.get(ticker_name)
        if symbol and symbol in all_stock_data:
            latest_data = all_stock_data[symbol].iloc[-1]
            tech_info = f"MA_60: {latest_data.get('MA_60', 'N/A'):.2f}, Volume: {latest_data.get('Volume', 'N/A'):.0f}"
        else:
            tech_info = "기술적 지표 정보 없음."

        prompt = f"""
        다음 주식 종목 '{ticker_name}'에 대한 정보와 분석 결과입니다.
        이 정보를 바탕으로 '세력 동향'과 '기술적 지표'를 포함한 간결한 설명을 작성해주세요.
        ---
        제안 사유: {reason}
        기술적 지표: {tech_info}
        ---
        설명:
        """
        try:
            gemini_response = model.generate_content(prompt)
            description = gemini_response.text.strip()
        except Exception as e:
            logger.error(f"Gemini 종목 설명 생성 중 오류 발생: {e}")
            description = "설명 생성 실패."

        mid_long_term_potential.append(f"1. **{ticker_name} ({symbol})**\n\n   * {description}\n   * 전략: 분할 매수, 3~6개월 보유")

    # --- 4. 추천 종목 Best 3 ---
    # Pick top 3 from buy recommendations (can be refined based on confidence, etc.)
    for i in range(min(3, len(sorted_buy_recs))):
        ticker_name = sorted_buy_recs[i][0]
        symbol = stock_symbols_map.get(ticker_name)
        top_picks.append(f"{i+1}. **{ticker_name} ({symbol})** – 🚀 단기 강세 + 세력 매수 동반") # Simplified for now

    report_content = report_content.replace("## 🚀 당일 급등 예상 종목 (Short-term Momentum)\n\n1. **\[종목명1] (\n코드])**\n\n   * 급등 요인: (예: 정책 수혜, 거래량 급증)\n   * 기술적 지표: RSI 72, MACD 골든크로스\n   * 전략: 🔼 단타 매수, 익절 목표 5\~10%\n\n2. **\[종목명2] (\n코드])**\n\n   * 급등 요인: (예: 신규 사업 발표, 외국인 강매수)\n   * 기술적 지표: 거래량 +200%, 20일선 돌파\n   * 전략: 단기 트레이딩 대응", "## 🚀 당일 급등 예상 종목 (Short-term Momentum)\n\n" + "\n\n".join(short_term_momentum))
    report_content = report_content.replace("## 🐂 세력 매집 중 종목 (Mid-to-Long Term Potential)\n\n1. **[종목명3] ([코드])**\n\n   * 세력 동향: 기관 순매수 지속 (+OO억)\n   * 기술적 지표: 장기 지지선 근처, 거래량 서서히 증가\n   * 전략: 분할 매수, 3\~6개월 보유\n\n2. **[종목명4] ([코드])**\n\n   * 세력 동향: 외국인 매수세 유입\n   * 기술적 지표: 60일선 돌파 시도\n   * 전략: 저점 분할 매수, 중기 보유", "## 🐂 세력 매집 중 종목 (Mid-to-Long Term Potential)\n\n" + "\n\n".join(mid_long_term_potential))
    report_content = report_content.replace("## 🏆 추천 종목 Best 3 (오늘의 Top Picks)\n\n1. **[종목명A] ([코드])** – 🚀 단기 강세 + 세력 매수 동반\n2. **[종목명B] ([코드])** – 안정적 매집 + 장기 성장 가능\n3. **[종목명C] ([코드])** – 단기 뉴스 모멘텀 + 기술적 강세", "## 🏆 추천 종목 Best 3 (오늘의 Top Picks)\n\n" + "\n".join(top_picks))

    # --- 5. 종목별 상세 분석 ---
    detailed_analysis_sections = []
    for ticker_name, recommendation_type in recommendations.items():
        symbol = stock_symbols_map.get(ticker_name)
        if not symbol:
            continue

        detail_note = parsed_sections.get('2. 국내 코스피·코스닥 관련 종목 추천', '')
        ticker_detail_match = re.search(fr'{ticker_name}\s*/.*?제안 사유:\s*(.*?)(?=\n\n|\Z)', detail_note, re.DOTALL)
        reason = ticker_detail_match.group(1).strip() if ticker_detail_match else "제안 사유 없음."

        latest_data = all_stock_data[symbol].iloc[-1] if symbol in all_stock_data else {}
        tech_analysis = f"RSI: {latest_data.get('RSI', 'N/A'):.2f}, MACD: {latest_data.get('MACD', 'N/A'):.2f}, MA_20: {latest_data.get('MA_20', 'N/A'):.2f}"

        ai_prediction_text = f"AI 예측: {recommendation_type} (모델 예측: {recommendation_type}, 감성 점수: {calculate_sentiment_score(ticker_name, tickers_by_detail)})"

        prompt = f"""
        주식 종목 '{ticker_name}' ({symbol})에 대한 상세 분석 보고서 섹션을 작성해주세요.
        다음 정보를 포함해야 합니다:
        - 기술적 분석 요약 (제공된 기술적 지표 사용)
        - 뉴스/심리 분석 (제공된 제안 사유 사용)
        - AI 예측 결과 (제공된 예측 결과 사용)
        - 전략 (매수/매도/보유 구간, 목표가, 손절가 등 구체적인 전략 제안)

        ---
        기술적 지표: {tech_analysis}
        뉴스/심리 제안 사유: {reason}
        AI 예측 결과: {ai_prediction_text}
        ---
        보고서 섹션:
        """
        try:
            gemini_response = model.generate_content(prompt)
            detailed_section = gemini_response.text.strip()
        except Exception as e:
            logger.error(f"Gemini 상세 분석 섹션 생성 중 오류 발생: {e}")
            detailed_section = "상세 분석 섹션 생성 실패."

        detailed_analysis_sections.append(f"### 🔎 {ticker_name} ({symbol})\n\n{detailed_section}")

    report_content = report_content.replace("## 📊 종목별 상세 분석\n\n### 🔎 [종목명A] ([코드])\n\n* **기술적 분석:** 단기 상승, RSI 60, MACD 골든크로스\n* **뉴스/심리:** 정부 지원 정책 호재, 외국인 매수세\n* **AI 예측:** 단기 상승 확률 70%, 예측 점수 +0.65 (신뢰도 80%)\n* **전략:** 매수 구간 00,000원 ~ 00,500원 / 목표가 00,000원 / 손절가 00,000원\n\n### 🔎 [종목명B] ([코드])\n\n(... 동일 구조 반복 ...)", "## 📊 종목별 상세 분석\n\n" + "\n\n".join(detailed_analysis_sections))

    # --- 6. 오늘의 결론 및 전략 ---
    conclusion_prompt = f"""
    오늘의 주식 분석 보고서 내용을 바탕으로 '오늘의 결론 및 전략' 섹션을 작성해주세요.
    단기 트레이딩, 중기 투자, 추천 Top 3에 대한 간결한 요약을 포함해야 합니다.
    ---
    {report_content}
    ---
    오늘의 결론 및 전략:
    """
    try:
        conclusion_response = model.generate_content(conclusion_prompt)
        conclusion = conclusion_response.text.strip()
    except Exception as e:
        logger.error(f"Gemini 결론 및 전략 생성 중 오류 발생: {e}")
        conclusion = "결론 및 전략 생성 실패."

    report_content = report_content.replace("## 📈 오늘의 결론 및 전략\n\n* **단기 트레이딩:** 🚀 급등 예상 종목 중심 (뉴스·수급 모멘텀)\n* **중기 투자:** 🐂 세력 매집 종목 분할 매수 권장\n* **추천 Top 3:** [A], [B], [C]", f"## 📈 오늘의 결론 및 전략\n\n{conclusion}")

    # Save to local file
    report_filename = f"종합 주식 분석 보고서_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}.md"
    local_report_path = os.path.join(output_folder_path, report_filename)
    os.makedirs(output_folder_path, exist_ok=True)

    with open(local_report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    logger.info(f"종합 주식 분석 보고서가 로컬에 저장되었습니다: {local_report_path}")

    # Upload to Google Drive
    report_folder_id = os.getenv("GOOGLE_DRIVE_REPORT_FOLDER_ID") # Assuming this env var exists
    if not report_folder_id:
        logger.warning("환경 변수 GOOGLE_DRIVE_REPORT_FOLDER_ID가 설정되지 않았습니다. 보고서를 Google Drive에 업로드하지 않습니다.")
    else:
        uploaded_file_id = google_handler.upload_file_to_google_drive(local_report_path, report_folder_id, mime_type='text/markdown')
        if uploaded_file_id:
            logger.info(f"종합 주식 분석 보고서가 Google Drive에 업로드되었습니다. 파일 ID: {uploaded_file_id}")
        else:
            logger.error("종합 주식 분석 보고서 Google Drive 업로드에 실패했습니다.")

    logger.info("\n--- 7단계 완료: 종합 주식 분석 보고서 생성 및 업로드 완료 ---")
    return local_report_path

# === 메인 실행 블록 ===
def main():
    logger.info("--- 애플리케이션 시작 ---")
    
    # === 1단계: 초기 설정 및 API 연결 ===
    logger.info("\n--- 1단계: 초기 설정 및 API 연결 시작 ---")
    if not init_env():
        logger.error("환경 초기화에 실패했습니다. 프로그램을 종료합니다.")
        sys.exit()
    
    kiwoom_handler, google_handler = connect_to_services()
    
    if not google_handler:
        logger.error("\nGoogle API 연결에 실패했습니다. 프로그램을 종료합니다.")
        sys.exit()
        
    if not kiwoom_handler:
        logger.error("\n키움 REST API 연결에 실패했습니다. 프로그램을 종료합니다.")
        sys.exit()


    # === 2단계: '장전' 노트 데이터 수집 ===
    logger.info("\n--- 2단계: '장전' 노트 데이터 수집 시작 ---")
    
    # **수정된 부분:** connect_to_services에서 반환된 google_handler 객체를 사용합니다.
    try:
        drive_service = google_handler.drive_service
    except AttributeError:
        logger.error("Google 핸들러 객체에 'drive_service' 속성이 없습니다. connect_to_services 함수를 확인하세요.")
        sys.exit()

    if not drive_service:
        logger.error("Google Drive 서비스 초기화에 실패했습니다. 2단계를 종료합니다.")
        sys.exit()
    
    folder_id = os.getenv("DAILY_NOTEBOOKS_FOLDER_ID")
    if not folder_id:
        logger.error("환경 변수 DAILY_NOTEBOOKS_FOLDER_ID가 설정되지 않았습니다. 2단계를 종료합니다.")
        sys.exit()

    note_file_id, note_file_name = find_latest_note(drive_service, folder_id)
    if not note_file_id:
        logger.error("적합한 '장전' 노트를 찾을 수 없었습니다. 2단계를 종료합니다.")
        sys.exit()
        
    note_content = download_note_content(drive_service, note_file_id, note_file_name)
    if not note_content:
        logger.error("노트 콘텐츠를 다운로드하는 데 실패했습니다. 2단계를 종료합니다.")
        sys.exit()
        
    parsed_sections, tickers_by_detail, tickers_from_note = parse_note_content(note_content)
    if not parsed_sections:
        logger.error("'장전' 노트 콘텐츠를 파싱하는 데 실패했습니다. 다음 단계로 진행할 수 없습니다.")
        sys.exit()
    
    logger.info("2단계 완료: 모든 주요 섹션과 종목별 텍스트가 '장전' 노트에서 성공적으로 추출되었습니다.")
    
    # === 3단계: 종목명 → 종목 코드 매핑 ===
    logger.info("\n--- 3단계: 종목명 → 종목 코드 매핑 시작 ---")
    if not tickers_from_note:
        logger.error("2단계에서 추출된 종목명이 없습니다. 3단계를 진행할 수 없습니다.")
        sys.exit()
        
    stock_list = update_stock_list_from_fdr()
    if not stock_list:
        logger.error("종목 리스트 업데이트에 실패했습니다. 3단계를 종료합니다.")
        sys.exit()
        
    stock_symbols_map, unmapped_tickers = map_tickers_to_symbols(tickers_from_note, stock_list)
    if not stock_symbols_map and not unmapped_tickers: # 모든 종목이 매핑 실패하고 unmapped_tickers도 비어있으면 오류
        logger.error("종목 매핑에 실패했습니다. 3단계를 종료합니다.")
        sys.exit()

    logger.info("3단계 완료: 종목명이 종목 코드로 성공적으로 매핑되었습니다.")
    if unmapped_tickers:
        logger.warning(f"매핑에 실패한 종목: {', '.join(unmapped_tickers)}. 이 종목들은 분석에서 제외됩니다.")
        reprocess_file_path = os.path.join(BASE_PATH, 'stock_lists', 'reprocess_stocks.json')
        try:
            with open(reprocess_file_path, 'w', encoding='utf-8') as f:
                json.dump(unmapped_tickers, f, ensure_ascii=False, indent=4)
            logger.info(f"매핑에 실패한 종목들을 '{reprocess_file_path}' 파일에 저장했습니다. 이 파일을 수정하여 재처리할 종목을 지정할 수 있습니다.")
        except Exception as e:
            logger.error(f"reprocess_stocks.json 파일 생성 중 오류 발생: {e}")

    # === 4단계: 주식 기본 데이터 수집 (yfinance) ===
    logger.info("\n--- 4단계: 주식 기본 데이터 수집 (yfinance) 시작 ---")
    symbols_to_process = [symbol for symbol in stock_symbols_map.values() if symbol]
    if not symbols_to_process:
        logger.warning("처리할 유효한 종목 코드가 없습니다. 4단계를 건너뛰고 종료합니다.")
        sys.exit()
        
    all_stock_data = get_stock_data_batches(symbols_to_process)
    if not all_stock_data:
        logger.error("주식 데이터 수집에 실패했습니다. 4단계를 종료합니다.")
        sys.exit()
    
    logger.info("4단계 완료: 모든 종목에 대한 과거 가격 데이터가 성공적으로 수집되었습니다.")
    
    # === 5단계: 기술적 지표 생성 ===
    logger.info("\n--- 5단계: 기술적 지표 생성 시작 ---")
    technical_indicators = calculate_indicators(all_stock_data)
    if not technical_indicators:
        logger.error("기술적 지표 생성에 실패했습니다. 5단계를 종료합니다.")
        sys.exit()
    
    logger.info("5단계 완료: 모든 종목에 대한 기술적 지표가 성공적으로 생성되었습니다.")

    # === 6단계: LightGBM 모델을 사용한 예측 ===
    logger.info("\n--- 6단계: LightGBM 모델을 사용한 예측 시작 ---")
    if not technical_indicators or not tickers_by_detail:
        logger.error("필요한 데이터(기술적 지표 또는 '장전' 노트)가 누락되었습니다. 6단계를 종료합니다.")
        sys.exit()
    
    # (수정) stock_symbols_map을 전달하여 종목명을 올바르게 매핑합니다.
    X, y, combined_df, features = prepare_data_for_ml(technical_indicators, stock_symbols_map)
    if X.empty:
        logger.error("모델 훈련에 필요한 데이터가 부족합니다. 6단계를 종료합니다.")
        sys.exit()
        
    # (수정) features와 tickers_by_detail을 전달하여 감성 점수를 예측 후 결합합니다.
    recommendations = train_and_predict_with_lightgbm(X, y, combined_df, features, tickers_by_detail)
    if not recommendations:
        logger.error("예측 결과를 생성하는 데 실패했습니다. 6단계를 종료합니다.")
        sys.exit()
        
    logger.info("6단계 완료: LightGBM 모델을 사용한 예측이 성공적으로 완료되었습니다.")
    logger.info("\n--- 종목별 최종 권장 사항 ---")
    for ticker, result in recommendations.items():
        logger.info(f"종목: {ticker} -> 예측 신호: {result}")
        

    # === 9단계: 백테스트 실행 ===
    run_backtest(recommendations, all_stock_data, combined_df, stock_symbols_map)

    # === 7단계: 종합 주식 분석 보고서 생성 및 업로드 ===
    logger.info("\n--- 7단계: 종합 주식 분석 보고서 생성 및 업로드 시작 ---")
    report_output_path = os.path.join(BASE_PATH, 'report')
    report_template_file = os.path.join(BASE_PATH, '종합 주식 분석 보고서.txt')
    generated_report_path = generate_comprehensive_report(
        parsed_sections,
        recommendations,
        all_stock_data,
        stock_symbols_map,
        google_handler,
        report_template_file,
        report_output_path,
        tickers_by_detail
    )
    if not generated_report_path:
        logger.error("종합 주식 분석 보고서 생성에 실패했습니다. 다음 단계로 진행할 수 없습니다.")
        sys.exit()
    logger.info("7단계 완료: 종합 주식 분석 보고서 생성 및 업로드 완료.")

    # === 8단계: 분석 결과를 Google Sheets에 저장 시작 ===
    logger.info("\n--- 8단계: 분석 결과를 Google Sheets에 저장 시작 ---")

    sheets_handler = google_handler

    folder_ids = {
        "Raw_Stock_Data": AppConfig.RAW_STOCK_DATA_FOLDER_ID,
        "Technical_Indicators": AppConfig.TECHNICAL_INDICATORS_FOLDER_ID,
        "Combined_Data": AppConfig.COMBINED_DATA_FOLDER_ID,
        "Recommendations": AppConfig.RECOMMENDATIONS_FOLDER_ID
    }

    data_to_save = {
        # 올바른 데이터: yfinance가 제공한 날짜 정보가 이미 포함되어 있으므로, 그대로 사용합니다.
        "Raw_Stock_Data": all_stock_data,
        "Technical_Indicators": technical_indicators,
        "Combined_Data": combined_df,
        "Recommendations": pd.DataFrame(
            list(recommendations.items()), 
            columns=['종목코드', '예측_결과']
        )
    }

    items_to_process = list(data_to_save.items())
    total_items = len(items_to_process)
    logger.info(f"총 {total_items}개의 데이터셋을 {BATCH_SIZE_FOR_PROCESSING}개씩 나누어 저장합니다.")

    for i in range(0, total_items, BATCH_SIZE_FOR_PROCESSING):
        batch = items_to_process[i:i + BATCH_SIZE_FOR_PROCESSING]
        logger.info(f"\n--- 데이터셋 저장 배치 #{i // BATCH_SIZE_FOR_PROCESSING + 1} ({len(batch)}개) 시작 ---")

        for spreadsheet_name, data in batch:
            try:
                folder_id = folder_ids.get(spreadsheet_name)
                if not folder_id:
                    logger.error(f"'{spreadsheet_name}'에 대한 폴더 ID가 정의되지 않았습니다. 다음 데이터로 건너뜁니다.")
                    continue
                
                if isinstance(data, dict):
                    logger.info(f"'{spreadsheet_name}' 폴더에 종목별 파일을 저장합니다.")
                    
                    for stock_code, df in data.items():
                        try:
                            file_name = f"{stock_code}_{spreadsheet_name}"
                            logger.info(f"스프레드시트 '{file_name}'를 생성 또는 가져옵니다.")
                            spreadsheet_id = sheets_handler.create_or_get_spreadsheet(file_name, folder_id)

                            if not spreadsheet_id:
                                logger.error(f"스프레드시트 '{file_name}'를 찾거나 생성할 수 없습니다. 다음 종목으로 건너뜁니다.")
                                continue

                            single_df_data = {'Sheet1': df}
                            if sheets_handler.save_data_to_google_sheets(spreadsheet_id, single_df_data):
                                logger.info(f"'{file_name}' 스프레드시트에 데이터 저장 완료.")
                            else:
                                logger.error(f"'{file_name}' 스프레드시트에 데이터 저장 실패.")
                        except Exception as e:
                            logger.error(f"'{stock_code}' 종목 파일 처리 중 오류 발생: {e}")
                            continue
                        
                        time.sleep(1.5) # API 속도 제한을 위한 지연 추가
                
                elif isinstance(data, pd.DataFrame):
                    logger.info(f"스프레드시트 '{spreadsheet_name}'에 통합 데이터를 저장합니다.")
                    
                    spreadsheet_id = sheets_handler.create_or_get_spreadsheet(spreadsheet_name, folder_id)
                    if not spreadsheet_id:
                        logger.error(f"스프레드시트 '{spreadsheet_name}'를 찾거나 생성할 수 없습니다. 다음 데이터로 건너뜁니다.")
                        continue
                    
                    single_df_data = {'Sheet1': data}
                    if sheets_handler.save_data_to_google_sheets(spreadsheet_id, single_df_data):
                        logger.info(f"'{spreadsheet_name}' 스프레드시트에 데이터 저장 완료.")
                    else:
                        logger.error(f"'{spreadsheet_name}' 스프레드시트에 데이터 저장 실패.")
                else:
                    logger.error(f"지원하지 않는 데이터 형식입니다: {type(data)}")

            except Exception as e:
                logger.error(f"'{spreadsheet_name}' 스프레드시트 처리 중 오류 발생: {e}")
                continue

        if i + BATCH_SIZE_FOR_PROCESSING < total_items:
            logger.info(f"\n--- 데이터셋 저장 배치 #{i // BATCH_SIZE_FOR_PROCESSING + 1} 완료. {BATCH_DELAY_SECONDS}초 대기합니다. ---")
            time.sleep(BATCH_DELAY_SECONDS)
    
    logger.info("7단계 완료: 모든 분석 결과가 Google Sheets에 성공적으로 저장되었습니다.")

    # === 재처리 로직 시작 ===
    logger.info("\n--- 재처리 로직 시작: 'stock_lists/reprocess_stocks.json' 확인 ---")
    reprocess_file_path = os.path.join(BASE_PATH, 'stock_lists', 'reprocess_stocks.json')
    
    if os.path.exists(reprocess_file_path):
        try:
            with open(reprocess_file_path, 'r', encoding='utf-8') as f:
                reprocess_stock_names = json.load(f)
            
            if not isinstance(reprocess_stock_names, list) or not all(isinstance(s, str) for s in reprocess_stock_names):
                logger.error("reprocess_stocks.json 파일 형식이 올바르지 않습니다. 문자열 리스트여야 합니다.")
                reprocess_stock_names = []

            if reprocess_stock_names:
                logger.info(f"재처리할 종목: {', '.join(reprocess_stock_names)}")
                
                # 재처리할 종목명들을 심볼로 매핑
                reprocess_symbols_map = map_tickers_to_symbols(reprocess_stock_names, stock_list)[0] # unmapped_tickers는 여기서 필요 없음
                reprocess_symbols_to_process = [symbol for symbol in reprocess_symbols_map.values() if symbol]

                if reprocess_symbols_to_process:
                    logger.info("\n--- 재처리: 주식 기본 데이터 수집 (yfinance) ---")
                    reprocess_all_stock_data = get_stock_data_batches(reprocess_symbols_to_process)
                    
                    if reprocess_all_stock_data:
                        logger.info("\n--- 재처리: 기술적 지표 생성 ---")
                        reprocess_technical_indicators = calculate_indicators(reprocess_all_stock_data)
                        
                        if reprocess_technical_indicators:
                            logger.info("\n--- 재처리: LightGBM 모델을 사용한 예측 ---")
                            # 재처리 시에는 기존 tickers_by_detail을 사용하거나, 필요에 따라 재구성해야 함
                            # 여기서는 기존 tickers_by_detail을 그대로 전달하여 감성 점수 계산에 활용
                            reprocess_X, reprocess_y, reprocess_combined_df, reprocess_features = prepare_data_for_ml(reprocess_technical_indicators, reprocess_symbols_map)
                            
                            if not reprocess_X.empty:
                                reprocess_recommendations = train_and_predict_with_lightgbm(reprocess_X, reprocess_y, reprocess_combined_df, reprocess_features, tickers_by_detail)
                                
                                if reprocess_recommendations:
                                    logger.info("\n--- 재처리: 종목별 최종 권장 사항 ---")
                                    for ticker, result in reprocess_recommendations.items():
                                        logger.info(f"재처리 종목: {ticker} -> 예측 신호: {result}")
                                    
                                    logger.info("\n--- 재처리: 백테스트 실행 ---")
                                    run_backtest(reprocess_recommendations, reprocess_all_stock_data, reprocess_combined_df, reprocess_symbols_map)

                                    logger.info("\n--- 재처리: 분석 결과를 Google Sheets에 저장 ---")
                                    reprocess_data_to_save = {
                                        "Raw_Stock_Data": reprocess_all_stock_data,
                                        "Technical_Indicators": reprocess_technical_indicators,
                                        "Combined_Data": reprocess_combined_df,
                                        "Recommendations": pd.DataFrame(
                                            list(reprocess_recommendations.items()), 
                                            columns=['종목코드', '예측_결과']
                                        )
                                    }
                                    
                                    reprocess_items_to_process = list(reprocess_data_to_save.items())
                                    reprocess_total_items = len(reprocess_items_to_process)

                                    for j in range(0, reprocess_total_items, BATCH_SIZE_FOR_PROCESSING):
                                        reprocess_batch = reprocess_items_to_process[j:j + BATCH_SIZE_FOR_PROCESSING]
                                        logger.info(f"\n--- 재처리 데이터셋 저장 배치 #{j // BATCH_SIZE_FOR_PROCESSING + 1} ({len(reprocess_batch)}개) 시작 ---")

                                        for spreadsheet_name, data in reprocess_batch:
                                            try:
                                                folder_id = folder_ids.get(spreadsheet_name)
                                                if not folder_id:
                                                    logger.error(f"'{spreadsheet_name}'에 대한 폴더 ID가 정의되지 않았습니다. 다음 데이터로 건너뜁니다.")
                                                    continue
                                                
                                                if isinstance(data, dict):
                                                    logger.info(f"'{spreadsheet_name}' 폴더에 재처리 종목별 파일을 저장합니다.")
                                                    for stock_code, df in data.items():
                                                        try:
                                                            file_name = f"{stock_code}_{spreadsheet_name}"
                                                            spreadsheet_id = sheets_handler.create_or_get_spreadsheet(file_name, folder_id)
                                                            if not spreadsheet_id:
                                                                logger.error(f"스프레드시트 '{file_name}'를 찾거나 생성할 수 없습니다. 다음 종목으로 건너뜁니다.")
                                                                continue
                                                            single_df_data = {'Sheet1': df}
                                                            if sheets_handler.save_data_to_google_sheets(spreadsheet_id, single_df_data):
                                                                logger.info(f"'{file_name}' 스프레드시트에 재처리 데이터 저장 완료.")
                                                            else:
                                                                logger.error(f"'{file_name}' 스프레드시트에 재처리 데이터 저장 실패.")
                                                        except Exception as e:
                                                            logger.error(f"'{stock_code}' 재처리 종목 파일 처리 중 오류 발생: {e}")
                                                            continue
                                                        time.sleep(1.5)
                                                elif isinstance(data, pd.DataFrame):
                                                    logger.info(f"스프레드시트 '{spreadsheet_name}'에 재처리 통합 데이터를 저장합니다.")
                                                    spreadsheet_id = sheets_handler.create_or_get_spreadsheet(spreadsheet_name, folder_id)
                                                    if not spreadsheet_id:
                                                        logger.error(f"스프레드시트 '{spreadsheet_name}'를 찾거나 생성할 수 없습니다. 다음 데이터로 건너뜁니다.")
                                                        continue
                                                    single_df_data = {'Sheet1': data}
                                                    if sheets_handler.save_data_to_google_sheets(spreadsheet_id, single_df_data):
                                                        logger.info(f"'{spreadsheet_name}' 스프레드시트에 재처리 데이터 저장 완료.")
                                                    else:
                                                        logger.error(f"'{spreadsheet_name}' 스프레드시트에 재처리 데이터 저장 실패.")
                                                else:
                                                    logger.error(f"지원하지 않는 재처리 데이터 형식입니다: {type(data)}")
                                            except Exception as e:
                                                logger.error(f"'{spreadsheet_name}' 재처리 스프레드시트 처리 중 오류 발생: {e}")
                                                continue
                                        if j + BATCH_SIZE_FOR_PROCESSING < reprocess_total_items:
                                            logger.info(f"\n--- 재처리 데이터셋 저장 배치 #{j // BATCH_SIZE_FOR_PROCESSING + 1} 완료. {BATCH_DELAY_SECONDS}초 대기합니다. ---")
                                            time.sleep(BATCH_DELAY_SECONDS)
                                else:
                                    logger.warning("재처리 종목에 대한 예측 결과를 생성하지 못했습니다.")
                            else:
                                logger.warning("재처리 종목에 대한 모델 훈련 데이터가 부족합니다.")
                        else:
                            logger.warning("재처리 종목에 대한 기술적 지표 생성에 실패했습니다.")
                    else:
                        logger.warning("재처리 종목에 대한 주식 데이터 수집에 실패했습니다.")
                else:
                    logger.info("재처리할 유효한 종목 코드가 없습니다.")
            else:
                logger.info("reprocess_stocks.json 파일에 재처리할 종목이 없습니다.")
        except json.JSONDecodeError as e:
            logger.error(f"reprocess_stocks.json 파일 파싱 오류: {e}. 파일 내용을 확인하세요.")
        except Exception as e:
            logger.error(f"재처리 로직 실행 중 오류 발생: {e}")
    else:
        logger.info("reprocess_stocks.json 파일이 존재하지 않습니다. 재처리 로직을 건너뜁니다.")
    
    import google.generativeai as genai

if __name__ == "__main__":
    main()