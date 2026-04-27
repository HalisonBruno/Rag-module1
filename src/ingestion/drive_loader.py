"""
Loader para Google Drive.
Autentica via OAuth2, lista PDFs de uma pasta e faz download para extração.
"""
import io
import os
import tempfile
from pathlib import Path
from typing import Iterator

from config import GOOGLE_CREDENTIALS_FILE, GOOGLE_SCOPES
from src.ingestion.pdf_loader import extract_pdf_text, clean_text, RawDocument


def get_drive_service():
    """Autentica e retorna o cliente do Google Drive."""
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build

    token_path = "token.json"
    creds = None

    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, GOOGLE_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                GOOGLE_CREDENTIALS_FILE, GOOGLE_SCOPES
            )
            creds = flow.run_local_server(port=0)
        with open(token_path, "w") as token:
            token.write(creds.to_json())

    return build("drive", "v3", credentials=creds)


def list_pdfs_in_folder(service, folder_id: str) -> list[dict]:
    """Lista todos os PDFs em uma pasta do Drive (incluindo subpastas)."""
    query = f"'{folder_id}' in parents and mimeType='application/pdf' and trashed=false"
    results = []
    page_token = None

    while True:
        response = service.files().list(
            q=query,
            spaces="drive",
            fields="nextPageToken, files(id, name, size, modifiedTime)",
            pageToken=page_token,
        ).execute()

        results.extend(response.get("files", []))
        page_token = response.get("nextPageToken")
        if not page_token:
            break

    return results


def download_and_extract(service, file_id: str, filename: str) -> str:
    """Faz download de um arquivo do Drive e extrai o texto."""
    from googleapiclient.http import MediaIoBaseDownload

    request = service.files().get_media(fileId=file_id)
    buffer = io.BytesIO()
    downloader = MediaIoBaseDownload(buffer, request)

    done = False
    while not done:
        _, done = downloader.next_chunk()

    # salva em temp para usar o extrator de PDF
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(buffer.getvalue())
        tmp_path = Path(tmp.name)

    try:
        text = extract_pdf_text(tmp_path)
        return clean_text(text)
    finally:
        tmp_path.unlink(missing_ok=True)


def load_pdfs_from_drive(folder_id: str) -> Iterator[RawDocument]:
    """
    Itera sobre PDFs em uma pasta do Google Drive.

    Uso:
        for doc in load_pdfs_from_drive("1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs"):
            print(doc.metadata["filename"])
    """
    service = get_drive_service()
    files = list_pdfs_in_folder(service, folder_id)

    if not files:
        print(f"[aviso] Nenhum PDF encontrado na pasta: {folder_id}")
        return

    for file in files:
        try:
            content = download_and_extract(service, file["id"], file["name"])

            if len(content) < 100:
                print(f"[aviso] Arquivo muito curto: {file['name']}")
                continue

            yield RawDocument(
                content=content,
                metadata={
                    "source": "google_drive",
                    "filename": file["name"],
                    "drive_file_id": file["id"],
                    "modified_at": file.get("modifiedTime", ""),
                    "file_size_kb": round(int(file.get("size", 0)) / 1024, 1),
                }
            )
            print(f"[ok] Drive: {file['name']}")

        except Exception as e:
            print(f"[erro] Falha ao processar {file['name']}: {e}")
