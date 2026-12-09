"""Каркас FastAPI: стартовая страница и проверка готовности."""

from pathlib import Path
import asyncio
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from openai import APIConnectionError, APIStatusError, APITimeoutError, AuthenticationError
from pydantic import BaseModel, ConfigDict, StrictBool, StringConstraints

from app.answers import InvalidModelAnswer, answer_question
from app.search import SearchError
from app.config import load_settings
from app.publication import publication


app = FastAPI(title="Техподдержка «Складно»", docs_url=None, redoc_url=None)
settings = load_settings()
INDEX_PAGE = Path(__file__).resolve().parent / "static" / "index.html"
app.mount("/static", StaticFiles(directory=INDEX_PAGE.parent), name="static")
EMPTY_BASE_MESSAGE = "База знаний пуста. Запустите индексацию"
DEMO_MESSAGE = "Демо-версия: база инструкций только для чтения"
if settings.demo_mode:
    knowledge = None
else:
    from app.knowledge import MAX_UPLOAD_BYTES, KnowledgeManager, ReplacementRequired
    knowledge = KnowledgeManager()


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=2000)]
    diagnostics: StrictBool = False


@app.exception_handler(RequestValidationError)
async def handle_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={
        "message": "Некорректный запрос. Передайте question: строку от 1 до 2000 символов "
                   "и необязательный diagnostics: true или false. Другие поля не поддерживаются.",
    })


@app.post("/api/ask", response_model=None)
async def ask(body: AskRequest) -> dict | JSONResponse:
    try:
        # Настройки читаются для каждого вопроса: обновление ключа не требует записи в окружение.
        return await asyncio.wait_for(
            asyncio.to_thread(answer_question, body.question, body.diagnostics), timeout=45,
        )
    except (TimeoutError, APITimeoutError):
        message = "Истекло время ожидания ответа. Повторите вопрос"
    except AuthenticationError:
        message = "OpenAI не принял ключ. Проверьте OPENAI_API_KEY в настройках сервера или локальном .env"
    except APIConnectionError:
        message = "Не удалось подключиться к OpenAI. Проверьте сеть и повторите вопрос"
    except APIStatusError:
        message = "OpenAI отклонил запрос. Проверьте доступ к модели и лимиты API"
    except InvalidModelAnswer as error:
        message = str(error)
    except SearchError as error:
        message = str(error)
    except ValueError:
        # Сообщения о некорректном ответе SDK могут содержать лишние данные.
        message = "Не удалось обработать вопрос. Проверьте настройки и состояние индекса"
    except Exception:
        message = "Не удалось получить ответ. Проверьте настройки и повторите вопрос"
    return JSONResponse(status_code=500, content={"message": message})


@app.exception_handler(Exception)
async def handle_error(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"message": "Не удалось выполнить запрос. Проверьте настройки и повторите попытку."},
    )


@app.get("/", include_in_schema=False)
def index():
    if settings.demo_mode:
        html = INDEX_PAGE.read_text(encoding="utf-8")
        before, _, panel = html.partition("<!-- knowledge-start -->")
        _, _, after = panel.partition("<!-- knowledge-end -->")
        html = before + f'<p class="lead" id="demo-notice">{DEMO_MESSAGE}</p>' + after
        return HTMLResponse(html.replace('<body>', '<body data-demo-mode="true">'))
    return FileResponse(INDEX_PAGE, media_type="text/html")


@app.get("/api/health")
def health() -> dict:
    chunk_count = 0
    if settings.demo_mode:
        from app.demo import open_demo_collection
        chunk_count = open_demo_collection(settings).count()
    # Отсутствие индекса нормально: health не создаёт пустую БД на диске.
    elif (settings.chroma_path / "chroma.sqlite3").is_file():
        import chromadb
        from chromadb.config import Settings as ChromaSettings
        from chromadb.errors import NotFoundError
        client = chromadb.PersistentClient(
            path=str(settings.chroma_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        try:
            collection = client.get_collection(publication(settings)["collection"], embedding_function=None)
        except NotFoundError:
            pass
        else:
            chunk_count = collection.count()

    return {
        "server_ready": True,
        "knowledge_base_ready": chunk_count > 0,
        "chunk_count": chunk_count,
        "message": "База знаний готова" if chunk_count else EMPTY_BASE_MESSAGE,
        "demo_mode": settings.demo_mode,
    }


@app.get("/api/knowledge")
def knowledge_status() -> dict:
    if settings.demo_mode:
        from app.demo import open_demo_collection
        records = open_demo_collection(settings).get()
        return {"status": "read_only", "message": DEMO_MESSAGE, "pending": None,
                "documents": sorted({m["source_file"] for m in records["metadatas"]})}
    return knowledge.status(load_settings())


@app.post("/api/knowledge/upload", response_model=None)
async def upload_document(request: Request) -> dict | JSONResponse:
    if settings.demo_mode:
        return JSONResponse(status_code=403, content={"message": DEMO_MESSAGE})
    try:
        if request.headers.get("content-type") != "application/octet-stream":
            raise ValueError("Выберите Markdown-файл для загрузки.")
        data = bytearray()
        async for part in request.stream():
            if len(data) + len(part) > MAX_UPLOAD_BYTES:
                raise ValueError("Размер Markdown-файла не должен превышать 1 МБ.")
            data.extend(part)
        return knowledge.stage(load_settings(), request.query_params.get("filename", ""),
                               request.query_params.get("replace"), data)
    except ReplacementRequired as error:
        return JSONResponse(status_code=422, content={"message": str(error), "replacement": error.filename})
    except ValueError as error:
        return JSONResponse(status_code=422, content={"message": str(error)})


@app.post("/api/knowledge/remove", response_model=None)
async def remove_document(request: Request) -> dict | JSONResponse:
    if settings.demo_mode:
        return JSONResponse(status_code=403, content={"message": DEMO_MESSAGE})
    try:
        if request.headers.get("content-type") != "application/json":
            raise ValueError("Некорректный запрос удаления.")
        return knowledge.stage_removal(load_settings(), request.query_params.get("filename", ""))
    except ValueError as error:
        return JSONResponse(status_code=422, content={"message": str(error)})


@app.post("/api/knowledge/reindex", response_model=None, status_code=202)
async def reindex(request: Request) -> dict | JSONResponse:
    if settings.demo_mode:
        return JSONResponse(status_code=403, content={"message": DEMO_MESSAGE})
    try:
        if request.headers.get("content-type") != "application/json":
            raise ValueError("Некорректный запрос переиндексации.")
        return knowledge.start(load_settings())
    except ValueError as error:
        return JSONResponse(status_code=422, content={"message": str(error)})
