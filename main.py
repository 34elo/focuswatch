"""FocusWatch — точка входа: настройка логирования, хранилище, запуск UI."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from storage.storage import ProfileStorage, SessionStorage
from ui.app import FocusWatchApp

PROJECT_ROOT  = Path(__file__).resolve().parent
DATA_DIR      = PROJECT_ROOT / "data"
PROFILE_PATH  = DATA_DIR / "profile.json"
SESSIONS_PATH = DATA_DIR / "sessions.csv"
LOG_PATH      = DATA_DIR / "focuswatch.log"


def _configure_logging() -> None:
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S"
    )

    # Консоль — только INFO и выше
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    root.addHandler(console)

    # Файл — все уровни включая DEBUG
    try:
        file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except OSError as exc:
        root.warning("Не удалось открыть файл лога %s: %s", LOG_PATH, exc)


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _configure_logging()
    logger = logging.getLogger("main")
    logger.info("=== FocusWatch запущен === (Python %s)", sys.version.split()[0])

    profile_storage = ProfileStorage(PROFILE_PATH)
    session_storage = SessionStorage(SESSIONS_PATH)

    try:
        app = FocusWatchApp(profile_storage, session_storage)
    except Exception:
        logger.exception("Ошибка инициализации приложения")
        return 1

    logger.info("Приложение инициализировано, запуск главного цикла")
    try:
        app.mainloop()
    except KeyboardInterrupt:
        logger.info("Прерывание — завершение работы")
    finally:
        try:
            app.camera.stop()
        except Exception:
            logger.exception("Ошибка остановки камеры при выходе")

    logger.info("=== FocusWatch завершён ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
