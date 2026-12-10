# Живое демо на Windows (офлайн, без Docker)

Та же модель, что в релизе (`model.gguf`, Q4_K_M), запускается через `llama-server` из llama.cpp и страницу `web/index.html`. Интернет не нужен.

Структура папки:

```
demo/
  start.bat          ← двойной щелчок — запуск
  model.gguf         ← из релиза v1
  llama/             ← содержимое llama-b13075-bin-win-cpu-x64.zip
    llama-server.exe
    ...
  web/index.html     ← страница демо
```

1. Положите `model.gguf` из релиза рядом со `start.bat`.
2. Распакуйте сборку llama.cpp для Windows (CPU, x64) в папку `llama`.
3. Запустите `start.bat` — через несколько секунд откроется http://127.0.0.1:8080/.

Страница использует тот же системный промпт (`prompts/system.txt`), ту же JSON-схему (2–4 шага) и упрощённую версию фильтра утечек из `app/leak.py`. Полная версия сервиса с RAG и проверкой языка — `make docker-run` и http://localhost:8000/demo.
