# video-harness

Плагин Claude Code для монтажа рилсов «говорящая голова». Даёшь сырую запись и ролик-образец, получаешь вертикальный рилс 9:16: паузы и запинки вырезаны, есть субтитры и хук, громкость выровнена, результат проверен по числам против образца и допусков. Работает локально, облачных сервисов нет.

## Требования

- macOS.
- `ffmpeg-full`: `brew install ffmpeg-full`. Он keg-only, харнес берёт его по путям из `config/paths.yaml` (`/opt/homebrew/opt/ffmpeg-full/bin/`); системный ffmpeg не используется.
- `uv` (Python-зависимости ставит он) и Python 3.13 по пути из `config/paths.yaml`.
- Node и npm: для Remotion (сборка рилса).
- TranscribeTool с его venv: отдельный worktree на закреплённом коммите, `~/.local/share/video-harness/TranscribeTool` (пути, коммит `transcribe_ref` и команды создания и обновления — в `config/paths.yaml`).
- ffmpeg-skill 4.39.0: `npx ffmpeg-skill@4.39.0 --claude`.

Чего не хватает, показывает `harness doctor`; код выхода не 0, если что-то красное.

## Установка

### Как плагин

Маркетплейс `magzhan` — это репозиторий `maggi08/claude-pipeline`; плагин берётся из `maggi08/video-harness` по тегу, который указан в его каталоге.

Если маркетплейс `magzhan` ещё не добавлен (проверка: `claude plugin marketplace list`):

```
claude plugin marketplace add maggi08/claude-pipeline
```

Если `list` показывает `magzhan` как папку (`Folder (…/claude-pipeline)`), каталог читается из этого локального клона, а не из GitHub: держите клон на `main` и сделайте в нём `git pull` перед `claude plugin marketplace update magzhan`. Сам плагин в любом случае берётся с GitHub по `ref` из записи `video-harness`. Не делайте `claude plugin marketplace remove magzhan`: он удаляет все плагины `@magzhan` вместе с их данными.

Затем установка:

```
claude plugin install video-harness@magzhan
```

В `claude plugin install` нет шага для Node-зависимостей, поэтому один раз в установленной копии:

```
cd ~/.claude/plugins/cache/magzhan/video-harness/<версия>/remotion && npm ci
```

Установленная копия лежит в `~/.claude/plugins/cache/magzhan/video-harness/<версия>/` (`ls` покажет версию); `claude plugin details` путь не печатает. Внутри сессии эта папка доступна как `${CLAUDE_PLUGIN_ROOT}`. Проверка: `uv run --project <та папка> harness doctor`; скилл `/video-harness:reel` делает это сам (шаг 0).

Обновление:

1. Поднять `version` в `.claude-plugin/plugin.json` и в `pyproject.toml` (значения должны совпадать); версию, которую читает Claude Code, задаёт `plugin.json`.
2. Закоммитить, поставить аннотированный тег командой `git tag -a v<версия> -m v<версия>` (не `claude plugin tag`: он создаёт `video-harness--v<версия>`, и `ref` из каталога такой тег не найдёт) и запушить `main` вместе с тегом: `git push origin main v<версия>`.
3. В записи `video-harness` репозитория `maggi08/claude-pipeline` (`.claude-plugin/marketplace.json`) указать тот же `ref` и запушить.
4. Обновить установленное:

```
claude plugin marketplace update magzhan
claude plugin update video-harness@magzhan
```

После обновления может понадобиться снова `npm ci` в новой папке `<версия>/remotion`.

### Из клона

```
cd ~/programming/video-harness
uv sync && (cd remotion && npm ci)
uv run harness doctor
```

## Пример и запуск

Одна папка на один ролик. `uv run harness reel run` в пустой папке создаёт `request.md` из `templates/request.md` и выходит с кодом 2; заполненный минимум:

```
название: Про привычки
язык: ru
длительность: 45
roll a: take1.mov
образцы: ref.mp4 (темп и хук)
субтитры: сгенерировать
музыка: без
хук: авто
сдвиг кадра: 0
```

Обязательны `язык` и `roll a`. `сдвиг кадра` — −100…100, % свободной ширины при кропе (0 — центр). Пути — от папки ролика. Ссылки Instagram не нужны и не открываются: образцы только файлами. Без образцов ориентиром служит профиль 123 рилсов: `profiles/insta-saves/profile.md` (сводка) и `profile.json` (числа; ролики названы `reel-001`…, номера → имена файлов и причины сбоя лежат в `runs/batch-sources/` (или в файле из `--sources`), в репозиторий они не входят; ролик, который не замерился, назван там же по номеру).

Запуск:

- В сессии Claude Code: `/video-harness:reel`, скилл сам ведёт заявку, прогон и отчёт.
- Вручную, из папки ролика: `uv run harness reel run`, затем `uv run harness reel export`. Из установленной копии: `uv run --project "<папка плагина>" harness reel run`. `--dir <папка>` — если команда идёт не из папки ролика.

`run` делает не больше 3 проходов и каждый раз пишет новую версию `out/vN/`: `draft.mp4`, листы кадров `sheet-*.jpg`, `qa.md` и `qa.json`, `captions.json`, `style.md`, `cut-report.md` с `cutlist.json`, `report.md`, `status.json`. Прошлые версии не трогаются. Выход `run`: 0 — приёмка PASS, 1 — FAIL или ошибка инструмента, 2 — заявка не готова. `export` кладёт `out/vN/final.mp4` только после PASS и сверки файлов версии; выход 0 — готово, 1 — отказ. После `run` стоит посмотреть черновик и `report.md` и только потом экспортировать.

## Остальные команды

- `harness doctor` — проверка окружения (`--json`).
- `harness measure <видео>` — замер ролика; `harness measure --batch <папка|zip>` — замер набора и сводный профиль (`--sources <файл>` — куда писать соответствие «номер → имя файла и причина сбоя», по умолчанию `runs/batch-sources/<папка out>.json`).
- `harness qa <видео> [--ref образец] [--request request.md] [--subs captions.json|.srt]` — приёмка по допускам. Без `--subs` строка «субтитры» — FAIL («субтитры не переданы»), кроме заявки с `субтитры: без`; `captions.json` пишет `assemble` рядом с роликом (`reel run` передаёт его сам).
- `harness ingest <запись>` — запись с телефона в `source.mp4` (SDR, 30 кадров/с).
- `harness cut <запись>` — черновая нарезка: паузы, запинки, дубли (`--set ключ=значение` меняет порог только для этого запуска).
- `harness assemble <папка cut>` — сборка рилса в Remotion.

Без `--out`/`--work-dir` команды `measure`, `qa`, `ingest`, `cut`, `assemble` пишут в `runs/` внутри папки харнеса; у установленного плагина это `~/.claude/plugins/cache/magzhan/video-harness/<версия>/runs/`, и при обновлении она теряется. Из установленной копии передавай `--out` (у `measure` и `qa` ещё `--work-dir`; `qa --ref <видео>` замеряет образец внутри той же рабочей папки; у `measure --batch` файл соответствия — `--sources`) или запускай из клона. `/reel` пишет только в папку ролика.

### Коды выхода

| код | значение |
|---|---|
| 0 | готово; у `qa` и `reel run` — приёмка PASS |
| 1 | работа не удалась или проверка не пройдена: `doctor` нашёл красное, `measure`/`ingest`/`cut`/`assemble` упали при работе, `qa` и `reel run` дали FAIL, `reel export` отказал |
| 2 | плохой ввод: заявка не разобрана, неверный `--set`, нет входного файла или папки, нет обязательных аргументов; у `qa` — ещё любой сбой самой приёмки (код 1 там занят вердиктом FAIL) |

## Ограничения v1

- Только «говорящая голова», 9:16, 1080p, 30 кадров/с. Нет Roll B, оверлеев, графики, озвучки (TTS).
- Язык записи `ru` и `en`. Для остальных (в том числе казахского) режутся только паузы, а субтитры не сверяются с речью: в отчёте они помечены «не проверены».
- Ссылки Instagram не открываются: образцы кладутся файлами.
- Интонацию, смысл и вкус харнес не проверяет: это остаётся на владельце.

## Приёмка

Экспорт возможен только при PASS по блокирующим проверкам (длительность, громкость, формат, субтитры, хук и т.п.); справочные строки идут в отчёт и экспорт не блокируют. Допуски лежат в `config/tolerances.yaml`; чтобы приёмка прошла, допуски не меняют: чинится ролик (нарезка, громкость, субтитры, хук). Файлы в `out/vN/` руками не правятся, `export` это проверяет.

## Лицензия Remotion

Remotion бесплатен для частных лиц и компаний до 3 человек; больше — нужна лицензия компании: https://www.remotion.dev/license

## Подробности

- [CLAUDE.md](CLAUDE.md): устройство папок, команды, правила.
- [skills/reel/SKILL.md](skills/reel/SKILL.md): порядок работы скилла `/reel`.
- `templates/request.md`: все поля заявки.
