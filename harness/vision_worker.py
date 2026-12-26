"""Vision на кадрах: запускается `harness/vision.py` отдельным процессом интерпретатором из venv
TranscribeTool (там pyobjc), с `-I`. Из пакета `harness` ничего не импортирует.

stdin — JSON-список путей картинок; stdout — JSON-список ответов в том же порядке:
`{"face": {"box": [x0, y0, x1, y1], "chin": y, "lips": y} | null, "others": [...],
"lines": [{"text", "box"}]}`.
Числа — доли кадра от левого верхнего угла (у Vision начало координат — левый нижний, здесь
перевёрнуто). `lines` заполняются только с ключом `--text`. `face` — самое крупное лицо; в `others` —
остальные, чья высота не меньше `OTHER_FACE_SHARE` от него (мелкие в толпе не считаются).
"""

import json
import sys

import Vision
from Foundation import NSURL

# казахского среди языков Vision нет: читает с подменой букв, сравнение это терпит (`qa`)
LANGUAGES = ["ru-RU", "uk-UA", "en-US"]
OTHER_FACE_SHARE = 0.5


def _face(observation):
    box = observation.boundingBox()
    x, y, w, h = box.origin.x, box.origin.y, box.size.width, box.size.height

    def lowest(region):
        if region is None:
            return None
        points = region.normalizedPoints()  # в долях рамки лица, снизу вверх
        return 1 - (y + min(points[i].y for i in range(region.pointCount())) * h)

    marks = observation.landmarks()
    return {
        "box": [x, 1 - y - h, x + w, 1 - y],
        "chin": lowest(marks.faceContour()) if marks else None,
        "lips": lowest(marks.outerLips()) if marks else None,
    }


def _pick(found):
    """(главное лицо или None, другие крупные)."""
    ranked = sorted(found, key=lambda f: f.boundingBox().size.height, reverse=True)
    if not ranked:
        return None, []
    least = OTHER_FACE_SHARE * ranked[0].boundingBox().size.height
    return ranked[0], [f for f in ranked[1:] if f.boundingBox().size.height >= least]


def _read(path, want_text):
    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(
        NSURL.fileURLWithPath_(path), None
    )
    faces = Vision.VNDetectFaceLandmarksRequest.alloc().init()
    requests = [faces]
    if want_text:
        text = Vision.VNRecognizeTextRequest.alloc().init()
        text.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        text.setRecognitionLanguages_(LANGUAGES)
        text.setUsesLanguageCorrection_(False)
        requests.append(text)
    ok, error = handler.performRequests_error_(requests, None)
    if not ok:
        raise RuntimeError(f"Vision не обработал кадр: {error}")
    main_face, others = _pick(faces.results() or [])
    lines = []
    for observation in (text.results() or []) if want_text else []:
        best = observation.topCandidates_(1)
        if not best:
            continue
        box = observation.boundingBox()
        x, y, w, h = box.origin.x, box.origin.y, box.size.width, box.size.height
        lines.append({"text": str(best[0].string()), "box": [x, 1 - y - h, x + w, 1 - y]})
    face = None if main_face is None else _face(main_face)
    return {"face": face, "others": [_face(f) for f in others], "lines": lines}


def main():
    want_text = "--text" in sys.argv[1:]
    json.dump([_read(path, want_text) for path in json.load(sys.stdin)], sys.stdout)


if __name__ == "__main__":
    main()
