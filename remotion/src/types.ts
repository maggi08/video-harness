import type { ThemeKey } from "./theme";

export const WIDTH = 1080;
export const HEIGHT = 1920;
export const FPS = 30;

export type CaptionWord = {
  text: string;
  /** Кадр, с которого слово выделено. */
  startFrame: number;
};

export type CaptionGroup = {
  startFrame: number;
  endFrame: number;
  /** Кегль, px: Python вписал группу в безопасную зону. */
  fontSize: number;
  /** Отступ нижнего края блока от низа кадра, px: Python считает от кегля (хвосты букв, поле OCR). */
  bottomPx: number;
  words: CaptionWord[];
  /** Тёмная плашка под текстом: подпись лежит на скриншоте. */
  plate?: boolean;
};

export type Hook = {
  text: string;
  endFrame: number;
  /** Кегль, px: Python вписал титр в безопасную зону. */
  fontSize: number;
  /** Отступ верхнего края блока от верха кадра, px: Python считает от кегля. */
  topPx: number;
};

export type Music = {
  /** Имя файла в public-папке рендера. */
  src: string;
  /** Ключевые кадры громкости: [секунды, множитель]. Между ними — линейно. */
  gain: [number, number][];
};

/** План крупности: с `startFrame` картинка увеличена в `scale` раз вокруг точки (x, y) кадра. */
export type Shot = {
  startFrame: number;
  scale: number;
  x: number;
  y: number;
  /** Кадры плавного наезда от прошлого плана; 0 — скачок (склейка). */
  rampFrames: number;
};

/** Перебивка или скриншот на кадрах [startFrame, endFrame). */
export type Insert = {
  startFrame: number;
  endFrame: number;
  media: "video" | "photo" | "screenshot";
  /** Имя файла в public-папке рендера. */
  src: string;
  /** Скриншот: место картинки в начале вставки, px кадра. */
  box?: { left: number; top: number; width: number; height: number };
  /** Скриншот: во сколько раз наезд увеличит картинку к концу. */
  zoomTo?: number;
  /** Скриншот: доля высоты картинки, вокруг которой идёт наезд; нет — середина. */
  zoomOrigin?: number;
  /** Полосы маркера в долях картинки. */
  markers?: { left: number; top: number; width: number; height: number }[];
  blend?: "multiply" | "screen";
  /** Скриншот под титром: выше этой строки кадра (px) страница не видна. */
  clipTop?: number;
};

/** Плашка рядом с головой: строки и место посчитаны в Python. */
export type PlateCard = {
  type: "plate";
  startFrame: number;
  endFrame: number;
  lines: string[];
  fontSize: number;
  lineHeight: number;
  top: number;
  height: number;
  padX: number;
};

/** Крупная цифра на весь экран поверх размытого кадра. */
export type DigitCard = {
  type: "digit";
  startFrame: number;
  endFrame: number;
  prefix: string;
  /** Значение из файла буква в букву. */
  number: string;
  suffix: string;
  /** Единица словом — отдельной строкой под числом; пусто — её нет. */
  unit: string;
  unitSize: number;
  /** Что стоит вместо числа на первых кадрах (счёт). */
  steps: string[];
  fontSize: number;
  affixSize: number;
  numberHeight: number;
  gap: number;
  captionLines: string[];
  captionSize: number;
  lineHeight: number;
  top: number;
};

export type Card = PlateCard | DigitCard;

/** Звук появления вставки. */
export type Sound = {
  startFrame: number;
  durationFrames: number;
  /** Имя файла в public-папке рендера. */
  src: string;
  /** Множитель амплитуды: Python считает от громкости голоса. */
  gain: number;
};

/** Шапка весь ролик: название на плашке (пусто — его нет) и полоса прогресса; места — из Python. */
export type HeaderBar = {
  text: string;
  fontSize: number;
  top: number;
  height: number;
  padX: number;
  barTop: number;
  barHeight: number;
};

export type TalkingHeadProps = {
  videoSrc: string;
  durationInFrames: number;
  groups: CaptionGroup[];
  hook: Hook | null;
  music: Music | null;
  /** Только в режиме «динамика». */
  zooms?: Shot[];
  inserts?: Insert[];
  cards?: Card[];
  sounds?: Sound[];
  /** Запись в `THEMES`; нет — `спокойный`. */
  theme?: ThemeKey;
  header?: HeaderBar;
};
