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
};
