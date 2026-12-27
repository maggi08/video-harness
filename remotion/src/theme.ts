// Цвета, шрифт и оформление всех надписей в одном месте. Тема — данные: новый стиль добавляется
// записью в `THEMES`, компоненты по имени стиля не ветвятся. Кегли и размеры блоков считает Python
// (вписывает текст в безопасную зону): у каждой темы там запись с метриками её шрифта
// (`harness/styles.py`), высота строки и поля плашки в обоих местах одни и те же.

/** Поля надписей слева и справа, px (в Python — `placement.SIDE_PX`). */
export const SIDE_PX = 80;

/** Плашка под титром и субтитрами: по строкам текста, поля в долях кегля. Горизонтальное поле —
 * тенью, чтобы перенос не менялся; добавки сверху и снизу выравнивают её по буквам. */
export type TextBox = {
  color: string;
  spreadEm: number;
  padTopEm: number;
  padBottomEm: number;
  radius: number;
};

export type Theme = {
  fontFamily: string;
  fontWeight: number;
  text: string;
  highlight: string;
  outline: string;
  lineHeight: { caption: number; hook: number };
  textTransform?: "uppercase";
  /** Есть — субтитры и титр всегда на плашке этого цвета. */
  captionBox?: TextBox;
  /** Кант и тень плашки субтитров поверх скриншота: белая плашка сливается с белой страницей.
   * Кант — внутри поля плашки, шире она не становится. */
  captionBoxEdge?: { color: string; width: number; shadow: string };
  hookBox?: TextBox;
  /** Цвет текста титра, если он не как у субтитров. */
  hookText?: string;
  /** Шапка с названием и полосой прогресса. */
  header?: {
    background: string;
    text: string;
    bar: string;
    track: string;
    radius: number;
  };
  /** Плашка под подписью на скриншоте — у темы без `captionBox`. */
  captionPlate?: { color: string; radius: number; spread: number };
  marker: { color: string; opacity: { multiply: number; screen: number } };
  /** Фон под скриншотом: тот же снимок, размытый и увеличенный. */
  screenshot: { backdrop: string; backdropScale: number };
  /** Плашка рядом с головой. */
  card: {
    background: string;
    text: string;
    accent: string;
    accentHeight: number;
    radius: number;
    shadow: string;
    /** На сколько px плашка въезжает снизу, пока проявляется. */
    slide: number;
    /** Сдвиг строк вниз в долях кегля: заглавные без хвостов иначе стоят выше середины. */
    textShift?: number;
  };
  /** Крупная цифра на весь экран поверх того же кадра. */
  digit: {
    backdrop: string;
    backdropScale: number;
    number: string;
    affix: string;
    caption: string;
    shadow: string;
    /** Добавка к пробелу в крупном числе (в Python — `digit_space_cut`). */
    wordSpacing?: string;
    /** Полоса под числом; её место в блоке считает Python (`digit_bar_px`). */
    bar?: { color: string; width: number; height: number; margin: number };
  };
};

const HIGHLIGHT = "#FFD600";

export const THEMES = {
  // «спокойный» — вид роликов v0.2. Системный жирный шрифт: казахские буквы (Ә Қ Ү Ұ Ғ Ң Ө І Һ)
  // есть в Helvetica Neue/Arial, без новых npm-пакетов (D5).
  calm: {
    fontFamily:
      '"Helvetica Neue", "Arial", "Arial Unicode MS", system-ui, sans-serif',
    fontWeight: 800,
    text: "#fff",
    highlight: HIGHLIGHT,
    outline:
      "0 0 8px rgba(0,0,0,0.9), 0 3px 6px rgba(0,0,0,0.8), 3px 3px 0 #000, -3px -3px 0 #000, 3px -3px 0 #000, -3px 3px 0 #000",
    lineHeight: { caption: 1.15, hook: 1.15 },
    captionPlate: { color: "rgba(0,0,0,0.65)", radius: 8, spread: 14 },
    marker: { color: "#FFE234", opacity: { multiply: 0.9, screen: 0.4 } },
    screenshot: {
      backdrop: "blur(40px) brightness(0.55)",
      backdropScale: 1.15,
    },
    card: {
      background: "#fff",
      text: "#111",
      accent: HIGHLIGHT,
      accentHeight: 12,
      radius: 28,
      shadow: "0 12px 40px rgba(0,0,0,0.45)",
      slide: 24,
    },
    digit: {
      backdrop: "blur(28px) brightness(0.4)",
      backdropScale: 1.12,
      number: HIGHLIGHT,
      affix: "#fff",
      caption: "#fff",
      shadow: "0 6px 24px rgba(0,0,0,0.6)",
    },
  },
  // «новостной»: узкий DIN Condensed заглавными, контрастные плашки
  news: {
    fontFamily: '"DIN Condensed", "Helvetica Neue", sans-serif',
    fontWeight: 700,
    text: "#111",
    highlight: "#D7141A",
    outline: "none",
    lineHeight: { caption: 1.25, hook: 1.25 },
    textTransform: "uppercase",
    captionBox: {
      color: "#fff",
      spreadEm: 0.12,
      padTopEm: 0.16,
      padBottomEm: 0,
      radius: 4,
    },
    captionBoxEdge: {
      color: "rgba(0,0,0,0.45)",
      width: 3,
      shadow: "0 6px 18px rgba(0,0,0,0.35)",
    },
    hookBox: {
      color: "#D7141A",
      spreadEm: 0.12,
      padTopEm: 0.16,
      padBottomEm: 0,
      radius: 4,
    },
    hookText: "#fff",
    marker: { color: "#FFE234", opacity: { multiply: 0.9, screen: 0.4 } },
    screenshot: {
      backdrop: "blur(40px) brightness(0.55)",
      backdropScale: 1.15,
    },
    card: {
      background: "#D7141A",
      text: "#fff",
      accent: "#fff",
      accentHeight: 0,
      radius: 6,
      shadow: "0 12px 40px rgba(0,0,0,0.45)",
      slide: 24,
      textShift: 0.12,
    },
    digit: {
      backdrop: "blur(28px) brightness(0.35)",
      backdropScale: 1.12,
      number: "#fff",
      affix: "#fff",
      caption: "#fff",
      shadow: "0 6px 24px rgba(0,0,0,0.6)",
      bar: { color: "#D7141A", width: 360, height: 16, margin: 12 },
    },
  },
  // «терминальный»: PT Mono на тёмных плашках, шапка и полоса прогресса. ₸ в PT Mono нет —
  // его рисует Helvetica Neue
  terminal: {
    fontFamily: '"PT Mono", "Helvetica Neue", monospace',
    fontWeight: 700,
    text: "#D8E1E8",
    highlight: "#3DF58B",
    outline: "none",
    lineHeight: { caption: 1.35, hook: 1.35 },
    captionBox: {
      color: "#0D1117",
      spreadEm: 0.14,
      padTopEm: 0,
      padBottomEm: 0,
      radius: 6,
    },
    hookBox: {
      color: "#0D1117",
      spreadEm: 0.14,
      padTopEm: 0,
      padBottomEm: 0,
      radius: 6,
    },
    marker: { color: "#3DF58B", opacity: { multiply: 0.6, screen: 0.4 } },
    screenshot: {
      backdrop: "blur(40px) brightness(0.4)",
      backdropScale: 1.15,
    },
    header: {
      background: "#0D1117",
      text: "#3DF58B",
      bar: "#3DF58B",
      track: "rgba(13,17,23,0.75)",
      radius: 6,
    },
    card: {
      background: "#0D1117",
      text: "#D8E1E8",
      accent: "#3DF58B",
      accentHeight: 8,
      radius: 8,
      shadow: "0 12px 40px rgba(0,0,0,0.45)",
      slide: 24,
    },
    digit: {
      backdrop: "blur(28px) brightness(0.25)",
      backdropScale: 1.12,
      number: "#3DF58B",
      wordSpacing: "-0.3em",
      affix: "#D8E1E8",
      caption: "#D8E1E8",
      shadow: "0 6px 24px rgba(0,0,0,0.6)",
    },
  },
} satisfies Record<string, Theme>;

export type ThemeKey = keyof typeof THEMES;
