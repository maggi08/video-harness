// Цвета, шрифт и оформление всех надписей в одном месте. Тема — данные: новый стиль добавляется
// записью в `THEMES`. Кегли и размеры блоков считает Python (вписывает текст в безопасную зону);
// при другом шрифте ему нужна своя таблица ширин знаков (`placement.char_em`).
export type Theme = {
  fontFamily: string;
  fontWeight: number;
  text: string;
  highlight: string;
  outline: string;
  lineHeight: { caption: number; hook: number };
  /** Плашка под подписью на скриншоте. */
  captionPlate: { color: string; radius: number; spread: number };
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
  };
  /** Крупная цифра на весь экран поверх того же кадра. */
  digit: {
    backdrop: string;
    backdropScale: number;
    number: string;
    affix: string;
    caption: string;
    shadow: string;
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
} satisfies Record<string, Theme>;

export const THEME: Theme = THEMES.calm;
