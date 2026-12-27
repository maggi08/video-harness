import React from "react";
import { useCurrentFrame } from "remotion";
import type { Theme } from "./theme";
import type { Card, DigitCard, PlateCard } from "./types";

// Плашки и крупная цифра. Строки, кегли и места считает `harness/cards.py`; здесь только рисование.
const PLATE_IN_FRAMES = 6;

const Lines: React.FC<{ lines: string[] }> = ({ lines }) => (
  <>
    {lines.map((line, i) => (
      <div key={`${i}-${line}`} style={{ whiteSpace: "pre" }}>
        {line}
      </div>
    ))}
  </>
);

const Plate: React.FC<{ card: PlateCard; theme: Theme; frame: number }> = ({
  card,
  theme,
  frame,
}) => {
  const done = Math.min(1, (frame + 1) / PLATE_IN_FRAMES);
  const eased = 1 - (1 - done) ** 3;
  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        right: 0,
        top: card.top,
        height: card.height,
        display: "flex",
        justifyContent: "center",
        opacity: done,
        transform: `translateY(${theme.card.slide * (1 - eased)}px)`,
      }}
    >
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          justifyContent: "center",
          alignItems: "center",
          paddingInline: card.padX,
          borderRadius: theme.card.radius,
          backgroundColor: theme.card.background,
          boxShadow: theme.card.shadow,
          borderBottom: `${theme.card.accentHeight}px solid ${theme.card.accent}`,
          color: theme.card.text,
          fontFamily: theme.fontFamily,
          fontWeight: theme.fontWeight,
          fontSize: card.fontSize,
          lineHeight: card.lineHeight,
          ...(theme.textTransform
            ? { textTransform: theme.textTransform }
            : {}),
        }}
      >
        {theme.card.textShift ? (
          <div
            style={{
              position: "relative",
              top: `${theme.card.textShift}em`,
              textAlign: "center",
            }}
          >
            <Lines lines={card.lines} />
          </div>
        ) : (
          <Lines lines={card.lines} />
        )}
      </div>
    </div>
  );
};

const Digit: React.FC<{ card: DigitCard; theme: Theme; frame: number }> = ({
  card,
  theme,
  frame,
}) => {
  // счёт — готовые строки из Python; после них стоит значение из файла буква в букву
  const shown = frame < card.steps.length ? card.steps[frame] : card.number;
  const affix: React.CSSProperties = {
    fontSize: card.affixSize,
    color: theme.digit.affix,
    whiteSpace: "pre",
  };
  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        right: 0,
        top: card.top,
        textAlign: "center",
        fontFamily: theme.fontFamily,
        fontWeight: theme.fontWeight,
        fontVariantNumeric: "tabular-nums",
        textShadow: theme.digit.shadow,
        ...(theme.textTransform ? { textTransform: theme.textTransform } : {}),
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "center",
          alignItems: "baseline",
          height: card.numberHeight,
          fontSize: card.fontSize,
          lineHeight: `${card.numberHeight}px`,
        }}
      >
        {/* приставка, число и слитный суффикс центрируются вместе; цифры одной ширины
            (tabular-nums), поэтому сдвиг бывает только когда знаков в числе прибавляется */}
        <span style={affix}>{card.prefix}</span>
        <span
          style={{
            color: theme.digit.number,
            whiteSpace: "pre",
            wordSpacing: theme.digit.wordSpacing,
          }}
        >
          {shown}
        </span>
        <span style={affix}>{card.suffix}</span>
      </div>
      {card.unit ? (
        <div
          style={{
            color: theme.digit.affix,
            fontSize: card.unitSize,
            lineHeight: card.lineHeight,
            whiteSpace: "pre",
          }}
        >
          {card.unit}
        </div>
      ) : null}
      {theme.digit.bar ? (
        <div
          style={{
            width: theme.digit.bar.width,
            height: theme.digit.bar.height,
            margin: `${theme.digit.bar.margin}px auto`,
            backgroundColor: theme.digit.bar.color,
          }}
        />
      ) : null}
      <div
        style={{
          marginTop: card.gap,
          color: theme.digit.caption,
          fontSize: card.captionSize,
          lineHeight: card.lineHeight,
        }}
      >
        <Lines lines={card.captionLines} />
      </div>
    </div>
  );
};

export const Cards: React.FC<{ cards?: Card[]; theme: Theme }> = ({
  cards,
  theme,
}) => {
  const frame = useCurrentFrame();
  const card = (cards ?? []).find(
    (c) => frame >= c.startFrame && frame < c.endFrame,
  );
  if (!card) {
    return null;
  }
  const local = frame - card.startFrame;
  return card.type === "plate" ? (
    <Plate card={card} theme={theme} frame={local} />
  ) : (
    <Digit card={card} theme={theme} frame={local} />
  );
};
