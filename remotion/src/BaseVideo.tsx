import React from "react";
import { OffthreadVideo, staticFile, useCurrentFrame } from "remotion";
import type { Theme } from "./theme";
import type { Shot } from "./types";

// Базовая картинка ролика с наездами. Преобразование то же, что в `harness/zoom.py`: точка p
// встаёт в t + scale·p; пока scale не меньше 1, а опорная точка внутри кадра, полей по краям нет.
const transformOf = ({ scale, x, y }: Shot) =>
  [scale, x * (1 - scale), y * (1 - scale)] as const;

const transformAt = (shots: Shot[], frame: number) => {
  let index = -1;
  while (index + 1 < shots.length && shots[index + 1].startFrame <= frame) {
    index++;
  }
  if (index < 0) {
    return null;
  }
  const shot = shots[index];
  const target = transformOf(shot);
  const done = frame - shot.startFrame + 1;
  if (!shot.rampFrames || done >= shot.rampFrames || index === 0) {
    return target;
  }
  const eased = 1 - (1 - done / shot.rampFrames) ** 3;
  const start = transformOf(shots[index - 1]);
  return target.map((value, i) => start[i] + (value - start[i]) * eased);
};

export const BaseVideo: React.FC<{
  src: string;
  zooms?: Shot[];
  /** Отрезки, где кадр — только фон под крупной цифрой: размыт и затемнён, без наезда. */
  dimmed?: { startFrame: number; endFrame: number }[];
  theme: Theme;
}> = ({ src, zooms, dimmed, theme }) => {
  const frame = useCurrentFrame();
  const backdrop = dimmed?.some(
    (span) => frame >= span.startFrame && frame < span.endFrame,
  );
  const moved = zooms ? transformAt(zooms, frame) : null;
  const style: React.CSSProperties = {
    width: "100%",
    height: "100%",
    objectFit: "cover",
  };
  if (backdrop) {
    style.filter = theme.digit.backdrop;
    style.transform = `scale(${theme.digit.backdropScale})`;
  } else if (moved) {
    const [scale, x, y] = moved;
    style.transformOrigin = "0 0";
    style.transform = `translate(${x}px, ${y}px) scale(${scale})`;
  }
  return <OffthreadVideo src={staticFile(src)} style={style} />;
};
