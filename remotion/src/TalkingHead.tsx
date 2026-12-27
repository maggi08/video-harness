import React from "react";
import {
  AbsoluteFill,
  Audio,
  interpolate,
  Sequence,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { BaseVideo } from "./BaseVideo";
import { Inserts } from "./Inserts";
import type {
  CaptionGroup,
  Hook,
  Music,
  TalkingHeadProps,
} from "./types";

// Кегль титра и групп субтитров приходит в props: Python вписывает текст в безопасную зону.
// Системный жирный шрифт: казахские буквы (Ә Қ Ү Ұ Ғ Ң Ө І Һ) есть в Helvetica Neue/Arial,
// без новых npm-пакетов (D5).
const FONT_FAMILY =
  '"Helvetica Neue", "Arial", "Arial Unicode MS", system-ui, sans-serif';
const CAPTION_LINE = 1.15;
const HOOK_LINE = 1.15;
const SIDE_PX = 80;
const HOOK_FADE_FRAMES = 6;
const HIGHLIGHT = "#FFD600";
const OUTLINE =
  "0 0 8px rgba(0,0,0,0.9), 0 3px 6px rgba(0,0,0,0.8), 3px 3px 0 #000, -3px -3px 0 #000, 3px -3px 0 #000, -3px 3px 0 #000";

// Плашка под подписью на скриншоте: по строкам текста, поля — тенью, чтобы перенос не менялся.
const PLATE_COLOR = "rgba(0,0,0,0.65)";
const PLATE: React.CSSProperties = {
  backgroundColor: PLATE_COLOR,
  borderRadius: 8,
  boxShadow: `0 0 0 14px ${PLATE_COLOR}`,
  boxDecorationBreak: "clone",
  WebkitBoxDecorationBreak: "clone",
};

const textBase: React.CSSProperties = {
  position: "absolute",
  left: SIDE_PX,
  right: SIDE_PX,
  margin: 0,
  fontFamily: FONT_FAMILY,
  fontWeight: 800,
  color: "#fff",
  textAlign: "center",
  textShadow: OUTLINE,
  overflowWrap: "anywhere",
};

const Captions: React.FC<{ groups: CaptionGroup[] }> = ({ groups }) => {
  const frame = useCurrentFrame();
  const group = groups.find((g) => frame >= g.startFrame && frame < g.endFrame);
  if (!group) {
    return null;
  }
  // Подпись растёт вверх от нижней границы зоны; зазор (хвосты букв, поле OCR) считает Python.
  return (
    <p
      style={{
        ...textBase,
        bottom: group.bottomPx,
        fontSize: group.fontSize,
        lineHeight: CAPTION_LINE,
      }}
    >
      <span style={group.plate ? PLATE : undefined}>
        {group.words.map((word, i) => {
          const next = group.words[i + 1];
          const active =
            frame >= word.startFrame && (!next || frame < next.startFrame);
          return (
            <span
              key={`${group.startFrame}-${word.startFrame}-${word.text}`}
              style={{ color: active ? HIGHLIGHT : "#fff" }}
            >
              {i > 0 ? " " : ""}
              {word.text}
            </span>
          );
        })}
      </span>
    </p>
  );
};

const HookTitle: React.FC<{ hook: Hook }> = ({ hook }) => {
  const frame = useCurrentFrame();
  // Титр виден с кадра 0 (приёмка читает текст в первых кадрах): плавно только уходит.
  const fadeStart = Math.max(1, hook.endFrame - HOOK_FADE_FRAMES);
  const opacity = interpolate(
    frame,
    [0, fadeStart, Math.max(fadeStart + 1, hook.endFrame)],
    [1, 1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
  );
  return (
    <p
      style={{
        ...textBase,
        top: hook.topPx,
        fontSize: hook.fontSize,
        lineHeight: HOOK_LINE,
        // ровные строки без одинокого слова внизу; число строк то же, что при обычном переносе
        textWrap: "balance",
        opacity,
      }}
    >
      {hook.text}
    </p>
  );
};

const MusicTrack: React.FC<{ music: Music }> = ({ music }) => {
  const { fps } = useVideoConfig();
  const times = music.gain.map(([t]) => t * fps);
  const values = music.gain.map(([, g]) => g);
  return (
    <Audio
      src={staticFile(music.src)}
      loop
      volume={(frame) =>
        times.length < 2
          ? (values[0] ?? 1)
          : interpolate(frame, times, values, {
              extrapolateLeft: "clamp",
              extrapolateRight: "clamp",
            })
      }
    />
  );
};

export const TalkingHead: React.FC<TalkingHeadProps> = ({
  videoSrc,
  groups,
  hook,
  music,
  zooms,
  inserts,
}) => {
  return (
    <AbsoluteFill style={{ backgroundColor: "#000" }}>
      <BaseVideo src={videoSrc} zooms={zooms} />
      <Inserts inserts={inserts} />
      {music ? <MusicTrack music={music} /> : null}
      <Captions groups={groups} />
      {hook ? (
        <Sequence durationInFrames={hook.endFrame}>
          <HookTitle hook={hook} />
        </Sequence>
      ) : null}
    </AbsoluteFill>
  );
};
