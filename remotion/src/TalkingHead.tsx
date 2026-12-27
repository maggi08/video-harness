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
import { Cards } from "./Cards";
import { Inserts } from "./Inserts";
import { THEME, type Theme } from "./theme";
import type {
  CaptionGroup,
  Hook,
  Music,
  TalkingHeadProps,
} from "./types";

// Кегль титра и групп субтитров приходит в props: Python вписывает текст в безопасную зону.
const SIDE_PX = 80;
const HOOK_FADE_FRAMES = 6;

// Плашка под подписью на скриншоте: по строкам текста, поля — тенью, чтобы перенос не менялся.
const captionPlate = (theme: Theme): React.CSSProperties => ({
  backgroundColor: theme.captionPlate.color,
  borderRadius: theme.captionPlate.radius,
  boxShadow: `0 0 0 ${theme.captionPlate.spread}px ${theme.captionPlate.color}`,
  boxDecorationBreak: "clone",
  WebkitBoxDecorationBreak: "clone",
});

const textBase = (theme: Theme): React.CSSProperties => ({
  position: "absolute",
  left: SIDE_PX,
  right: SIDE_PX,
  margin: 0,
  fontFamily: theme.fontFamily,
  fontWeight: theme.fontWeight,
  color: theme.text,
  textAlign: "center",
  textShadow: theme.outline,
  overflowWrap: "anywhere",
});

const Captions: React.FC<{ groups: CaptionGroup[]; theme: Theme }> = ({
  groups,
  theme,
}) => {
  const frame = useCurrentFrame();
  const group = groups.find((g) => frame >= g.startFrame && frame < g.endFrame);
  if (!group) {
    return null;
  }
  // Подпись растёт вверх от нижней границы зоны; зазор (хвосты букв, поле OCR) считает Python.
  return (
    <p
      style={{
        ...textBase(theme),
        bottom: group.bottomPx,
        fontSize: group.fontSize,
        lineHeight: theme.lineHeight.caption,
      }}
    >
      <span style={group.plate ? captionPlate(theme) : undefined}>
        {group.words.map((word, i) => {
          const next = group.words[i + 1];
          const active =
            frame >= word.startFrame && (!next || frame < next.startFrame);
          return (
            <span
              key={`${group.startFrame}-${word.startFrame}-${word.text}`}
              style={{ color: active ? theme.highlight : theme.text }}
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

const HookTitle: React.FC<{ hook: Hook; theme: Theme }> = ({
  hook,
  theme,
}) => {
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
        ...textBase(theme),
        top: hook.topPx,
        fontSize: hook.fontSize,
        lineHeight: theme.lineHeight.hook,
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
  cards,
  sounds,
}) => {
  const theme = THEME;
  return (
    <AbsoluteFill style={{ backgroundColor: "#000" }}>
      <BaseVideo
        src={videoSrc}
        zooms={zooms}
        dimmed={(cards ?? []).filter((card) => card.type === "digit")}
        theme={theme}
      />
      <Inserts inserts={inserts} theme={theme} />
      <Cards cards={cards} theme={theme} />
      {(sounds ?? []).map((sound) => (
        <Sequence
          key={sound.startFrame}
          from={sound.startFrame}
          durationInFrames={sound.durationFrames}
        >
          <Audio src={staticFile(sound.src)} volume={sound.gain} />
        </Sequence>
      ))}
      {music ? <MusicTrack music={music} /> : null}
      <Captions groups={groups} theme={theme} />
      {hook ? (
        <Sequence durationInFrames={hook.endFrame}>
          <HookTitle hook={hook} theme={theme} />
        </Sequence>
      ) : null}
    </AbsoluteFill>
  );
};
