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
import { Header } from "./Header";
import { SIDE_PX, THEMES, type TextBox, type Theme } from "./theme";
import type {
  CaptionGroup,
  Hook,
  Music,
  TalkingHeadProps,
} from "./types";

// Кегль титра и групп субтитров приходит в props: Python вписывает текст в безопасную зону.
const HOOK_FADE_FRAMES = 6;

// Плашка под подписью на скриншоте: по строкам текста, поля — тенью, чтобы перенос не менялся.
const captionPlate = (
  plate: NonNullable<Theme["captionPlate"]>,
): React.CSSProperties => ({
  backgroundColor: plate.color,
  borderRadius: plate.radius,
  boxShadow: `0 0 0 ${plate.spread}px ${plate.color}`,
  boxDecorationBreak: "clone",
  WebkitBoxDecorationBreak: "clone",
});

// Плашка стиля — по строкам текста; поля в долях кегля (их знает `harness/styles.py`).
const textBox = (box: TextBox): React.CSSProperties => ({
  backgroundColor: box.color,
  borderRadius: box.radius,
  padding: `${box.padTopEm}em 0 ${box.padBottomEm}em`,
  boxShadow: `0 0 0 ${box.spreadEm}em ${box.color}`,
  boxDecorationBreak: "clone",
  WebkitBoxDecorationBreak: "clone",
});

// Та же плашка поверх скриншота, с кантом и тенью. Поле здесь — не тенью, а отступом с обратным
// полем (перенос и место букв те же): на стыке фона с тенью светлая тень оставляла бы волосок.
const edgedBox = (
  box: TextBox,
  edge: NonNullable<Theme["captionBoxEdge"]>,
): React.CSSProperties => ({
  ...textBox(box),
  padding: `${box.padTopEm + box.spreadEm}em ${box.spreadEm}em ${box.padBottomEm + box.spreadEm}em`,
  margin: `0 -${box.spreadEm}em`,
  boxShadow: `inset 0 0 0 ${edge.width}px ${edge.color}, ${edge.shadow}`,
});

// Плашка входит в поля кадра: строка уже на её поле с каждой стороны (так же считает Python).
const textBase = (
  theme: Theme,
  fontSize: number,
  box?: TextBox,
): React.CSSProperties => ({
  position: "absolute",
  left: SIDE_PX + (box?.spreadEm ?? 0) * fontSize,
  right: SIDE_PX + (box?.spreadEm ?? 0) * fontSize,
  margin: 0,
  fontFamily: theme.fontFamily,
  fontWeight: theme.fontWeight,
  color: theme.text,
  textAlign: "center",
  textShadow: theme.outline,
  overflowWrap: "anywhere",
  ...(theme.textTransform ? { textTransform: theme.textTransform } : {}),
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
        ...textBase(theme, group.fontSize, theme.captionBox),
        bottom: group.bottomPx,
        fontSize: group.fontSize,
        lineHeight: theme.lineHeight.caption,
      }}
    >
      <span
        style={
          theme.captionBox
            ? group.plate && theme.captionBoxEdge
              ? edgedBox(theme.captionBox, theme.captionBoxEdge)
              : textBox(theme.captionBox)
            : group.plate && theme.captionPlate
              ? captionPlate(theme.captionPlate)
              : undefined
        }
      >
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
        ...textBase(theme, hook.fontSize, theme.hookBox),
        top: hook.topPx,
        fontSize: hook.fontSize,
        lineHeight: theme.lineHeight.hook,
        // ровные строки без одинокого слова внизу; число строк то же, что при обычном переносе
        textWrap: "balance",
        opacity,
        ...(theme.hookText ? { color: theme.hookText } : {}),
      }}
    >
      {theme.hookBox ? (
        <span style={textBox(theme.hookBox)}>{hook.text}</span>
      ) : (
        hook.text
      )}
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
  theme: themeKey,
  header,
}) => {
  const theme: Theme = THEMES[themeKey ?? "calm"];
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
      {header ? <Header header={header} theme={theme} /> : null}
    </AbsoluteFill>
  );
};
