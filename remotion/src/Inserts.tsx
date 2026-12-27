import React from "react";
import {
  AbsoluteFill,
  Img,
  interpolate,
  OffthreadVideo,
  Sequence,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import type { Theme } from "./theme";
import type { Insert } from "./types";

// Перебивки и скриншоты поверх базовой картинки. Голос идёт из базового видео: вставка без звука.
// Геометрию (место скриншота, рамки маркера) считает `harness/inserts.py`.
const COVER: React.CSSProperties = {
  width: "100%",
  height: "100%",
  objectFit: "cover",
};
const MARKER_SECONDS = 0.4;

const Screenshot: React.FC<{
  insert: Insert;
  length: number;
  theme: Theme;
}> = ({ insert, length, theme }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const {
    box,
    markers = [],
    blend = "multiply",
    zoomTo = 1,
    zoomOrigin = 0.5,
    clipTop = 0,
  } = insert;
  const source = staticFile(insert.src);
  const scale = interpolate(frame, [0, Math.max(1, length - 1)], [1, zoomTo], {
    extrapolateRight: "clamp",
  });
  const drawn = interpolate(frame, [0, MARKER_SECONDS * fps], [0, 1], {
    extrapolateRight: "clamp",
  });
  return (
    <AbsoluteFill style={{ overflow: "hidden", backgroundColor: "#000" }}>
      <Img
        src={source}
        style={{
          ...COVER,
          filter: theme.screenshot.backdrop,
          transform: `scale(${theme.screenshot.backdropScale})`,
        }}
      />
      {box ? (
        // пока висит титр, страница видна только ниже него
        <AbsoluteFill style={{ top: clipTop, overflow: "hidden" }}>
          <div
            style={{
              position: "absolute",
              left: box.left,
              top: box.top - clipTop,
              width: box.width,
              height: box.height,
              transform: `scale(${scale})`,
              // наезд вокруг маркера (или верха высокой страницы): он остаётся на месте
              transformOrigin: `50% ${zoomOrigin * 100}%`,
            }}
          >
            <Img src={source} style={{ width: "100%", height: "100%" }} />
            {markers.map((mark) => (
              <div
                key={`${mark.left}-${mark.top}`}
                style={{
                  position: "absolute",
                  left: `${mark.left * 100}%`,
                  top: `${mark.top * 100}%`,
                  width: `${mark.width * drawn * 100}%`,
                  height: `${mark.height * 100}%`,
                  backgroundColor: theme.marker.color,
                  mixBlendMode: blend,
                  // на тёмной странице умножение не видно: там полоса осветляет и бледнее
                  opacity: theme.marker.opacity[blend],
                }}
              />
            ))}
          </div>
        </AbsoluteFill>
      ) : null}
    </AbsoluteFill>
  );
};

const Content: React.FC<{ insert: Insert; length: number; theme: Theme }> = ({
  insert,
  length,
  theme,
}) => {
  if (insert.media === "video") {
    return <OffthreadVideo src={staticFile(insert.src)} style={COVER} muted />;
  }
  if (insert.media === "photo") {
    return <Img src={staticFile(insert.src)} style={COVER} />;
  }
  return <Screenshot insert={insert} length={length} theme={theme} />;
};

export const Inserts: React.FC<{ inserts?: Insert[]; theme: Theme }> = ({
  inserts,
  theme,
}) => (
  <>
    {(inserts ?? []).map((insert) => {
      const length = insert.endFrame - insert.startFrame;
      return (
        <Sequence
          key={insert.startFrame}
          from={insert.startFrame}
          durationInFrames={length}
        >
          <Content insert={insert} length={length} theme={theme} />
        </Sequence>
      );
    })}
  </>
);
