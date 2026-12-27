import React from "react";
import { useCurrentFrame, useVideoConfig } from "remotion";
import { SIDE_PX, type Theme } from "./theme";
import type { HeaderBar } from "./types";

// Шапка «терминального»: название одной строкой и полоса прогресса весь ролик. Строку, кегль и
// место считает `harness/cards.py`.
export const Header: React.FC<{ header: HeaderBar; theme: Theme }> = ({
  header,
  theme,
}) => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();
  const colors = theme.header;
  if (!colors) {
    return null;
  }
  return (
    <>
      {header.text ? (
        <div
          style={{
            position: "absolute",
            left: SIDE_PX,
            right: SIDE_PX,
            top: header.top,
            height: header.height,
            display: "flex",
            justifyContent: "center",
          }}
        >
          <div
            style={{
              paddingInline: header.padX,
              borderRadius: colors.radius,
              backgroundColor: colors.background,
              color: colors.text,
              fontFamily: theme.fontFamily,
              fontWeight: theme.fontWeight,
              fontSize: header.fontSize,
              lineHeight: `${header.height}px`,
              whiteSpace: "pre",
            }}
          >
            {header.text}
          </div>
        </div>
      ) : null}
      <div
        style={{
          position: "absolute",
          left: SIDE_PX,
          right: SIDE_PX,
          top: header.barTop,
          height: header.barHeight,
          backgroundColor: colors.track,
        }}
      >
        <div
          style={{
            width: `${((frame + 1) / durationInFrames) * 100}%`,
            height: "100%",
            backgroundColor: colors.bar,
          }}
        />
      </div>
    </>
  );
};
