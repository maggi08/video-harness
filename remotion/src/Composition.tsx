import { AbsoluteFill, Composition } from "remotion";
import { TalkingHead } from "./TalkingHead";
import type { TalkingHeadProps } from "./types";
import { FPS, HEIGHT, WIDTH } from "./types";

export { FPS, HEIGHT, WIDTH };

export const EmptyReel: React.FC = () => {
  return <AbsoluteFill style={{ backgroundColor: "#000" }} />;
};

export const EmptyComposition: React.FC = () => {
  return (
    <Composition
      id="Empty"
      component={EmptyReel}
      durationInFrames={FPS}
      fps={FPS}
      width={WIDTH}
      height={HEIGHT}
    />
  );
};

const defaultProps: TalkingHeadProps = {
  videoSrc: "rough.mp4",
  durationInFrames: FPS,
  groups: [],
  hook: null,
  music: null,
};

export const TalkingHeadComposition: React.FC = () => {
  return (
    <Composition
      id="TalkingHead"
      component={TalkingHead}
      durationInFrames={FPS}
      fps={FPS}
      width={WIDTH}
      height={HEIGHT}
      defaultProps={defaultProps}
      calculateMetadata={({ props }) => ({
        durationInFrames: Math.max(1, props.durationInFrames),
      })}
    />
  );
};
