/**
 * Shared SVG icon builders using `createElementNS` so views share one vector
 * source without duplicating raw SVG markup via `innerHTML`.
 */
const SVG_NAMESPACE = "http://www.w3.org/2000/svg";

type SvgChildSpec = {
  readonly tag: "path" | "circle" | "rect";
  readonly attrs: Readonly<Record<string, string>>;
};

function createSvgIcon(viewBox: string, children: readonly SvgChildSpec[], className?: string): SVGSVGElement {
  const svg = document.createElementNS(SVG_NAMESPACE, "svg");
  svg.setAttribute("viewBox", viewBox);
  svg.setAttribute("aria-hidden", "true");
  if (className !== undefined) {
    svg.setAttribute("class", className);
  }
  for (const childSpec of children) {
    const child = document.createElementNS(SVG_NAMESPACE, childSpec.tag);
    for (const [attrName, attrValue] of Object.entries(childSpec.attrs)) {
      child.setAttribute(attrName, attrValue);
    }
    svg.appendChild(child);
  }
  return svg;
}

function strokePath(pathData: string, strokeWidth: string, includeRoundJoin = true): SvgChildSpec {
  return {
    tag: "path",
    attrs: {
      d: pathData,
      fill: "none",
      stroke: "currentColor",
      "stroke-width": strokeWidth,
      "stroke-linecap": "round",
      ...(includeRoundJoin ? { "stroke-linejoin": "round" } : {}),
    },
  };
}

export function createPaperclipIcon(): SVGSVGElement {
  return createSvgIcon("0 0 24 24", [
    strokePath("M21.4 11.1l-9.2 9.2a5.5 5.5 0 0 1-7.8-7.8l9.2-9.2a3.7 3.7 0 0 1 5.2 5.2l-9.2 9.2a1.8 1.8 0 0 1-2.6-2.6l8.5-8.5", "1.8"),
  ]);
}

export function createFileIcon(): SVGSVGElement {
  return createSvgIcon("0 0 24 24", [strokePath("M6 3h9l4 4v14H6zM14 3v5h5", "1.7")]);
}

export function createSearchIcon(): SVGSVGElement {
  return createSvgIcon("0 0 16 16", [
    { tag: "circle", attrs: { cx: "7", cy: "7", r: "4.5", stroke: "currentColor", "stroke-width": "1.5", fill: "none" } },
    strokePath("M10.5 10.5L14 14", "1.5", false),
  ]);
}

export function createChevronUpIcon(): SVGSVGElement {
  return createSvgIcon("0 0 16 16", [strokePath("M4 10l4-4 4 4", "1.6")]);
}

export function createChevronDownIcon(): SVGSVGElement {
  return createSvgIcon("0 0 16 16", [strokePath("M4 6l4 4 4-4", "1.6")]);
}

export function createCloseIcon(): SVGSVGElement {
  return createSvgIcon("0 0 16 16", [strokePath("M4.5 4.5l7 7M11.5 4.5l-7 7", "1.6", false)]);
}

export function createReasoningIcon(): SVGSVGElement {
  return createSvgIcon("0 0 24 24", [
    strokePath("M12 3a7 7 0 0 0-4.2 12.6c.7.6 1.2 1.4 1.2 2.4h6c0-1 .5-1.8 1.2-2.4A7 7 0 0 0 12 3zM9.5 21h5", "1.7"),
  ]);
}

export function createSlidersIcon(): SVGSVGElement {
  return createSvgIcon("0 0 24 24", [
    strokePath("M4 7h16M4 17h16", "1.7", false),
    { tag: "circle", attrs: { cx: "9", cy: "7", r: "2.2", fill: "var(--surface)", stroke: "currentColor", "stroke-width": "1.7" } },
    { tag: "circle", attrs: { cx: "15", cy: "17", r: "2.2", fill: "var(--surface)", stroke: "currentColor", "stroke-width": "1.7" } },
  ]);
}

export function createMicrophoneIcon(): SVGSVGElement {
  return createSvgIcon("0 0 24 24", [
    { tag: "rect", attrs: { x: "9", y: "3", width: "6", height: "11", rx: "3", fill: "none", stroke: "currentColor", "stroke-width": "1.8" } },
    strokePath("M5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21M8.5 21h7", "1.8"),
  ]);
}

export function createSpinnerIcon(className?: string): SVGSVGElement {
  return createSvgIcon(
    "0 0 16 16",
    [{ tag: "circle", attrs: { cx: "8", cy: "8", r: "5.5", fill: "none", stroke: "currentColor", "stroke-width": "1.8", "stroke-dasharray": "22 12", "stroke-linecap": "round" } }],
    className,
  );
}

export function createPinIcon(): SVGSVGElement {
  return createSvgIcon("0 0 16 16", [
    { tag: "path", attrs: { d: "M9.8 2.2l4 4-1.4 1.4-1.1-.3-2.4 2.4.5 2.1-1.2 1.2-2.2-2.2-3.2 3.2-.8-.8 3.2-3.2L3 7.8l1.2-1.2 2.1.5 2.4-2.4-.3-1.1z", fill: "currentColor" } },
  ]);
}

/** Multi-bar waveform glyph distinguishing live Voice Mode from single-clip Dictation. */
export function createVoiceWaveformIcon(): SVGSVGElement {
  return createSvgIcon("0 0 24 24", [
    strokePath("M4 10v4M8 7v10M12 4v16M16 7v10M20 10v4", "2", false),
  ]);
}

export function createMicMutedIcon(): SVGSVGElement {
  return createSvgIcon("0 0 24 24", [
    { tag: "rect", attrs: { x: "9", y: "3", width: "6", height: "11", rx: "3", fill: "none", stroke: "currentColor", "stroke-width": "1.8" } },
    strokePath("M5.5 11a6.5 6.5 0 0 0 10.6 5M12 17.5V21M8.5 21h7M4 4l16 16", "1.8"),
  ]);
}

export function createSendNowIcon(): SVGSVGElement {
  return createSvgIcon("0 0 16 16", [
    strokePath("M3 13L13 3M13 3H6M13 3v7", "1.7"),
  ]);
}

export function createEndVoiceIcon(): SVGSVGElement {
  return createSvgIcon("0 0 16 16", [
    { tag: "rect", attrs: { x: "3.5", y: "3.5", width: "9", height: "9", rx: "2", fill: "currentColor" } },
  ]);
}
