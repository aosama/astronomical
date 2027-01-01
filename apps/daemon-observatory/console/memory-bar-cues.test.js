// Overview memory bar tests: neighbouring segments can be as close as 1.0:1
// in lightness, so the bars promise a cue that does not depend on hue. Every
// other segment in bar order is hatched, each legend swatch repeats its
// segment's hatch, and the stylesheet draws both the hatch and a gap at each
// boundary. These tests hold the markup and overview.css to that promise.

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const consoleMarkup = fs.readFileSync(path.join(__dirname, "index.html"), "utf8");
const overviewStylesheet = fs.readFileSync(path.join(__dirname, "overview.css"), "utf8");
const PART_ATTRIBUTES = ["data-memory-part", "data-limit-part"];

function memoryBarSegments(markup) {
    const memoryBars = [];
    for (const barMatch of markup.matchAll(/<div class="overview-memory-bar"[^>]*>([\s\S]*?)<\/div>\s*<\/div>/g)) {
        const segments = [];
        for (const segmentMatch of barMatch[1].matchAll(/<div [^>]*class="overview-memory-seg" (data-(?:memory|limit)-part)="([a-z-]+)"( data-hatched)?/g)) {
            segments.push({ partAttribute: segmentMatch[1], part: segmentMatch[2], isHatched: Boolean(segmentMatch[3]) });
        }
        memoryBars.push(segments);
    }
    return memoryBars;
}

function coloredSegments(segments) {
    const colorlessParts = new Set(["spare"]);
    return segments.filter((segment) => !colorlessParts.has(segment.part));
}

function neighboursWithTheSameHatch(segments) {
    const clashingPairs = [];
    for (let segmentPosition = 1; segmentPosition < segments.length; segmentPosition += 1) {
        const [previousSegment, currentSegment] = [segments[segmentPosition - 1], segments[segmentPosition]];
        if (previousSegment.isHatched === currentSegment.isHatched) {
            clashingPairs.push(`${previousSegment.part} beside ${currentSegment.part}`);
        }
    }
    return clashingPairs;
}

test("should_find_both_memory_bars_with_their_segments", () => {
    const memoryBars = memoryBarSegments(consoleMarkup);
    assert.equal(memoryBars.length, 2);
    assert.deepEqual(memoryBars.map((segments) => segments.length), [4, 8]);
});

test("should_alternate_the_hatch_between_neighbouring_colored_segments", () => {
    for (const segments of memoryBarSegments(consoleMarkup)) {
        assert.deepEqual(neighboursWithTheSameHatch(coloredSegments(segments)), []);
    }
});

test("should_repeat_each_segments_hatch_on_its_legend_swatch", () => {
    for (const segments of memoryBarSegments(consoleMarkup)) {
        for (const segment of segments) {
            const swatchPattern = new RegExp(`class="overview-memory-swatch" ${segment.partAttribute}="${segment.part}"( data-hatched)?`);
            const swatchMatch = consoleMarkup.match(swatchPattern);
            assert.ok(swatchMatch, `${segment.part} has a legend swatch`);
            assert.equal(Boolean(swatchMatch[1]), segment.isHatched, `${segment.part}'s swatch matches its segment`);
        }
    }
});

test("should_report_two_solid_neighbours_as_a_clash", () => {
    const solidNeighbours = [
        { part: "experts", isHatched: false },
        { part: "model-core", isHatched: false },
    ];
    assert.deepEqual(neighboursWithTheSameHatch(solidNeighbours), ["experts beside model-core"]);
});

test("should_draw_the_hatch_after_the_colors_and_a_gap_at_each_boundary", () => {
    const hatchRulePosition = overviewStylesheet.indexOf(".overview-memory-seg[data-hatched], .overview-memory-swatch[data-hatched]");
    assert.notEqual(hatchRulePosition, -1, "overview.css hatches marked segments and swatches");
    for (const partAttribute of PART_ATTRIBUTES) {
        const lastColorRulePosition = overviewStylesheet.lastIndexOf(`.overview-memory-seg[${partAttribute}=`);
        assert.ok(lastColorRulePosition < hatchRulePosition, `the hatch follows every ${partAttribute} colour rule`);
    }
    assert.match(overviewStylesheet, /\.overview-memory-seg \+ \.overview-memory-seg \{ box-shadow: inset 2px 0 0 var\(--panel\); \}/);
});
