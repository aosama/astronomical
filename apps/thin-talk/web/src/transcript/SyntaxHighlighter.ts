import hljs from "highlight.js/lib/core";
import bash from "highlight.js/lib/languages/bash";
import c from "highlight.js/lib/languages/c";
import cpp from "highlight.js/lib/languages/cpp";
import css from "highlight.js/lib/languages/css";
import diff from "highlight.js/lib/languages/diff";
import go from "highlight.js/lib/languages/go";
import ini from "highlight.js/lib/languages/ini";
import java from "highlight.js/lib/languages/java";
import javascript from "highlight.js/lib/languages/javascript";
import json from "highlight.js/lib/languages/json";
import markdown from "highlight.js/lib/languages/markdown";
import plaintext from "highlight.js/lib/languages/plaintext";
import python from "highlight.js/lib/languages/python";
import rust from "highlight.js/lib/languages/rust";
import shell from "highlight.js/lib/languages/shell";
import sql from "highlight.js/lib/languages/sql";
import swift from "highlight.js/lib/languages/swift";
import typescript from "highlight.js/lib/languages/typescript";
import xml from "highlight.js/lib/languages/xml";
import yaml from "highlight.js/lib/languages/yaml";

// Registering curated languages on highlight.js/lib/core instead of importing
// highlight.js/lib/common avoids bundling rarely used grammars (such as vbnet,
// perl, php-template, r, lua, and wasm), reclaiming ~200+ KB of bundle headroom
// while keeping syntax highlighting synchronous for streaming code blocks.
const CURATED_LANGUAGES = [
  ["bash", bash],
  ["c", c],
  ["cpp", cpp],
  ["css", css],
  ["diff", diff],
  ["go", go],
  ["ini", ini],
  ["java", java],
  ["javascript", javascript],
  ["json", json],
  ["markdown", markdown],
  ["plaintext", plaintext],
  ["python", python],
  ["rust", rust],
  ["shell", shell],
  ["sql", sql],
  ["swift", swift],
  ["typescript", typescript],
  ["xml", xml],
  ["yaml", yaml],
] as const;

let languagesRegistered = false;

/** Returns the shared highlight.js instance with Thin Talk's curated language set registered once. */
export function syntaxHighlighter(): typeof hljs {
  if (!languagesRegistered) {
    for (const [languageName, grammar] of CURATED_LANGUAGES) {
      hljs.registerLanguage(languageName, grammar);
    }
    languagesRegistered = true;
  }
  return hljs;
}
