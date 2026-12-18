/** Kokoro's voice names start with a language letter and a gender letter,
 * then the voice's own name: `af_heart` is an American English female voice
 * called Heart. */
const KOKORO_VOICE_NAME = /^([abefhijpz])([fm])_([a-z]+)$/;

const KOKORO_LANGUAGES: Record<string, string> = {
  a: "American English",
  b: "British English",
  e: "Spanish",
  f: "French",
  h: "Hindi",
  i: "Italian",
  j: "Japanese",
  p: "Brazilian Portuguese",
  z: "Mandarin Chinese",
};

/**
 * The words a person reads for a voice in a menu. A name that follows
 * Kokoro's convention reads as "Heart · American English · female"; any other
 * name is shown as the engine spells it, since guessing would mislabel it.
 */
export function voiceLabel(voiceName: string): string {
  const nameParts = KOKORO_VOICE_NAME.exec(voiceName);
  if (nameParts === null) {
    return voiceName;
  }
  const [, languageLetter = "", genderLetter = "", ownName = ""] = nameParts;
  const language = KOKORO_LANGUAGES[languageLetter] ?? "";
  const gender = genderLetter === "f" ? "female" : "male";
  const displayName = ownName.charAt(0).toUpperCase() + ownName.slice(1);
  return `${displayName} · ${language} · ${gender}`;
}
