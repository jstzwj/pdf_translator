import os
from .base import TranslateBase
from anthropic import Anthropic
from anthropic.types import ThinkingConfigDisabledParam

THINKING_DISABLED = ThinkingConfigDisabledParam(type="disabled")


def system_prompt(from_lang, to_lang):
    p = "You are an %s-to-%s translator. " % (from_lang, to_lang)
    p += "Keep all special characters and HTML tags as in the source text. Return only %s translation." % to_lang
    return p


langs = [
    "Albanian", "Arabic", "Armenian", "Awadhi", "Azerbaijani",
    "Bashkir", "Basque", "Belarusian", "Bengali", "Bhojpuri",
    "Bosnian", "Brazilian Portuguese", "Bulgarian",
    "Cantonese (Yue)", "Catalan", "Chhattisgarhi", "Chinese",
    "Croatian", "Czech", "Danish", "Dogri", "Dutch",
    "English", "Estonian", "Faroese", "Finnish", "French",
    "Galician", "Georgian", "German", "Greek", "Gujarati",
    "Haryanvi", "Hindi", "Hungarian", "Indonesian", "Irish",
    "Italian", "Japanese", "Javanese", "Kannada", "Kashmiri",
    "Kazakh", "Konkani", "Korean", "Kyrgyz", "Latvian",
    "Lithuanian", "Macedonian", "Maithili", "Malay", "Maltese",
    "Mandarin", "Mandarin Chinese", "Marathi", "Marwari",
    "Min Nan", "Moldovan", "Mongolian", "Montenegrin", "Nepali",
    "Norwegian", "Oriya", "Pashto", "Persian (Farsi)", "Polish",
    "Portuguese", "Punjabi", "Rajasthani", "Romanian", "Russian",
    "Sanskrit", "Santali", "Serbian", "Sindhi", "Sinhala",
    "Slovak", "Slovene", "Slovenian", "Ukrainian", "Urdu",
    "Uzbek", "Vietnamese", "Welsh", "Wu",
]

SEP = "\n---TEXT_BLOCK_SEP---\n"


class TranslateAnthropic(TranslateBase):
    def init(self, cfg: dict):
        base_url = cfg.get("base_url") or os.environ.get("ANTHROPIC_BASE_URL")
        api_key = cfg.get("api_key") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        self.model = cfg.get("model", "claude-sonnet-4-20250514")
        self.client = Anthropic(base_url=base_url, api_key=api_key)

    def get_languages(self):
        return langs

    def translate(self, text: str, from_lang="ENGLISH", to_lang="CHINESE") -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            temperature=0.2,
            thinking=THINKING_DISABLED,
            system=system_prompt(from_lang, to_lang),
            messages=[{"role": "user", "content": text}],
        )
        for block in response.content:
            if block.type == "text":
                return block.text
        return ""

    def translate_all(self, layout, from_lang, to_lang):
        from tqdm import tqdm

        # Translate each block individually for reliability
        for line in tqdm(layout, desc="Translating blocks"):
            if line.text:
                try:
                    response = self.client.messages.create(
                        model=self.model,
                        max_tokens=2048,
                        temperature=0.2,
                        thinking=THINKING_DISABLED,
                        system=system_prompt(from_lang, to_lang),
                        messages=[{"role": "user", "content": line.text}],
                    )
                    for block in response.content:
                        if block.type == "text":
                            line.translated_text = block.text.strip()
                            break
                    else:
                        line.translated_text = line.text
                except Exception as e:
                    print(f"Translation error: {e}, using original text")
                    line.translated_text = line.text

        return layout
