import os
from .base import TranslateBase
from anthropic import Anthropic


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
            system=system_prompt(from_lang, to_lang),
            messages=[{"role": "user", "content": text}],
        )
        for block in response.content:
            if block.type == "text":
                return block.text
        return ""

    def translate_all(self, layout, from_lang, to_lang):
        # Batch translate: collect all text blocks, translate in one API call
        text_items = []
        for line in layout:
            if line.text:
                text_items.append(line.text)

        if not text_items:
            return layout

        batch_text = SEP.join(text_items)
        prompt = (
            f"Translate the following {len(text_items)} text blocks from {from_lang} to {to_lang}. "
            f"Blocks are separated by '{SEP}'. "
            "Return the translations in the same order, separated by the same separator. "
            "Keep all special characters. Return ONLY the translations."
        )
        response = self.client.messages.create(
            model=self.model,
            max_tokens=8192,
            temperature=0.2,
            system=prompt,
            messages=[{"role": "user", "content": batch_text}],
        )
        result_text = ""
        for block in response.content:
            if block.type == "text":
                result_text = block.text
                break

        translations = result_text.split(SEP)

        idx = 0
        for line in layout:
            if line.text:
                if idx < len(translations):
                    line.translated_text = translations[idx].strip()
                else:
                    line.translated_text = line.text
                idx += 1

        return layout
