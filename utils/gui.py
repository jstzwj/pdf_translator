from pathlib import Path
from typing import Any

import gradio as gr
import requests

TRANSLATE_URL = "http://localhost:8765/translate_pdf/"
CLEAR_TEMP_URL = "http://localhost:8765/clear_temp_dir/"


def translate_request(
    progress=gr.Progress(),
    file: Any = None,
    from_lang: Any = None,
    to_lang: Any = None,
    from_page: int = 0,
    to_page: int = 0,
    both: bool = True,
) -> str:
    progress(0, desc="Translating PDF, please wait...")

    response = requests.post(
        TRANSLATE_URL,
        files={"input_pdf": open(file.name, "rb")},
        data={
            "from_lang": from_lang,
            "to_lang": to_lang,
            "p_from": from_page,
            "p_to": to_page,
            "side_by_side": both,
        },
    )

    if response.status_code == 200:
        progress(1, desc="Done!")
        with open("temp/translated.pdf", "wb") as f:
            f.write(response.content)
        return str("temp/translated.pdf")
    else:
        progress(1, desc=f"Error: {response.status_code}")
        print(f"An error occurred: {response.status_code}")
        return None


def create_gradio_app(langs):
    with gr.Blocks(theme="Soft") as demo:
        with gr.Column():
            title = gr.Markdown("## PDF Translator")
            file = gr.File(label="select file")

            from_lang = gr.Dropdown(label="from language", choices=langs, value="English")
            to_lang = gr.Dropdown(label="to language", choices=langs, value="Slovenian")
            from_page = gr.Number(label="from page")
            to_page = gr.Number(label="to page")
            both = gr.Checkbox(label="render side by side", value=True)

            btn = gr.Button(value="convert")
            translated_file = gr.File(label="translated file", file_types=[".pdf"])
            status = gr.Textbox(label="status", interactive=False)

            def translate_with_status(file, from_lang, to_lang, from_page, to_page, both):
                result = translate_request(
                    progress=gr.Progress(),
                    file=file,
                    from_lang=from_lang,
                    to_lang=to_lang,
                    from_page=from_page,
                    to_page=to_page,
                    both=both,
                )
                if result:
                    return result, "Translation complete! Click the file above to download."
                else:
                    return None, "Translation failed. Check server logs."

            btn.click(
                translate_with_status,
                inputs=[file, from_lang, to_lang, from_page, to_page, both],
                outputs=[translated_file, status],
            )

        return demo


if __name__ == "__main__":
    app = create_gradio_app()
    app.launch(share=True)
