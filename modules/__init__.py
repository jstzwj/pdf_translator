

def load_translator(cfg: dict):
    if cfg['type'] == 'anthropic':
        from .translate.anthropic_claude import TranslateAnthropic
        translator = TranslateAnthropic()
        translator.init(cfg)
        return translator
    if cfg['type'] == 'openai':
        from .translate.openai_gpt import TranslateOpenAIGPT
        translator = TranslateOpenAIGPT()
        translator.init(cfg)
        return translator

    raise("unknown translator")

def load_layout_engine(cfg: dict):
    if cfg['type'] == 'dit':
        from .layout.ditod import DiTLayout
        engine = DiTLayout()
        engine.init(cfg)
        return engine
    if cfg['type'] == 'pp_doclayout_v2':
        from .layout.pp_doclayout_v2 import PPDocLayoutV2
        engine = PPDocLayoutV2()
        engine.init(cfg)
        return engine
    if cfg['type'] == 'mineru':
        from .layout.mineru_layout import MineruLayout
        engine = MineruLayout()
        engine.init(cfg)
        return engine

    raise("unknown layout engine")

def load_ocr_engine(cfg: dict):
    if cfg['type'] == 'paddleocr_vl':
        from .ocr.paddle import PaddleOCRVL
        engine = PaddleOCRVL()
        engine.init(cfg)
        return engine
    if cfg['type'] == 'mineru':
        from .ocr.mineru_ocr import MineruOCR
        engine = MineruOCR()
        engine.init(cfg)
        return engine

    raise("unknown ocr engine")

def load_font_engine(cfg: dict):
    if cfg['type'] == 'simple':
        from .font.simple import SimpleFont
        engine = SimpleFont()
        engine.init(cfg)
        return engine

    raise("unknown font engine")
