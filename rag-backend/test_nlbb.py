import os
from transformers import AutoTokenizer
import ctranslate2

MODEL_NAME = "facebook/nllb-200-distilled-600M"
OUTPUT_DIR = "./models/nllb-200-600m-int8"

def setup_model():
    # 1. Download and convert to INT8 CTranslate2 format if not already done
    if not os.path.exists(OUTPUT_DIR):
        print(f"--> Converting {MODEL_NAME} to INT8 CTranslate2 format on CPU...")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        from ctranslate2.converters import TransformersConverter
        converter = TransformersConverter(MODEL_NAME)
        converter.convert(OUTPUT_DIR, quantization="int8", force=True)
        print("--> Conversion complete!")
    else:
        print(f"--> Found existing INT8 model at {OUTPUT_DIR}")

def test_translation():
    setup_model()
    
    print("--> Loading tokenizer and CTranslate2 INT8 model onto CPU...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    translator = ctranslate2.Translator(OUTPUT_DIR, device="cpu")
    
    # Cloud Computing test question in Burmese: "What is Infrastructure as a Service?"
    burmese_question = "အခြေခံအဆောက်အအုံကို ဝန်ဆောင်မှုတစ်ခုအနေဖြင့် (IaaS) ဆိုသည်မှာ အဘယ်နည်း။"
    
    print(f"\nOriginal (Burmese): {burmese_question}")
    
    # --- Step 1: Burmese (mya_Mymr) -> English (eng_Latn) ---
    tokenizer.src_lang = "mya_Mymr"
    source_tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(burmese_question))

    results = translator.translate_batch(
        [source_tokens],
        target_prefix=[["eng_Latn"]],
        beam_size=4,
    )

    translated_tokens = results[0].hypotheses[0][1:]  # skip leading "eng_Latn"
    english_text = tokenizer.decode(
        tokenizer.convert_tokens_to_ids(translated_tokens),
        skip_special_tokens=True,
    )
    print(f"Translated (English): {english_text}")

    # --- Step 2: English (eng_Latn) -> Burmese (mya_Mymr) ---
    tokenizer.src_lang = "eng_Latn"
    source_tokens_en = tokenizer.convert_ids_to_tokens(tokenizer.encode(english_text))

    results_my = translator.translate_batch(
        [source_tokens_en],
        target_prefix=[["mya_Mymr"]],
        beam_size=4,
    )

    back_tokens = results_my[0].hypotheses[0][1:]  # skip leading "mya_Mymr"
    back_burmese_text = tokenizer.decode(
        tokenizer.convert_tokens_to_ids(back_tokens),
        skip_special_tokens=True,
    )
    print(f"Roundtrip Back (Burmese): {back_burmese_text}")

if __name__ == "__main__":
    test_translation()