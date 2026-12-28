"""Prepare only the pinned tokenizer, configuration and safetensors weights."""
from pathlib import Path

from data_pipeline.omni_fetch import fetch


BASE = ("https://huggingface.co/distilbert/distilbert-base-cased-distilled-squad/resolve/"
        "564e9b582944a57a3e586bbb98fd6f0a4118db7f/")
FILES = {
    "config.json":"0b5cb15ec08645604ef7085acfaf9c4131158ac22207a76634574cf2771b1515",
    "tokenizer.json":"a17c4dbf7a87e1789a01d3e17ad6cb6dd716c883d0e82fcd11eb525ece122e3e",
    "tokenizer_config.json":"0f6d13e6f4da6f9e24f22ada6bc3be571123d858d7c0c05a8a7cd55a9c23c2e8",
    "vocab.txt":"eeaa9875b23b04b4c54ef759d03db9d1ba1554838f8fb26c5d96fa551df93d02",
    "model.safetensors":"f198de8ef6e40aeccd6eaa86e34dde73c3bb4bf0e54003cd182a18c29a1811db",
}


if __name__=="__main__":
    folder = Path("train/runs/distil")
    folder.mkdir(parents=True,exist_ok=True)
    for name,digest in FILES.items():
        print(fetch(BASE+name,folder/name,digest))
