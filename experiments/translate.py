import os
import ctranslate2
import pyonmttok
import json
import pandas as pd
from huggingface_hub import snapshot_download

mt_model_dir = snapshot_download(repo_id="projecte-aina/aina-translator-ca-en", revision="main")
tokenizer_cat_en = pyonmttok.Tokenizer(mode="none", sp_model_path = mt_model_dir + "/spm.model")
model_cat_en = ctranslate2.Translator(mt_model_dir)


def translate(text_cat):
    tokenized = tokenizer_cat_en.tokenize(text_cat)
    translated = model_cat_en.translate_batch([tokenized[0]])
    text_en = tokenizer_cat_en.detokenize(translated[0][0]['tokens'])
    return text_en


if __name__ == "__main__":

    data = {}
    i = 0
    for file in os.listdir("../data/vivesdebate-schemes/"):
        df = pd.read_csv("../data/vivesdebate-schemes/" + file, delimiter=';')
        for index, row in df.iterrows():
            data[i] = [translate(row['Text_CAT']), row['Label']]
            i += 1

    with open('translated.json', 'w+') as fp:
        json.dump(data, fp, ensure_ascii=False, indent=4)





