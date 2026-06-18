import torch
from datasets import Dataset
from transformers import Trainer, AutoTokenizer, AutoModelForSequenceClassification
from torch.nn import functional as F
import os
import ctranslate2
import pyonmttok
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from huggingface_hub import snapshot_download
from sklearn.metrics import confusion_matrix

mt_model_dir = snapshot_download(repo_id="projecte-aina/aina-translator-ca-en", revision="main")
tokenizer_cat_en = pyonmttok.Tokenizer(mode="none", sp_model_path = mt_model_dir + "/spm.model")
model_cat_en = ctranslate2.Translator(mt_model_dir)

TOKENIZER = AutoTokenizer.from_pretrained("raruidol/RoBERTa-AF-Proc-Dial")
MODEL = AutoModelForSequenceClassification.from_pretrained("raruidol/RoBERTa-AF-Proc-Dial")


def translate(text_cat):
    tokenized = tokenizer_cat_en.tokenize(text_cat)
    translated = model_cat_en.translate_batch([tokenized[0]])
    text_en = tokenizer_cat_en.detokenize(translated[0][0]['tokens'])
    return text_en


def preprocess_data(data_list):
    data = {'text': []}
    gold_labels = []

    for sample in data_list:
        translated_text = translate(sample[0])
        data['text'].append(translated_text)
        gold_labels.append(sample[1])

    final_data = Dataset.from_dict(data)

    return final_data, gold_labels


def tokenize_sequence(samples):
    return TOKENIZER(samples["text"], padding=True, truncation=True)


def make_predictions(trainer, tknz_data):
    mapping_label = ["Position to Know Argument", "Ad Hominem Argument",
                     "Popular Acceptance", "Defeasible Rule-based Argument", "Argument Based on Cases",
                     "Chained Arguments with Rules and Cases", "Discovery Argument", "Practical Reasoning"]

    predicted_logprobs = trainer.predict(tknz_data)

    probs = []
    pred_labels_num = []
    pred_labels_txt = []
    for sample in predicted_logprobs.predictions:
        torch_logits = torch.from_numpy(sample)
        prob = F.softmax(torch_logits, dim=-1).numpy()
        probs.append(prob)
        #print(probs)
        #if probabilities > 0.7:
        #    labels.append(np.argmax(sample, axis=-1))
        pred_labels_num.append(np.argmax(sample, axis=-1))
        #else:
        #    labels.append(-1)

        pred_labels_txt.append(mapping_label[np.argmax(sample, axis=-1)])

    return pred_labels_txt


def scheme_classification(full_data):
    # Generate a HF Dataset from all the debate-arguments
    dataset, gold_labels = preprocess_data(full_data)

    # Inference Pipeline
    #pl = pipeline("text-classification", model=MODEL, tokenizer=TOKENIZER)

    # Tokenize the Dataset.
    tokenized_data = dataset.map(tokenize_sequence, batched=True)

    # Instantiate HF Trainer for inference.
    trainer = Trainer(MODEL)

    # Predict the list of labels for all the arguments.
    predicted_labels = make_predictions(trainer, tokenized_data)

    # Prepare the output file.
    #out = output(debate_ids, probabilities, full_data)

    return gold_labels, predicted_labels


if __name__ == "__main__":

    data = []
    for file in os.listdir("../data/vivesdebate-schemes/"):
        df = pd.read_csv("../data/vivesdebate-schemes/" + file, delimiter=';')
        for index, row in df.iterrows():
            data.append([row['Text_CAT'], row['Label']])

    gold, pred = scheme_classification(data)

    encoding_dict = {"Position to Know Argument":0, "Ad Hominem Argument":1,
                    "Popular Acceptance":2, "Defeasible Rule-based Argument":3, "Argument Based on Cases":4,
                    "Chained Arguments with Rules and Cases":5, "Discovery Argument":6, "Practical Reasoning":7}

    encoded_gold = []
    encoded_pred = []
    for i in range(len(gold)):
        encoded_gold.append(encoding_dict[gold[i]])
        encoded_pred.append(encoding_dict[pred[i]])

    target_names = ["Position to Know Argument", "Ad Hominem Argument",
                     "Popular Acceptance", "Defeasible Rule-based Argument", "Argument Based on Cases",
                     "Chained Arguments with Rules and Cases", "Discovery Argument", "Practical Reasoning"]

    print(classification_report(gold, pred, target_names=target_names))

    print(confusion_matrix(gold, pred))


