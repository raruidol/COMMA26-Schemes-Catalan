from ollama import chat
from ollama import ChatResponse
import os
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

#MODEL = 'qwen3.5:35b'
MODEL = 'gemma4:31b'

def generate(prompt):
    response: ChatResponse = chat(model=MODEL, messages=[
        {
            'role': 'user',
            'content': prompt,
        },
    ])

    gen_label = response['message']['content'].strip()

    repeat = True

    try:
        if int(gen_label) in [0, 1, 2, 3, 4, 5, 6, 7]:
            repeat = False

    except:
        if gen_label.lower() in ["position to know argument", "ad hominem argument",
                                 "popular acceptance", "defeasible rule-based argument", "argument based on cases",
                                 "chained arguments with rules and cases", "discovery argument", "practical reasoning"]:
            repeat = False

    while repeat:
        print('Error, trying again...')

        response: ChatResponse = chat(model=MODEL, messages=[
            {
                'role': 'user',
                'content': prompt,
                'role': 'assistant',
                'content': gen_label,
                'role': 'user',
                'content': "La resposta anterior no corresponia a cap de les 8 etiquetes sol·licitades. L'etiqueta de sortida pot ser: 'Position to Know Argument', 'Ad Hominem Argument', 'Popular Acceptance', 'Defeasible Rule-based Argument', 'Argument Based on Cases', 'Chained Arguments with Rules and Cases', 'Discovery Argument', 'Practical Reasoning'. Assegureu-vos d'incloure NOMÉS el nom de l'etiqueta a la vostra resposta.",
            },
        ])

        gen_label = response['message']['content'].strip()

        try:
            if int(gen_label) in [0, 1, 2, 3, 4, 5, 6, 7]:
                repeat = False

        except:
            if gen_label.lower() in ["position to know argument", "ad hominem argument",
                                     "popular acceptance", "defeasible rule-based argument", "argument based on cases",
                                     "chained arguments with rules and cases", "discovery argument",
                                     "practical reasoning"]:
                repeat = False

    return gen_label


if __name__ == "__main__":

    encoding_dict = {"position to know argument": 0, "ad hominem argument": 1,
                     "popular acceptance": 2, "defeasible rule-based argument": 3, "argument based on cases": 4,
                     "chained arguments with rules and cases": 5, "discovery argument": 6, "practical reasoning": 7}

    with open('prompt_cat.txt') as f:
        prompt_base = f.read()

    gold_labels = []
    pred_labels = []
    i = 0
    for file in os.listdir("../vivesdebate-7D-schemes"):
        j = 0
        print(i, '/', len(os.listdir("../vivesdebate-7D-schemes")))
        df = pd.read_csv("../vivesdebate-7D-schemes" + file, delimiter=';')
        for index, row in df.iterrows():
            print(j, '/', len(df.index))
            gold_labels.append(row['Label'])

            argument = row['Text_CAT']

            #print(argument)

            prompt = prompt_base + ' "' + argument + '"\nTIPUS DE RAONAMENT: '

            predicted = generate(prompt)

            print(predicted)
            print(row['Label'])
            print('----------------')
            j += 1

            pred_labels.append(predicted)
        i += 1

    encoded_gold = []
    encoded_pred = []
    for i in range(len(gold_labels)):
        encoded_gold.append(encoding_dict[gold_labels[i].lower()])
        encoded_pred.append(encoding_dict[pred_labels[i].lower()])

    target_names = ["Position to Know Argument", "Ad Hominem Argument",
                    "Popular Acceptance", "Defeasible Rule-based Argument", "Argument Based on Cases",
                    "Chained Arguments with Rules and Cases", "Discovery Argument", "Practical Reasoning"]

    print(classification_report(gold_labels, pred_labels, target_names=target_names))

    print(confusion_matrix(gold_labels, pred_labels))
