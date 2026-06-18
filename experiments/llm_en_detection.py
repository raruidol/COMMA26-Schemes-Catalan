import json
import ollama
from ollama import chat
from ollama import ChatResponse
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


def preprocess_data(data_dict):
    final_data = []
    gold_labels = []

    for key in data_dict:
        text = data_dict[key][0]
        final_data.append(text)
        gold_labels.append(data_dict[key][1])

    return final_data, gold_labels


def make_predictions(dataset_predict, model):
    i = 1
    with open('prompt.txt') as f:
        prompt_base = f.read()
    pred_labels = []
    for sample in dataset_predict:
        print(i, '/', len(dataset_predict))
        prompt = prompt_base + ' "' + sample + '"\nREASONING TYPE: '

        #print(prompt)

        response: ChatResponse = chat(model=model, messages=[
            {
                'role': 'user',
                'content': prompt,
            },
        ])

        try:
            gen_label = response['message']['content'].strip()

        except:
            gen_label = ''

        repeat = True

        if gen_label.lower() in ["position to know argument", "ad hominem argument",
                     "popular acceptance", "defeasible rule-based argument", "argument based on cases",
                     "chained arguments with rules and cases", "discovery argument", "practical reasoning"]:
            repeat = False

        while repeat:
            print('Error, trying again...')

            response: ChatResponse = chat(model=model, messages=[
                {
                    'role': 'user',
                    'content': prompt,
                    'role': 'assistant',
                    'content': gen_label,
                    'role': 'user',
                    'content': 'The previous answer did not correspond to any of the 8 requested labels. The output label can be: "Position to Know Argument", "Ad Hominem Argument", "Popular Acceptance", "Defeasible Rule-based Argument", "Argument Based on Cases", "Chained Arguments with Rules and Cases", "Discovery Argument", "Practical Reasoning". Make sure to ONLY include the label name in your response.',
                },
            ])

            try:
                gen_label = response['message']['content'].strip()
            except:
                gen_label = ''

            #print(gen_label)
            if gen_label.lower() in ["position to know argument", "ad hominem argument",
                     "popular acceptance", "defeasible rule-based argument", "argument based on cases",
                     "chained arguments with rules and cases", "discovery argument", "practical reasoning"]:
                repeat = False

        pred_labels.append(gen_label)
        #print(pred_labels[-1])
        i+=1

    return pred_labels


def scheme_classification(full_data, list_models):

    dataset, gold_labels = preprocess_data(full_data)

    print('MAKING PREDICTIONS')
    predicted_labels_dict = {}
    for model in list_models:
        print('MODEL: ', model)
        predicted_labels = make_predictions(dataset, model)
        predicted_labels_dict[model] = predicted_labels


    return gold_labels, predicted_labels_dict


if __name__ == "__main__":

    f = open('translated.json', 'r')
    data = json.load(f)

    #model_list = ['qwen3.5:35b']
    model_list = ['gemma4:31b']
    gold, pred_dict = scheme_classification(data, model_list)

    encoding_dict = {"position to know argument":0, "ad hominem argument":1,
                    "popular acceptance":2, "defeasible rule-based argument":3, "argument based on cases":4,
                    "chained arguments with rules and cases":5, "discovery argument":6, "practical reasoning":7}

    for model in model_list:
        print('--------------------------------')
        print('Evaluating model: ', model)
        pred = pred_dict[model]
        encoded_gold = []
        encoded_pred = []
        for i in range(len(gold)):
            encoded_gold.append(encoding_dict[gold[i].lower()])
            encoded_pred.append(encoding_dict[pred[i].lower()])

        target_names = ["Position to Know Argument", "Ad Hominem Argument",
                         "Popular Acceptance", "Defeasible Rule-based Argument", "Argument Based on Cases",
                         "Chained Arguments with Rules and Cases", "Discovery Argument", "Practical Reasoning"]

        print(classification_report(gold, pred, target_names=target_names))

        print(confusion_matrix(gold, pred))


