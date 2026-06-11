import json

max_num = 4
count = 0
data_list = []
with open("results/predictions_gpt_5_5.jsonl", "r", encoding="utf-8") as file:
    for line in file:
        data = json.loads(line)
        if len(data["retrieved_doc_ids"]) > max_num:
            data["retrieved_doc_ids"] = data["retrieved_doc_ids"][:max_num]
            data["scores"] = data["scores"][:max_num]
        data_list.append(data)
        
with open("results/predictions.jsonl", "w", encoding="utf-8") as file:
    for data in data_list:
        file.write(json.dumps(data, ensure_ascii=False) + "\n")

