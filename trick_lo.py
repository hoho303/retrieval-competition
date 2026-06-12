import json

max_num = 5
count = 0
data_list = []
with open("results/predictions_real.jsonl", "r", encoding="utf-8") as file:
    for line in file:
        data = json.loads(line)
        if len(data["retrieved_doc_ids"]) > max_num:
            data["retrieved_doc_ids"] = data["retrieved_doc_ids"][:max_num]
            data["scores"] = data["scores"][:max_num]
        
        sorted_indices = sorted(range(len(data["scores"])), key=lambda i: data["scores"][i], reverse=True)
        data["retrieved_doc_ids"] = [data["retrieved_doc_ids"][i] for i in sorted_indices]
        data["scores"] = [data["scores"][i] for i in sorted_indices]

        filtered_doc_ids = []
        filtered_scores = []
        for doc_id, score in zip(data["retrieved_doc_ids"], data["scores"]):
            if score >= 0.1:
                num_split = doc_id.split("_")
                if len(num_split) == 4:
                    filtered_doc_ids.append(doc_id)
                    filtered_scores.append(score)

        data["retrieved_doc_ids"] = filtered_doc_ids
        data["scores"] = filtered_scores

        data_list.append(data)
        
with open("results/predictions.jsonl", "w", encoding="utf-8") as file:
    for data in data_list:
        file.write(json.dumps(data, ensure_ascii=False) + "\n")
