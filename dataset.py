import json

class Dataset:
    def __init__(self, dataset_path: str = "dataset/test_input.jsonl"):
        self.dataset_path = dataset_path

    def load_data(self):
        list_data = []

        with open(self.dataset_path, encoding="utf-8") as file:
            for line in file:
                data = json.loads(line)
                data = {"id": data["id"], "input": data["query"]}
                list_data.append(data)

        return list_data