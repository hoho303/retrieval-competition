import json

class Dataset:
    def __init__(self, dataset_path: str = "dataset/test_input.jsonl"):
        self.dataset_path = dataset_path

    def load_data(self, label: bool = False):
        list_data = []

        with open(self.dataset_path, encoding="utf-8") as file:
            for line in file:
                data = json.loads(line)
                if label:
                    expected_output = data["expected"]
                    gt_ids = expected_output["references"]
                    # sample {"id": "1", "input": "What is the capital of France?", "label": ["296215_320_0_0", "296215_303_0_0", "296215_318_0_0", "296215_299_0_0"]}
                    data = {"id": data["id"], "input": data["query"], "label": gt_ids}
                else:
                    # sample {"id": "1", "input": "What is the capital of France?"}
                    data = {"id": data["id"], "input": data["query"]}
                list_data.append(data)

        return list_data