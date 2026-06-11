from dataset import Dataset
from repositories.law_repository import LawRepository
import asyncio
from config.database import POSTGRES_DB
import json

POSTGRES_DB.init_db()
law_repository = LawRepository()

def save_train_type_ids():
    dataset = Dataset(dataset_path="dataset/train.jsonl")
    data = dataset.load_data(label=True)

    law_ids = []
    for item in data:
        gt_ids = item["label"]
        law_codes = [int(gt_id.split("_")[0]) for gt_id in gt_ids]
        law_ids.extend(law_codes)
    law_ids = list(set(law_ids))

    _, type_ids = asyncio.run(law_repository.get_type_ids_by_law_ids(law_ids))

    with open("dataset/train_type_id.csv", "w", encoding="utf-8") as file:
        for type_id in type_ids:
            file.write(f"{type_id}\n")

def save_predictions_type_ids():
    with open("results/predictions.jsonl", "r", encoding="utf-8") as file:
        law_ids = []
        for line in file:
            data = json.loads(line)
            retrieved_doc_ids = data["retrieved_doc_ids"]
            law_codes = [int(code.split("_")[0]) for code in retrieved_doc_ids]
            law_ids.extend(law_codes)
    law_ids = list(set(law_ids))
    _, type_ids = asyncio.run(law_repository.get_type_ids_by_law_ids(law_ids))
    with open("results/predictions_type_id.csv", "w", encoding="utf-8") as file:
        for type_id in type_ids:
            file.write(f"{type_id}\n")

def main():
    save_predictions_type_ids()

if __name__ == "__main__":
    main()