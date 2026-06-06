import re
from abc import ABC, abstractmethod
from pathlib import Path

from pyvi import ViTokenizer
from underthesea import text_normalize

from config.cfg import ACRONYMS_PATH, STOPWORD_QUESTION_PATH, TEENCODE_PATH
from datastore.models import DocumentPayload

# print(f"Đường dẫn tương đối: {relative_path}")


def _read_lines(path: str) -> list[str]:
    if not Path(path).exists():
        return []

    with open(path, encoding="utf-8") as file:
        return file.read().split("\n")


STOPWORD_QUESTION = _read_lines(STOPWORD_QUESTION_PATH)


class Preprocess(ABC):
    """
    The Abstract Class defines a template method that contains a skeleton of
    some algorithm, composed of calls to (usually) abstract primitive
    operations.

    Concrete subclasses should implement these operations, but leave the
    template method itself intact.
    """

    def __init__(self) -> None:
        read_acronyms = _read_lines(ACRONYMS_PATH)
        self.acronyms = {item.split("#")[0]: item.split("#")[1] for item in read_acronyms}
        self.teencode = _read_lines(TEENCODE_PATH)

    def preprocess_documents(self, documents: list[DocumentPayload]) -> list[DocumentPayload]:
        for document in documents:
            text = document.text
            preprocessed_text = self.template_method([text])
            document.text = preprocessed_text[0]
        return documents

    def preprocess_query(self, query: str) -> str:
        preprocessed_text = self.template_method([query])
        return preprocessed_text[0]

    def template_method(self, text: list[str]) -> list[str]:
        """
        The template method defines the skeleton of an algorithm.
        """
        # logger.debug("Preprocess template_method")
        preprocessed_texts = self.normalize(text)
        preprocessed_texts = self.private_method(preprocessed_texts)
        preprocessed_texts = self.remove_acronyms(preprocessed_texts)
        preprocessed_texts = self.word_tokenizer(preprocessed_texts)
        preprocessed_texts = self.remove_stopwords(preprocessed_texts)
        preprocessed_texts = self.remove_punctuation(preprocessed_texts)
        # logger.debug(preprocessed_texts)
        return preprocessed_texts

    def normalize(self, text: list[str]) -> list[str]:
        list_text = []
        for text_tmp in text:
            list_text.append(text_normalize(text_tmp.lower()))
        return list_text

    def remove_acronyms(self, text: list[str]) -> list[str]:
        list_text = []
        for text_tmp in text:
            list_text_tmp = re.split(r"([\s.,?])", text_tmp)
            for i in list_text_tmp:
                if i in self.acronyms:
                    list_text_tmp[list_text_tmp.index(i)] = self.acronyms[i]
            list_text.append(" ".join(list_text_tmp))
        return list_text

    def remove_punctuation(self, text: list[str]) -> list[str]:
        return [" ".join((re.sub(r"[^\w\s]", "", line)).split()) for line in text]

    @abstractmethod
    def remove_stopwords(self, text: list[str]) -> list[str]:
        pass

    @abstractmethod
    def word_tokenizer(self, text: list[str]) -> list[str]:
        pass

    @abstractmethod
    def private_method(self, text: list[str]) -> list[str]:
        pass


class ClassificationPreprocess(Preprocess):
    def remove_stopwords(self, text: list[str]) -> list[str]:
        list_text = [line.split() for line in text]
        stopword_question = set(STOPWORD_QUESTION)
        list_text = [" ".join(list(filter(lambda word: word not in stopword_question, line))) for line in list_text]
        return list_text

    def word_tokenizer(self, text: list[str]) -> list[str]:
        list_text = [re.sub(r"-", "", line) for line in text]
        return [ViTokenizer.tokenize(line) for line in list_text]

    def private_method(self, text: list[str]) -> list[str]:
        return text


class SentenceBertPreprocess(Preprocess):
    def remove_stopwords(self, text: list[str]) -> list[str]:
        # list_text = [line.split() for line in text]
        # stopword_question = set(STOPWORD_QUESTION)
        # list_text =[ ' '.join(list(filter(lambda word: word not in stopword_question, line))) for line in list_text]
        return text

    def word_tokenizer(self, text: list[str]) -> list[str]:
        list_text = [re.sub(r"-", "", line) for line in text]
        return [ViTokenizer.tokenize(line) for line in list_text]

    def private_method(self, text: list[str]) -> list[str]:
        return text


class EmbeddingPreprocess(Preprocess):
    def remove_stopwords(self, text: list[str]) -> list[str]:
        # list_text = [line.split() for line in text]
        # stopword_question = set(STOPWORD_QUESTION)
        # list_text = [" ".join(list(filter(lambda word: word not in stopword_question, line))) for line in list_text]
        return text

    def word_tokenizer(self, text: list[str]) -> list[str]:
        # list_text = [re.sub(r"-", "", line) for line in text]
        # return [ViTokenizer.tokenize(line) for line in list_text]
        return text

    def private_method(self, text: list[str]) -> list[str]:
        return text


class EmbeddingQQPreprocess(Preprocess):
    def remove_stopwords(self, text: list[str]) -> list[str]:
        # list_text = [line.split() for line in text]
        # stopword_question = set(STOPWORD_QUESTION)
        # list_text =[ ' '.join(list(filter(lambda word: word not in stopword_question, line))) for line in list_text]
        return text

    def word_tokenizer(self, text: list[str]) -> list[str]:
        list_text = [re.sub(r"-", "", line) for line in text]
        return [ViTokenizer.tokenize(line) for line in list_text]

    def private_method(self, text: list[str]) -> list[str]:
        return text


class EmbeddingQAPreprocess(Preprocess):
    def remove_stopwords(self, text: list[str]) -> list[str]:
        list_text = [line.split() for line in text]
        stopword_question = set(STOPWORD_QUESTION)
        list_text = [" ".join(list(filter(lambda word: word not in stopword_question, line))) for line in list_text]
        return list_text

    def word_tokenizer(self, text: list[str]) -> list[str]:
        list_text = [re.sub(r"-", "", line) for line in text]
        return [ViTokenizer.tokenize(line) for line in list_text]

    def private_method(self, text: list[str]) -> list[str]:
        return text


class EmbeddingTVPLPreprocess(Preprocess):
    def remove_stopwords(self, text: list[str]) -> list[str]:
        return text
        list_text = [line.split() for line in text]
        stopword_question = set(STOPWORD_QUESTION)
        list_text = [" ".join(list(filter(lambda word: word not in stopword_question, line))) for line in list_text]
        return list_text

    def word_tokenizer(self, text: list[str]) -> list[str]:
        list_text = [re.sub(r"-", "", line) for line in text]
        return [ViTokenizer.tokenize(line) for line in list_text]

    def private_method(self, text: list[str]) -> list[str]:
        pattern = r"(\bhttps?://\S+|\bftp://\S+|\bfile://\S+|\/\S+|[a-zA-Z]:\\\S+|www\.\S+)"
        text = [re.sub(pattern, "", line) for line in text]
        return text

    def remove_punctuation(self, text: list[str]) -> list[str]:
        # Sửa đổi hàm remove_punctuation ở đây
        # Ví dụ: loại bỏ tất cả các ký tự đặc biệt ngoại trừ dấu hỏi và dấu chấm
        return [" ".join((re.sub(r"[^\w\s?.]", "", line)).split()) for line in text]
