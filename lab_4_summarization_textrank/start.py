"""
TextRank summarizer starter
"""

# pylint:disable=unused-variable, unused-import, duplicate-code
from main import SentenceEncoder, SentencePreprocessor


def main() -> None:
    """
    Launches an implementation.

    In any case returns, None is returned
    """
    with open(
        "lab_4_summarization_textrank/assets/article_701.txt", "r", encoding="utf-8"
    ) as text_file:
        text = text_file.read()
    with open(
        "lab_4_summarization_textrank/assets/stop_words.txt", "r", encoding="utf-8"
    ) as text_file:
        stop_words = tuple(text_file.read().split("\n"))
    preprocessor = SentencePreprocessor(stop_words, (".", "!", "?"))
    encoder = SentenceEncoder()
    result = preprocessor.get_sentences(text)
    encoder.encode_sentences(result)
    for sentence in result:
        print(sentence.get_encoded())
    assert result


if __name__ == "__main__":
    main()
