"""
TextRank summarizer starter
"""

# pylint:disable=unused-variable, unused-import, duplicate-code
from lab_4_summarization_textrank.main import (
    NaiveSummarizer,
    SentenceEncoder,
    SentencePreprocessor,
    TextGraph,
    TextRankSummarizer,
)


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
    preprocessed_sentences = preprocessor.get_sentences(text)
    encoder.encode_sentences(preprocessed_sentences)
    for sentence in preprocessed_sentences:
        print(sentence.get_encoded())

    print()

    graph = TextGraph()
    graph.build(preprocessed_sentences)
    naive_summarizer = NaiveSummarizer(graph)
    summary = naive_summarizer.summarize(min(5, len(graph)))
    print(summary)

    print()

    textrank_summarizer = TextRankSummarizer(graph)
    textrank_summarizer.train()
    summarizers = naive_summarizer, textrank_summarizer
    for summarizer in summarizers:
        result = textrank_summarizer.summarize(min(5, len(graph)))
        print(result)
    assert result


if __name__ == "__main__":
    main()
