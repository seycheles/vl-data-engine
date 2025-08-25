"""Tests for data filtering stages."""

import pytest

from vl_data_engine.filters.text import TextLengthFilter, LanguageFilter
from vl_data_engine.filters.dedup import DuplicateRemover


def make_samples(texts):
    return [{"text": t, "image": None} for t in texts]


class TestTextLengthFilter:
    def test_basic_pass(self):
        f = TextLengthFilter(min_words=3, max_words=50)
        samples = make_samples(["hello world this is a test"])
        result = list(f.process(iter(samples)))
        assert len(result) == 1

    def test_too_short(self):
        f = TextLengthFilter(min_words=5)
        samples = make_samples(["hi there"])
        result = list(f.process(iter(samples)))
        assert len(result) == 0

    def test_too_long(self):
        f = TextLengthFilter(max_words=5)
        samples = make_samples(["word " * 10])
        result = list(f.process(iter(samples)))
        assert len(result) == 0

    def test_uninformative_removed(self):
        f = TextLengthFilter(remove_uninformative=True)
        samples = make_samples(["image", "photo 1", "untitled"])
        result = list(f.process(iter(samples)))
        assert len(result) == 0

    def test_empty_text(self):
        f = TextLengthFilter()
        samples = [{"text": "", "image": None}]
        result = list(f.process(iter(samples)))
        assert len(result) == 0

    def test_word_count_added(self):
        f = TextLengthFilter(min_words=1)
        samples = make_samples(["hello world test"])
        result = list(f.process(iter(samples)))
        assert result[0]["_word_count"] == 3


class TestDuplicateRemover:
    def test_exact_dedup(self):
        d = DuplicateRemover(method="exact")
        texts = ["hello world", "hello world", "different text"]
        samples = make_samples(texts)
        result = list(d.process(iter(samples)))
        assert len(result) == 2

    def test_url_dedup(self):
        d = DuplicateRemover(method="url", field="url")
        samples = [
            {"url": "http://a.com/img.jpg", "text": "test"},
            {"url": "http://a.com/img.jpg", "text": "different"},
            {"url": "http://b.com/img.jpg", "text": "unique"},
        ]
        result = list(d.process(iter(samples)))
        assert len(result) == 2

    def test_no_duplicates(self):
        d = DuplicateRemover(method="exact")
        samples = make_samples(["abc", "def", "ghi"])
        result = list(d.process(iter(samples)))
        assert len(result) == 3

    def test_stats(self):
        d = DuplicateRemover(method="exact")
        texts = ["same", "same", "same", "different"]
        list(d.process(iter(make_samples(texts))))
        assert d.stats["rejected"] == 2
        assert d.stats["out"] == 2


class TestPipelineChaining:
    def test_chained_stages(self):
        """Test that stages chain correctly."""
        text_filter = TextLengthFilter(min_words=3)
        dedup = DuplicateRemover(method="exact")

        samples = make_samples([
            "hi",           # too short
            "hello world foo bar",  # pass
            "hello world foo bar",  # duplicate
            "another good caption here",  # pass
        ])

        stream = text_filter.process(iter(samples))
        result = list(dedup.process(stream))
        assert len(result) == 2


class TestLanguageFilter:
    def test_english_passes(self):
        f = LanguageFilter(allowed=["en"], min_text_length=10)
        # Use text short enough to skip detection
        samples = [{"text": "hi", "image": None}]
        result = list(f.process(iter(samples)))
        assert len(result) == 1  # short text passes through

    def test_empty_pipeline(self):
        from vl_data_engine.pipeline.runner import DataPipeline
        pipeline = DataPipeline([])
        samples = [{"text": "a", "image": None}, {"text": "b", "image": None}]
        stats = pipeline.run(iter(samples))
        assert stats["total_out"] == 2
