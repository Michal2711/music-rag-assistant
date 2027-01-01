import pytest
from unittest.mock import patch, MagicMock
from tools import list_documents, summarize_document, compare_across_documents


def test_list_documents_returns_filenames():
    mock_data = {
        "metadatas": [
            {"source": "data/documents/Symbotunes.pdf"},
            {"source": "data/documents/Symbotunes.pdf"},
            {"source": "data/documents/Praca inzynierska Michal Kopec.pdf"},
        ],
        "ids": ["1", "2", "3"]
    }
    with patch("tools.get_vectorstore") as mock_vs:
        mock_vs.return_value.get.return_value = mock_data
        result = list_documents.invoke({})
        assert "Symbotunes.pdf" in result
        assert "2" in result  # 2 unique documents


def test_list_documents_handles_empty_db():
    mock_data = {"metadatas": [], "ids": []}
    with patch("tools.get_vectorstore") as mock_vs:
        mock_vs.return_value.get.return_value = mock_data
        result = list_documents.invoke({})
        assert "0" in result


def test_summarize_document_returns_content():
    mock_chunks = [
        MagicMock(page_content="Folk-RNN generates folk music.", metadata={"source": "data/documents/Symbotunes.pdf"}),
        MagicMock(page_content="GPT-2 model is also implemented.", metadata={"source": "data/documents/Symbotunes.pdf"}),
    ]
    with patch("tools.get_retriever") as mock_ret:
        mock_ret.return_value.invoke.return_value = mock_chunks
        result = summarize_document.invoke({"document_name": "Symbotunes.pdf"})
        assert "Folk-RNN" in result
        assert "Symbotunes.pdf" in result


def test_summarize_document_not_found():
    with patch("tools.get_retriever") as mock_ret:
        mock_ret.return_value.invoke.return_value = []
        result = summarize_document.invoke({"document_name": "nonexistent.pdf"})
        assert "No content found" in result


def test_compare_groups_by_source():
    mock_chunks = [
        MagicMock(page_content="GPT-2 in Symbotunes.", metadata={"source": "data/documents/Symbotunes.pdf"}),
        MagicMock(page_content="GPT-2 mentioned in thesis.", metadata={"source": "data/documents/Praca inzynierska.pdf"}),
    ]
    with patch("tools.get_retriever") as mock_ret:
        mock_ret.return_value.invoke.return_value = mock_chunks
        result = compare_across_documents.invoke({"query": "GPT-2"})
        assert "Symbotunes.pdf" in result
        assert "Praca" in result

def test_summarize_filters_by_the_file_name_that_ingest_stores():
    with patch("tools.get_retriever") as mock_ret:
        mock_ret.return_value.invoke.return_value = []
        summarize_document.invoke({"document_name": "data/documents/Symbotunes.pdf"})
        mock_ret.assert_called_once_with(filter_metadata={"source": "Symbotunes.pdf"})


def test_search_applies_source_filter():
    from agent import search_documents

    with patch("agent.get_retriever") as mock_ret:
        mock_ret.return_value.invoke.return_value = []
        search_documents.invoke({"query": "models", "source_filter": "SONICS"})
        mock_ret.assert_called_with(filter_metadata={"source": "SONICS.pdf"})
        search_documents.invoke({"query": "models"})
        mock_ret.assert_called_with(filter_metadata=None)
