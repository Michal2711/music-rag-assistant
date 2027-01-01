EVAL_DATASET = [
    {
        "question": "What generative models are implemented in the Symbotunes project? Use only the Symbotunes.pdf document.",
        "expected_keywords": ["Folk-RNN", "MusicV AE", "ABC GPT2"],
        "expected_source": "Symbotunes.pdf",
    },
    {
        "question": "What music datasets and formats does Symbotunes use for training its models? Use only the Symbotunes.pdf document.",
        "expected_keywords": ["LAKH", "ABC", "MIDI", "folk"],
        "expected_source": "Symbotunes.pdf",
    },
    {
        "question": "What is the SONICS dataset and what problem does it solve?",
        "expected_keywords": ["SONICS", "fake", "detection", "Suno", "Udio"],
        "expected_source": "SONICS.pdf",
    },
    {
        "question": "What is the SpecTTTra model and how does it work?",
        "expected_keywords": ["SpecTTTra", "temporal", "spectral", "tokens", "transformer"],
        "expected_source": "SONICS.pdf",
    },
    {
        "question": "What evaluation metrics are used in the SONICS benchmark?",
        "expected_keywords": ["F1", "sensitivity", "specificity", "EER"],
        "expected_source": "SONICS.pdf",
    },
    {
        "question": "What specific AI tools and pipeline were used to generate fake songs for the SONICS dataset? Mention the specific generation tools by name.",
        "expected_keywords": ["Suno", "Udio", "GPT-4o", "lyrics", "pipeline"],
        "expected_source": "SONICS.pdf",
    }
]