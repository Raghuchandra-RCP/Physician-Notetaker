# Physician Notetaker - Medical NLP Pipeline

## Overview
AI system for medical transcription, NLP-based summarization, sentiment analysis, and SOAP note generation from physician-patient conversations. Uses transformer models with RAG (Retrieval-Augmented Generation) for enhanced accuracy.

## Features

### 1. Medical NLP Summarization
- **Named Entity Recognition (NER)**: Uses spaCy for extracting symptoms, diagnosis, treatment, prognosis
- **Text Summarization**: BART transformer model (facebook/bart-large-cnn) for generating summaries
- **Keyword Extraction**: KeyBERT with embeddings for medical keyword extraction
- **RAG Enhancement**: Retrieval-augmented generation using medical knowledge base for improved accuracy

### 2. Sentiment & Intent Analysis  
- **Sentiment Classification**: DistilBERT classifies patient sentiment as Anxious, Neutral, or Reassured
- **Intent Detection**: Identifies patient intent (Seeking reassurance, Reporting symptoms, Expressing concern)
- Provides confidence scores for all predictions

### 3. SOAP Note Generation
- **Automated SOAP Generation**: Creates structured medical documentation
- **Four Sections**: Subjective, Objective, Assessment, and Plan
- **Clinical Readability**: Proper medical formatting

## Architecture

### Models Used
- **spaCy (en_core_web_sm)**: Named entity recognition and dependency parsing
- **BART (facebook/bart-large-cnn)**: Text summarization
- **KeyBERT (sentence-transformers/all-MiniLM-L6-v2)**: Medical keyword extraction
- **DistilBERT (distilbert-base-uncased-finetuned-sst-2-english)**: Sentiment analysis
- **SentenceTransformer (all-MiniLM-L6-v2)**: Embedding-based retrieval for RAG

### Key Functions
```python
extract_medical_entities(text)      # Extract with NLP + retrieval enhancement
analyze_sentiment(text)              # Classify sentiment using DistilBERT
detect_intent(text)                 # Detect patient intent
summarize_text(text)                # Generate summaries with BART
extract_keywords(text)              # Extract keywords with KeyBERT
retrieve_medical_context(text)      # RAG: Retrieve medical knowledge
enhance_with_retrieved_knowledge()   # RAG: Enhance with retrieved context
generate_soap_note(conversation)    # Create SOAP note
create_medical_report(conversation) # Complete report generation
```

## Installation

### Prerequisites
- Python 3.8+
- 8GB+ RAM recommended

### Setup
```bash
# 1. Install dependencies
pip install spacy transformers keybert sentence-transformers torch

# 2. Download spaCy model
python -m spacy download en_core_web_sm

# 3. Run the application
python physician_notetaker.py
```

## Usage

### Run Directly
```bash
python physician_notetaker.py
```

### Expected Output Format
```json
{
  "Patient_Name": "Ms. Jones",
  "Symptoms": ["Neck pain", "Back pain", "Head impact"],
  "Diagnosis": "Whiplash injury",
  "Treatment": ["10 physiotherapy sessions", "Painkillers"],
  "Current_Status": "Occasional backache",
  "Prognosis": "Full recovery expected within six months",
  "Key_Terms": ["Accident", "Whiplash", "Injury", "Discomfort", "Recovery"],
  "Sentiment_Analysis": {
    "Sentiment": "Anxious",
    "Confidence": 0.82
  },
  "Intent_Analysis": {
    "Intent": "Reporting symptoms",
    "Confidence": 1.33
  },
  "SOAP_Note": {
    "Subjective": {...},
    "Objective": {...},
    "Assessment": {...},
    "Plan": {...}
  }
}
```

## How It Works

### 1. Entity Extraction with RAG
- Uses spaCy for NLP features (POS tagging, dependency parsing, NER)
- Retrieves relevant medical knowledge from knowledge base
- Enhances extraction with retrieved context (RAG approach)
- No pattern matching fallbacks - pure NLP models

### 2. Sentiment Analysis
- DistilBERT transformer model only
- Direct inference without fallbacks
- Returns Anxious, Neutral, or Reassured with confidence scores

### 3. Keyword Extraction  
- KeyBERT with sentence-transformers
- Single-word extraction for cleaner results
- Returns top medical keywords

### 4. SOAP Note Generation
- Parses conversation into patient/physician statements
- Maps content to SOAP sections using NLP
- Generates structured clinical documentation

## RAG Implementation

### Medical Knowledge Base
The system includes a medical knowledge base with:
- Whiplash injury information
- Back pain details
- Car accident common injuries
- Physiotherapy treatment information
- Medication types

### Retrieval Process
1. **Semantic Search**: Uses embeddings to find relevant medical knowledge
2. **Context Enhancement**: Retrieved context enhances entity extraction
3. **Knowledge Integration**: Combines NLP extraction with medical knowledge

## Technical Approach

### No Fallbacks
- All processing uses NLP models only
- Returns empty/default if models unavailable
- No rule-based pattern matching as fallbacks

### Models Only Architecture
- spaCy for NLP features
- Transformers (BART, DistilBERT) for analysis
- Embeddings (KeyBERT, SentenceTransformer) for semantic understanding
- RAG for knowledge-enhanced generation

## Project Structure
```
Physician Notetaker/
├── physician_notetaker.py    # Main application with NLP models
└── README.md                # This file
```

## Limitations
- Initial model download may take time and require disk space
- Requires sufficient RAM for model loading
- Medical knowledge base is limited to common conditions

## License
Educational and research purposes only.

## Contact
For questions or issues, please open an issue in the repository.

---
**Note**: Always verify AI-generated medical reports with qualified healthcare professionals.
# Physician-Notetaker
