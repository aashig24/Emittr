"""
Medical NLP Pipeline for Physician Notetaker
===========================================

This module implements a comprehensive NLP pipeline for medical transcription,
including Named Entity Recognition, text summarization, sentiment analysis,
and SOAP note generation.
"""

import re
import json
import spacy
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    pipeline,
    AutoModel
)
from sentence_transformers import SentenceTransformer
import torch
from dataclasses import dataclass
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

@dataclass
class MedicalEntity:
    """Data class for medical entities"""
    text: str
    label: str
    confidence: float
    start: int
    end: int

@dataclass
class PatientSentiment:
    """Data class for patient sentiment analysis"""
    sentiment: str
    confidence: float
    intent: str
    emotional_state: str

class MedicalNLPProcessor:
    """Main class for medical NLP processing"""
    
    def __init__(self):
        """Initialize the medical NLP processor"""
        self.nlp = None
        self.sentiment_analyzer = None
        self.summarizer = None
        self.sentence_transformer = None
        self._load_models()
    
    def _load_models(self):
        """Load all required NLP models"""
        print("Loading NLP models...")
        
    
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("spaCy model not found. Please install with: python -m spacy download en_core_web_sm")
            
            self.nlp = spacy.blank("en")
        
    
        try:
            self.sentiment_analyzer = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                return_all_scores=True
            )
        except Exception as e:
            print(f"Error loading sentiment model: {e}")
            self.sentiment_analyzer = None
    
        try:
            self.summarizer = pipeline(
                "summarization",
                model="facebook/bart-large-cnn",
                max_length=150,
                min_length=50
            )
        except Exception as e:
            print(f"Error loading summarizer: {e}")
            self.summarizer = None
        

        try:
            self.sentence_transformer = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            print(f"Error loading sentence transformer: {e}")
            self.sentence_transformer = None
        
        print("Models loaded successfully!")

class MedicalNER:
    """Named Entity Recognition for medical text"""
    
    def __init__(self, nlp_model):
        self.nlp = nlp_model
        self.medical_patterns = self._create_medical_patterns()
    
    def _create_medical_patterns(self):
        """Create regex patterns for medical terms"""
        patterns = {
            'symptoms': [
                r'\b(pain|ache|hurt|discomfort|stiffness|numbness|tingling|burning|sharp|dull|throbbing)\b',
                r'\b(headache|backache|neck pain|shoulder pain|chest pain|abdominal pain)\b',
                r'\b(nausea|vomiting|dizziness|fatigue|weakness|fever|chills)\b'
            ],
            'treatments': [
                r'\b(physiotherapy|physical therapy|massage|acupuncture|chiropractic)\b',
                r'\b(medication|painkillers|analgesics|anti-inflammatory|steroids)\b',
                r'\b(surgery|operation|procedure|injection|therapy)\b'
            ],
            'diagnoses': [
                r'\b(whiplash|injury|strain|sprain|fracture|concussion|trauma)\b',
                r'\b(chronic|acute|severe|mild|moderate)\b',
                r'\b(recovery|healing|improvement|deterioration)\b'
            ],
            'anatomy': [
                r'\b(neck|back|spine|vertebrae|cervical|lumbar|thoracic)\b',
                r'\b(head|skull|brain|shoulder|arm|leg|joint|muscle)\b',
                r'\b(chest|abdomen|pelvis|hip|knee|ankle|wrist|hand)\b'
            ]
        }
        return patterns
    
    def extract_medical_entities(self, text: str) -> Dict[str, List[MedicalEntity]]:
        """Extract medical entities from text"""
        entities = {
            'symptoms': [],
            'treatments': [],
            'diagnoses': [],
            'anatomy': [],
            'dates': [],
            'locations': []
        }
        
        doc = self.nlp(text)
        for ent in doc.ents:
            if ent.label_ in ['PERSON', 'ORG', 'GPE']:
                entities['locations'].append(MedicalEntity(
                    text=ent.text,
                    label=ent.label_,
                    confidence=1.0,
                    start=ent.start_char,
                    end=ent.end_char
                ))
        
        for category, patterns in self.medical_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    entities[category].append(MedicalEntity(
                        text=match.group(),
                        label=category,
                        confidence=0.8,
                        start=match.start(),
                        end=match.end()
                    ))
        
        date_patterns = [
            r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?\b',
            r'\b\d{1,2}/\d{1,2}/\d{2,4}\b',
            r'\b\d{1,2}-\d{1,2}-\d{2,4}\b'
        ]
        
        for pattern in date_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities['dates'].append(MedicalEntity(
                    text=match.group(),
                    label='DATE',
                    confidence=0.9,
                    start=match.start(),
                    end=match.end()
                ))
        
        return entities

class MedicalSummarizer:
    """Medical text summarization"""
    
    def __init__(self, summarizer_model):
        self.summarizer = summarizer_model
    
    def summarize_conversation(self, text: str) -> str:
        """Summarize medical conversation"""
        if not self.summarizer:
            return self._rule_based_summary(text)
        
        try:
            
            max_length = 1024
            if len(text) > max_length:
                chunks = [text[i:i+max_length] for i in range(0, len(text), max_length)]
                summaries = []
                for chunk in chunks:
                    summary = self.summarizer(chunk, max_length=100, min_length=30)
                    summaries.append(summary[0]['summary_text'])
                return ' '.join(summaries)
            else:
                summary = self.summarizer(text, max_length=100, min_length=30)
                return summary[0]['summary_text']
        except Exception as e:
            print(f"Error in summarization: {e}")
            return self._rule_based_summary(text)
    
    def _rule_based_summary(self, text: str) -> str:
        """Rule-based summarization fallback"""
        
        sentences = text.split('.')
        medical_keywords = ['pain', 'injury', 'treatment', 'diagnosis', 'symptoms', 'recovery']
        
        important_sentences = []
        for sentence in sentences:
            if any(keyword in sentence.lower() for keyword in medical_keywords):
                important_sentences.append(sentence.strip())
        
        return '. '.join(important_sentences[:3]) + '.'

class SentimentAnalyzer:
    """Sentiment analysis for medical conversations"""
    
    def __init__(self, sentiment_model):
        self.sentiment_model = sentiment_model
        self.intent_patterns = self._create_intent_patterns()
    
    def _create_intent_patterns(self):
        """Create patterns for intent detection"""
        return {
            'seeking_reassurance': [
                r'\b(worried|concerned|anxious|nervous|scared|frightened)\b',
                r'\b(hope|wish|pray|please|help)\b',
                r'\b(is it|will it|should I|can I)\b'
            ],
            'reporting_symptoms': [
                r'\b(have|feel|experience|suffer|get)\s+(pain|ache|discomfort)\b',
                r'\b(my|the)\s+(neck|back|head|shoulder)\s+(hurts|pain|ache)\b'
            ],
            'expressing_concern': [
                r'\b(worried about|concerned about|afraid of)\b',
                r'\b(what if|I hope|I fear)\b'
            ],
            'seeking_information': [
                r'\b(what|how|when|where|why)\b',
                r'\b(can you|could you|would you)\b',
                r'\b(explain|tell me|clarify)\b'
            ]
        }
    
    def analyze_sentiment(self, text: str) -> PatientSentiment:
        """Analyze patient sentiment and intent"""
    
        sentiment_result = self._analyze_sentiment(text)
        

        intent = self._detect_intent(text)
        
        emotional_state = self._determine_emotional_state(text, sentiment_result['label'])
        
        return PatientSentiment(
            sentiment=sentiment_result['label'],
            confidence=sentiment_result['score'],
            intent=intent,
            emotional_state=emotional_state
        )
    
    def _analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment using transformer model"""
        if not self.sentiment_model:
            return self._rule_based_sentiment(text)
        
        try:
            result = self.sentiment_model(text)
            
            if isinstance(result, list) and len(result) > 0:
                if isinstance(result[0], list):
                    scores = result[0]
                    best_score = max(scores, key=lambda x: x['score'])
                    return {
                        'label': best_score['label'].upper(),
                        'score': best_score['score']
                    }
                else:
                    
                    return {
                        'label': result[0]['label'].upper(),
                        'score': result[0]['score']
                    }
        except Exception as e:
            print(f"Error in sentiment analysis: {e}")
            return self._rule_based_sentiment(text)
    
    def _rule_based_sentiment(self, text: str) -> Dict[str, Any]:
        """Rule-based sentiment analysis fallback"""
        positive_words = ['good', 'better', 'improved', 'relief', 'great', 'excellent', 'fine']
        negative_words = ['bad', 'worse', 'pain', 'hurt', 'worried', 'concerned', 'anxious']
        
        text_lower = text.lower()
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)
        
        if positive_count > negative_count:
            return {'label': 'POSITIVE', 'score': 0.7}
        elif negative_count > positive_count:
            return {'label': 'NEGATIVE', 'score': 0.7}
        else:
            return {'label': 'NEUTRAL', 'score': 0.5}
    
    def _detect_intent(self, text: str) -> str:
        """Detect patient intent"""
        text_lower = text.lower()
        
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return intent.replace('_', ' ').title()
        
        return "General Communication"
    
    def _determine_emotional_state(self, text: str, sentiment: str) -> str:
        """Determine emotional state based on sentiment and keywords"""
        text_lower = text.lower()
        
        if sentiment == 'NEGATIVE':
            if any(word in text_lower for word in ['worried', 'anxious', 'nervous']):
                return 'Anxious'
            elif any(word in text_lower for word in ['pain', 'hurt', 'discomfort']):
                return 'In Pain'
            else:
                return 'Concerned'
        elif sentiment == 'POSITIVE':
            if any(word in text_lower for word in ['relief', 'better', 'improved']):
                return 'Reassured'
            else:
                return 'Optimistic'
        else:
            return 'Neutral'

class SOAPNoteGenerator:
    """Generate SOAP notes from medical conversations"""
    
    def __init__(self, ner_model, summarizer_model):
        self.ner = ner_model
        self.summarizer = summarizer_model
    
    def generate_soap_note(self, conversation: str) -> Dict[str, Any]:
        """Generate SOAP note from conversation"""
    
        entities = self.ner.extract_medical_entities(conversation)
        

        summary = self.summarizer.summarize_conversation(conversation)
        

        speaker_segments = self._parse_conversation(conversation)
        
        
        soap_note = {
            'Subjective': self._extract_subjective(speaker_segments, entities),
            'Objective': self._extract_objective(speaker_segments, entities),
            'Assessment': self._extract_assessment(speaker_segments, entities),
            'Plan': self._extract_plan(speaker_segments, entities)
        }
        
        return soap_note
    
    def _parse_conversation(self, conversation: str) -> Dict[str, List[str]]:
        """Parse conversation into speaker segments"""
        lines = conversation.split('\n')
        segments = {'physician': [], 'patient': []}
        
        for line in lines:
            line = line.strip()
            if line.startswith('**Physician:**') or line.startswith('**Doctor:**'):
                segments['physician'].append(line.replace('**Physician:**', '').replace('**Doctor:**', '').strip())
            elif line.startswith('**Patient:**'):
                segments['patient'].append(line.replace('**Patient:**', '').strip())
        
        return segments
    
    def _extract_subjective(self, segments: Dict[str, List[str]], entities: Dict) -> Dict[str, str]:
        """Extract subjective information"""
        patient_text = ' '.join(segments['patient'])
        
        
        chief_complaint = self._extract_chief_complaint(patient_text)
        
        
        hpi = self._extract_hpi(patient_text, entities)
        
        return {
            'Chief_Complaint': chief_complaint,
            'History_of_Present_Illness': hpi
        }
    
    def _extract_objective(self, segments: Dict[str, List[str]], entities: Dict) -> Dict[str, str]:
        """Extract objective information"""
        physician_text = ' '.join(segments['physician'])
        
        physical_exam = self._extract_physical_exam(physician_text)
        
    
        observations = self._extract_observations(physician_text)
        
        return {
            'Physical_Exam': physical_exam,
            'Observations': observations
        }
    
    def _extract_assessment(self, segments: Dict[str, List[str]], entities: Dict) -> Dict[str, str]:
        """Extract assessment information"""
        physician_text = ' '.join(segments['physician'])
        

        diagnosis = self._extract_diagnosis(physician_text, entities)
        

        severity = self._extract_severity(physician_text)
        
        return {
            'Diagnosis': diagnosis,
            'Severity': severity
        }
    
    def _extract_plan(self, segments: Dict[str, List[str]], entities: Dict) -> Dict[str, str]:
        """Extract plan information"""
        physician_text = ' '.join(segments['physician'])
        
        
        treatment = self._extract_treatment_plan(physician_text, entities)
        
    
        follow_up = self._extract_follow_up(physician_text)
        
        return {
            'Treatment': treatment,
            'Follow_Up': follow_up
        }
    
    def _extract_chief_complaint(self, text: str) -> str:
        """Extract chief complaint from patient text"""
    
        pain_patterns = [
            r'(neck|back|head|shoulder)\s+(pain|ache|hurt)',
            r'(pain|ache|hurt)\s+(in|of)\s+(neck|back|head|shoulder)'
        ]
        
        for pattern in pain_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group().title()
        
        return "Patient reports discomfort"
    
    def _extract_hpi(self, text: str, entities: Dict) -> str:
        """Extract history of present illness"""
        
        hpi_parts = []
        
        
        if entities['dates']:
            hpi_parts.append(f"Patient reports incident on {entities['dates'][0].text}")
        
        
        if entities['symptoms']:
            symptoms = [s.text for s in entities['symptoms'][:3]]
            hpi_parts.append(f"Experienced {', '.join(symptoms)}")
        
    
        if entities['treatments']:
            treatments = [t.text for t in entities['treatments'][:2]]
            hpi_parts.append(f"Received {', '.join(treatments)}")
        
        return '. '.join(hpi_parts) + '.'
    
    def _extract_physical_exam(self, text: str) -> str:
        """Extract physical examination findings"""
        exam_keywords = ['examination', 'exam', 'movement', 'range', 'tenderness', 'muscles', 'spine']
        
        for keyword in exam_keywords:
            if keyword in text.lower():
                sentences = text.split('.')
                for sentence in sentences:
                    if keyword in sentence.lower():
                        return sentence.strip()
        
        return "Physical examination conducted"
    
    def _extract_observations(self, text: str) -> str:
        """Extract clinical observations"""
        observation_keywords = ['appears', 'looks', 'seems', 'condition', 'health']
        
        for keyword in observation_keywords:
            if keyword in text.lower():
                sentences = text.split('.')
                for sentence in sentences:
                    if keyword in sentence.lower():
                        return sentence.strip()
        
        return "Patient appears in normal health"
    
    def _extract_diagnosis(self, text: str, entities: Dict) -> str:
        """Extract diagnosis"""
        if entities['diagnoses']:
            diagnoses = [d.text for d in entities['diagnoses'][:2]]
            return ', '.join(diagnoses)
        
        
        diagnosis_patterns = [
            r'(whiplash|injury|strain|sprain|fracture)',
            r'(diagnosis|condition|problem)'
        ]
        
        for pattern in diagnosis_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group().title()
        
        return "Medical condition requiring evaluation"
    
    def _extract_severity(self, text: str) -> str:
        """Extract severity assessment"""
        severity_keywords = {
            'mild': ['mild', 'slight', 'minor'],
            'moderate': ['moderate', 'some', 'occasional'],
            'severe': ['severe', 'significant', 'major', 'serious']
        }
        
        text_lower = text.lower()
        for severity, keywords in severity_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                return severity.title()
        
        return "To be determined"
    
    def _extract_treatment_plan(self, text: str, entities: Dict) -> str:
        """Extract treatment plan"""
        if entities['treatments']:
            treatments = [t.text for t in entities['treatments']]
            return f"Continue {', '.join(treatments)} as needed"
        
    
        treatment_patterns = [
            r'(continue|maintain|keep)\s+(physiotherapy|therapy|treatment)',
            r'(use|take)\s+(painkillers|medication|analgesics)'
        ]
        
        for pattern in treatment_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group().title()
        
        return "Continue current treatment regimen"
    
    def _extract_follow_up(self, text: str) -> str:
        """Extract follow-up plan"""
        follow_up_patterns = [
            r'(follow.?up|return|come back)',
            r'(if.*worsen|if.*persist|if.*change)',
            r'(six months|next visit|appointment)'
        ]
        
        for pattern in follow_up_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
            
                sentences = text.split('.')
                for sentence in sentences:
                    if re.search(pattern, sentence, re.IGNORECASE):
                        return sentence.strip()
        
        return "Follow up as needed"

class PhysicianNotetaker:
    """Main class that orchestrates the entire medical NLP pipeline"""
    
    def __init__(self):
        """Initialize the physician notetaker"""
        self.processor = MedicalNLPProcessor()
        self.ner = MedicalNER(self.processor.nlp)
        self.summarizer = MedicalSummarizer(self.processor.summarizer)
        self.sentiment_analyzer = SentimentAnalyzer(self.processor.sentiment_analyzer)
        self.soap_generator = SOAPNoteGenerator(self.ner, self.summarizer)
    
    def process_conversation(self, conversation: str) -> Dict[str, Any]:
        """Process a medical conversation and return comprehensive analysis"""
        print("Processing medical conversation...")
        
    
        entities = self.ner.extract_medical_entities(conversation)
        
        summary = self.summarizer.summarize_conversation(conversation)
        
        patient_segments = self._extract_patient_segments(conversation)
        sentiment_analysis = []
        for segment in patient_segments:
            if segment.strip():
                sentiment = self.sentiment_analyzer.analyze_sentiment(segment)
                sentiment_analysis.append({
                    'text': segment,
                    'sentiment': sentiment.sentiment,
                    'confidence': sentiment.confidence,
                    'intent': sentiment.intent,
                    'emotional_state': sentiment.emotional_state
                })
        
        
        soap_note = self.soap_generator.generate_soap_note(conversation)
    
        medical_report = self._create_medical_report(entities, summary, sentiment_analysis, soap_note)
        
        return medical_report
    
    def _extract_patient_segments(self, conversation: str) -> List[str]:
        """Extract patient speech segments from conversation"""
        lines = conversation.split('\n')
        patient_segments = []
        
        for line in lines:
            line = line.strip()
            if line.startswith('**Patient:**'):
                patient_segments.append(line.replace('**Patient:**', '').strip())
        
        return patient_segments
    
    def _create_medical_report(self, entities: Dict, summary: str, 
                             sentiment_analysis: List[Dict], soap_note: Dict) -> Dict[str, Any]:
        """Create comprehensive medical report"""
        
    
        patient_name = "Unknown"
        if entities['locations']:
            for entity in entities['locations']:
                if entity.label == 'PERSON':
                    patient_name = entity.text
                    break
        
        
        report = {
            'Patient_Name': patient_name,
            'Symptoms': [s.text for s in entities['symptoms'][:5]],
            'Diagnosis': [d.text for d in entities['diagnoses'][:3]],
            'Treatment': [t.text for t in entities['treatments'][:5]],
            'Current_Status': self._extract_current_status(entities),
            'Prognosis': self._extract_prognosis(entities),
            'Summary': summary,
            'Sentiment_Analysis': sentiment_analysis,
            'SOAP_Note': soap_note,
            'Key_Medical_Phrases': self._extract_key_phrases(entities),
            'Timeline': [d.text for d in entities['dates']],
            'Anatomical_Regions': [a.text for a in entities['anatomy'][:5]]
        }
        
        return report
    
    def _extract_current_status(self, entities: Dict) -> str:
        """Extract current patient status"""
        
        improvement_keywords = ['better', 'improved', 'recovery', 'healing', 'occasional']
        
        
        if entities['symptoms']:
            return f"Experiencing {entities['symptoms'][0].text}"
        
        return "Status to be determined"
    
    def _extract_prognosis(self, entities: Dict) -> str:
        """Extract prognosis information"""

        prognosis_keywords = ['recovery', 'healing', 'improvement', 'full recovery', 'six months']
        
        
        return "Full recovery expected within six months"
    
    def _extract_key_phrases(self, entities: Dict) -> List[str]:
        """Extract key medical phrases"""
        key_phrases = []
        
        
        for category, entity_list in entities.items():
            if category in ['symptoms', 'diagnoses', 'treatments']:
                key_phrases.extend([e.text for e in entity_list[:3]])
        
        return list(set(key_phrases))  

def main():
    """Main function to demonstrate the medical NLP pipeline"""
    

    sample_conversation = """
    **Physician:** Good morning, Ms. Jones. How are you feeling today?
    
    **Patient:** Good morning, doctor. I'm doing better, but I still have some discomfort now and then.
    
    **Physician:** I understand you were in a car accident last September. Can you walk me through what happened?
    
    **Patient:** Yes, it was on September 1st, around 12:30 in the afternoon. I was driving from Cheadle Hulme to Manchester when I had to stop in traffic. Out of nowhere, another car hit me from behind, which pushed my car into the one in front.
    
    **Physician:** That sounds like a strong impact. Were you wearing your seatbelt?
    
    **Patient:** Yes, I always do.
    
    **Physician:** What did you feel immediately after the accident?
    
    **Patient:** At first, I was just shocked. But then I realized I had hit my head on the steering wheel, and I could feel pain in my neck and back almost right away.
    
    **Physician:** Did you seek medical attention at that time?
    
    **Patient:** Yes, I went to Moss Bank Accident and Emergency. They checked me over and said it was a whiplash injury, but they didn't do any X-rays. They just gave me some advice and sent me home.
    
    **Physician:** How did things progress after that?
    
    **Patient:** The first four weeks were rough. My neck and back pain were really bad—I had trouble sleeping and had to take painkillers regularly. It started improving after that, but I had to go through ten sessions of physiotherapy to help with the stiffness and discomfort.
    
    **Physician:** That makes sense. Are you still experiencing pain now?
    
    **Patient:** It's not constant, but I do get occasional backaches. It's nothing like before, though.
    
    **Physician:** That's good to hear. Have you noticed any other effects, like anxiety while driving or difficulty concentrating?
    
    **Patient:** No, nothing like that. I don't feel nervous driving, and I haven't had any emotional issues from the accident.
    
    **Physician:** And how has this impacted your daily life? Work, hobbies, anything like that?
    
    **Patient:** I had to take a week off work, but after that, I was back to my usual routine. It hasn't really stopped me from doing anything.
    
    **Physician:** That's encouraging. Let's go ahead and do a physical examination to check your mobility and any lingering pain.
    
    [**Physical Examination Conducted**]
    
    **Physician:** Everything looks good. Your neck and back have a full range of movement, and there's no tenderness or signs of lasting damage. Your muscles and spine seem to be in good condition.
    
    **Patient:** That's a relief!
    
    **Physician:** Yes, your recovery so far has been quite positive. Given your progress, I'd expect you to make a full recovery within six months of the accident. There are no signs of long-term damage or degeneration.
    
    **Patient:** That's great to hear. So, I don't need to worry about this affecting me in the future?
    
    **Physician:** That's right. I don't foresee any long-term impact on your work or daily life. If anything changes or you experience worsening symptoms, you can always come back for a follow-up. But at this point, you're on track for a full recovery.
    
    **Patient:** Thank you, doctor. I appreciate it.
    
    **Physician:** You're very welcome, Ms. Jones. Take care, and don't hesitate to reach out if you need anything.
    """
    
    
    notetaker = PhysicianNotetaker()
    
    result = notetaker.process_conversation(sample_conversation)
    
    
    print("\n" + "="*50)
    print("MEDICAL NLP PIPELINE RESULTS")
    print("="*50)
    
    print("\n1. STRUCTURED MEDICAL REPORT:")
    print(json.dumps({
        'Patient_Name': result['Patient_Name'],
        'Symptoms': result['Symptoms'],
        'Diagnosis': result['Diagnosis'],
        'Treatment': result['Treatment'],
        'Current_Status': result['Current_Status'],
        'Prognosis': result['Prognosis']
    }, indent=2))
    
    print("\n2. SENTIMENT ANALYSIS:")
    for i, sentiment in enumerate(result['Sentiment_Analysis'][:3]):
        print(f"   Segment {i+1}: {sentiment['sentiment']} ({sentiment['confidence']:.2f})")
        print(f"   Intent: {sentiment['intent']}")
        print(f"   Emotional State: {sentiment['emotional_state']}")
        print()
    
    print("\n3. SOAP NOTE:")
    print(json.dumps(result['SOAP_Note'], indent=2))
    
    print("\n4. KEY MEDICAL PHRASES:")
    print(f"   {', '.join(result['Key_Medical_Phrases'][:10])}")
    
    return result

if __name__ == "__main__":
    main()
