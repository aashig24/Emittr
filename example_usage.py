"""
Example Usage of Medical NLP Pipeline
====================================

This script demonstrates various ways to use the Medical NLP Pipeline
for different medical conversation scenarios.
"""

import json
from medical_nlp_pipeline import PhysicianNotetaker

def example_1_basic_usage():
    """Example 1: Basic usage with simple conversation"""
    print("="*60)
    print("EXAMPLE 1: BASIC USAGE")
    print("="*60)
    

    notetaker = PhysicianNotetaker()
    

    conversation = """
    **Physician:** How are you feeling today?
    **Patient:** I have some neck pain after my car accident.
    **Physician:** When did the accident happen?
    **Patient:** It was last month. I've been taking painkillers since then.
    **Physician:** Let me examine your neck. I recommend physiotherapy.
    """
    
    
    result = notetaker.process_conversation(conversation)
    
    
    print("STRUCTURED MEDICAL REPORT:")
    print(json.dumps({
        'Patient_Name': result['Patient_Name'],
        'Symptoms': result['Symptoms'],
        'Diagnosis': result['Diagnosis'],
        'Treatment': result['Treatment'],
        'Current_Status': result['Current_Status'],
        'Prognosis': result['Prognosis']
    }, indent=2))
    
    print("\nSENTIMENT ANALYSIS:")
    for i, sentiment in enumerate(result['Sentiment_Analysis'][:2]):
        print(f"  Segment {i+1}: {sentiment['sentiment']} ({sentiment['confidence']:.2f})")
        print(f"  Intent: {sentiment['intent']}")
        print(f"  Emotional State: {sentiment['emotional_state']}")
    
    print("\nSOAP NOTE:")
    print(json.dumps(result['SOAP_Note'], indent=2))

def example_2_anxious_patient():
    """Example 2: Handling anxious patient"""
    print("\n" + "="*60)
    print("EXAMPLE 2: ANXIOUS PATIENT")
    print("="*60)
    
    notetaker = PhysicianNotetaker()
    
    conversation = """
    **Patient:** Doctor, I'm really worried about my chest pain. It's been getting worse.
    **Physician:** I understand your concern. Let's run some tests to check your heart.
    **Patient:** I'm scared it might be something serious. I have a family history of heart disease.
    **Physician:** That's important information. We'll do an ECG and blood tests.
    **Patient:** Will I be okay? I'm so anxious about this.
    **Physician:** We'll take good care of you. The tests will help us understand what's happening.
    """
    
    result = notetaker.process_conversation(conversation)
    
    print("SENTIMENT ANALYSIS FOR ANXIOUS PATIENT:")
    for sentiment in result['Sentiment_Analysis']:
        print(f"  Sentiment: {sentiment['sentiment']}")
        print(f"  Intent: {sentiment['intent']}")
        print(f"  Emotional State: {sentiment['emotional_state']}")
        print(f"  Confidence: {sentiment['confidence']:.2f}")
        print()

def example_3_reassured_patient():
    """Example 3: Handling reassured patient"""
    print("\n" + "="*60)
    print("EXAMPLE 3: REASSURED PATIENT")
    print("="*60)
    
    notetaker = PhysicianNotetaker()
    
    conversation = """
    **Patient:** The medication you prescribed is working great! I feel much better.
    **Physician:** That's wonderful news. Your recovery is progressing well.
    **Patient:** Thank you so much. I'm so relieved and grateful.
    **Physician:** You're welcome. Continue taking the medication as prescribed.
    **Patient:** I will. I'm so happy with the results.
    """
    
    result = notetaker.process_conversation(conversation)
    
    print("SENTIMENT ANALYSIS FOR REASSURED PATIENT:")
    for sentiment in result['Sentiment_Analysis']:
        print(f"  Sentiment: {sentiment['sentiment']}")
        print(f"  Intent: {sentiment['intent']}")
        print(f"  Emotional State: {sentiment['emotional_state']}")
        print(f"  Confidence: {sentiment['confidence']:.2f}")
        print()

def example_4_complex_medical_case():
    """Example 4: Complex medical case with multiple symptoms"""
    print("\n" + "="*60)
    print("EXAMPLE 4: COMPLEX MEDICAL CASE")
    print("="*60)
    
    notetaker = PhysicianNotetaker()
    
    conversation = """
    **Physician:** Good morning. What brings you in today?
    **Patient:** I've been having severe headaches, dizziness, and neck pain for the past week.
    **Physician:** When did these symptoms start?
    **Patient:** They started after I fell down the stairs last Monday. I hit my head.
    **Physician:** That's concerning. Have you experienced any nausea or vomiting?
    **Patient:** Yes, I've been nauseous and vomited twice yesterday.
    **Physician:** We need to do a CT scan to rule out any brain injury.
    **Patient:** I'm worried about the cost. Will my insurance cover it?
    **Physician:** Let's focus on your health first. The scan is necessary.
    **Patient:** Okay, I understand. I'm scared but I trust you.
    """
    
    result = notetaker.process_conversation(conversation)
    
    print("COMPLEX CASE ANALYSIS:")
    print(f"Symptoms: {', '.join(result['Symptoms'])}")
    print(f"Key Medical Phrases: {', '.join(result['Key_Medical_Phrases'][:5])}")
    print(f"Timeline: {', '.join(result['Timeline'])}")
    
    print("\nSENTIMENT PROGRESSION:")
    for i, sentiment in enumerate(result['Sentiment_Analysis']):
        print(f"  Segment {i+1}: {sentiment['emotional_state']} - {sentiment['intent']}")
    
    print("\nSOAP NOTE SUMMARY:")
    soap = result['SOAP_Note']
    print(f"Chief Complaint: {soap['Subjective']['Chief_Complaint']}")
    print(f"Diagnosis: {soap['Assessment']['Diagnosis']}")
    print(f"Treatment Plan: {soap['Plan']['Treatment']}")

def example_5_batch_processing():
    """Example 5: Batch processing multiple conversations"""
    print("\n" + "="*60)
    print("EXAMPLE 5: BATCH PROCESSING")
    print("="*60)
    
    notetaker = PhysicianNotetaker()
    

    conversations = [
        {
            "id": "case_001",
            "conversation": """
            **Patient:** I have back pain from lifting heavy boxes.
            **Physician:** Let me examine you. I recommend rest and physiotherapy.
            """
        },
        {
            "id": "case_002", 
            "conversation": """
            **Patient:** My knee is swollen and painful.
            **Physician:** This looks like arthritis. We'll start with anti-inflammatory medication.
            """
        },
        {
            "id": "case_003",
            "conversation": """
            **Patient:** I'm having trouble breathing and chest tightness.
            **Physician:** This could be asthma. Let's do a breathing test.
            """
        }
    ]
    
    results = []
    
    for case in conversations:
        print(f"Processing {case['id']}...")
        result = notetaker.process_conversation(case['conversation'])
        results.append({
            'case_id': case['id'],
            'symptoms': result['Symptoms'],
            'sentiment': result['Sentiment_Analysis'][0]['sentiment'] if result['Sentiment_Analysis'] else 'Unknown',
            'diagnosis': result['Diagnosis']
        })
    
    print("\nBATCH PROCESSING RESULTS:")
    for result in results:
        print(f"Case {result['case_id']}:")
        print(f"  Symptoms: {', '.join(result['symptoms'][:3])}")
        print(f"  Sentiment: {result['sentiment']}")
        print(f"  Diagnosis: {', '.join(result['diagnosis'][:2])}")
        print()

def example_6_custom_analysis():
    """Example 6: Custom analysis and filtering"""
    print("\n" + "="*60)
    print("EXAMPLE 6: CUSTOM ANALYSIS")
    print("="*60)
    
    notetaker = PhysicianNotetaker()
    
    conversation = """
    **Patient:** I've been having migraines, neck pain, and shoulder stiffness.
    **Physician:** How long have you had these symptoms?
    **Patient:** About three weeks. I work at a computer all day.
    **Physician:** This sounds like tension headaches from poor posture.
    **Patient:** What can I do about it?
    **Physician:** I'll refer you to a physiotherapist and give you some exercises.
    """
    
    result = notetaker.process_conversation(conversation)
    
    print("CUSTOM ANALYSIS:")
    

    high_confidence_symptoms = [s for s in result['Symptoms'] if len(s) > 3]
    print(f"High-confidence symptoms: {', '.join(high_confidence_symptoms)}")
    

    sentiments = [s['sentiment'] for s in result['Sentiment_Analysis']]
    sentiment_counts = {}
    for sentiment in sentiments:
        sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
    
    print(f"Sentiment distribution: {sentiment_counts}")
    

    key_phrases = result['Key_Medical_Phrases']
    pain_related = [phrase for phrase in key_phrases if 'pain' in phrase.lower()]
    treatment_related = [phrase for phrase in key_phrases if any(word in phrase.lower() for word in ['therapy', 'exercise', 'medication'])]
    
    print(f"Pain-related phrases: {', '.join(pain_related)}")
    print(f"Treatment-related phrases: {', '.join(treatment_related)}")

def main():
    """Run all examples"""
    print("MEDICAL NLP PIPELINE - EXAMPLE USAGE")
    print("This script demonstrates various usage scenarios.")
    
    try:
        example_1_basic_usage()
        example_2_anxious_patient()
        example_3_reassured_patient()
        example_4_complex_medical_case()
        example_5_batch_processing()
        example_6_custom_analysis()
        
        print("\n" + "="*60)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY!")
        print("="*60)
        
    except Exception as e:
        print(f"Error running examples: {e}")
        print("Please ensure all dependencies are installed correctly.")

if __name__ == "__main__":
    main()
