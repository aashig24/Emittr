"""
Test script for the Medical NLP Pipeline
=======================================

This script tests the complete medical NLP pipeline with various test cases
to ensure proper functionality and accuracy.
"""

import json
import sys
from medical_nlp_pipeline import PhysicianNotetaker

def test_basic_functionality():
    """Test basic pipeline functionality"""
    print("Testing basic functionality...")
    
    try:
        # Initialize the pipeline
        notetaker = PhysicianNotetaker()
        print("+ Pipeline initialized successfully")
        
        # Test with minimal conversation
        minimal_conversation = """
        **Physician:** How are you feeling today?
        **Patient:** I have some neck pain after my car accident.
        **Physician:** I see. Let's examine you.
        """
        
        result = notetaker.process_conversation(minimal_conversation)
        
        # Check if result has expected structure
        expected_keys = ['Patient_Name', 'Symptoms', 'Diagnosis', 'Treatment', 
                        'Current_Status', 'Prognosis', 'Summary', 'Sentiment_Analysis', 
                        'SOAP_Note', 'Key_Medical_Phrases']
        
        for key in expected_keys:
            if key not in result:
                print(f"- Missing key: {key}")
                return False
        
        print("+ Basic functionality test passed")
        return True
        
    except Exception as e:
        print(f"- Basic functionality test failed: {e}")
        return False

def test_entity_extraction():
    """Test medical entity extraction"""
    print("\nTesting entity extraction...")
    
    try:
        notetaker = PhysicianNotetaker()
        
        test_conversation = """
        **Patient:** I have severe back pain and neck stiffness after my whiplash injury.
        **Physician:** Have you received any physiotherapy treatment?
        **Patient:** Yes, I had ten sessions of physiotherapy and took painkillers.
        """
        
        entities = notetaker.ner.extract_medical_entities(test_conversation)
        
        # Check if entities are extracted
        if not entities['symptoms']:
            print("- No symptoms extracted")
            return False
        
        if not entities['treatments']:
            print("- No treatments extracted")
            return False
        
        print("+ Entity extraction test passed")
        return True
        
    except Exception as e:
        print(f"- Entity extraction test failed: {e}")
        return False

def test_sentiment_analysis():
    """Test sentiment analysis"""
    print("\nTesting sentiment analysis...")
    
    try:
        notetaker = PhysicianNotetaker()
        
        # Test different sentiment cases
        test_cases = [
            ("I'm really worried about my condition.", "NEGATIVE"),
            ("I feel much better now, thank you!", "POSITIVE"),
            ("The medication is working as expected.", "NEUTRAL")
        ]
        
        for text, expected_sentiment in test_cases:
            sentiment = notetaker.sentiment_analyzer.analyze_sentiment(text)
            
            if not sentiment.sentiment:
                print(f"- No sentiment detected for: {text}")
                return False
        
        print("+ Sentiment analysis test passed")
        return True
        
    except Exception as e:
        print(f"- Sentiment analysis test failed: {e}")
        return False

def test_soap_generation():
    """Test SOAP note generation"""
    print("\nTesting SOAP note generation...")
    
    try:
        notetaker = PhysicianNotetaker()
        
        test_conversation = """
        **Patient:** I have neck pain after a car accident.
        **Physician:** Let me examine you. Your neck has good range of motion.
        **Physician:** Based on your symptoms, this appears to be whiplash.
        **Physician:** I recommend physiotherapy and pain management.
        """
        
        soap_note = notetaker.soap_generator.generate_soap_note(test_conversation)
        
        # Check if SOAP note has all required sections
        required_sections = ['Subjective', 'Objective', 'Assessment', 'Plan']
        for section in required_sections:
            if section not in soap_note:
                print(f"- Missing SOAP section: {section}")
                return False
        
        print("+ SOAP note generation test passed")
        return True
        
    except Exception as e:
        print(f"- SOAP note generation test failed: {e}")
        return False

def test_full_pipeline():
    """Test the complete pipeline with sample conversation"""
    print("\nTesting full pipeline...")
    
    try:
        notetaker = PhysicianNotetaker()
        
        # Use the provided sample conversation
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
        
        result = notetaker.process_conversation(sample_conversation)
        
        # Validate results
        if not result['Symptoms']:
            print("- No symptoms extracted from sample conversation")
            return False
        
        if not result['Sentiment_Analysis']:
            print("- No sentiment analysis performed")
            return False
        
        if not result['SOAP_Note']:
            print("- No SOAP note generated")
            return False
        
        # Save results for inspection
        with open('test_results.json', 'w') as f:
            json.dump(result, f, indent=2)
        
        print("+ Full pipeline test passed")
        print("+ Results saved to test_results.json")
        return True
        
    except Exception as e:
        print(f"- Full pipeline test failed: {e}")
        return False

def run_performance_test():
    """Run performance test"""
    print("\nRunning performance test...")
    
    try:
        import time
        
        notetaker = PhysicianNotetaker()
        
        # Test conversation
        test_conversation = """
        **Patient:** I have neck pain after a car accident.
        **Physician:** Let me examine you and provide treatment.
        """
        
        # Measure processing time
        start_time = time.time()
        result = notetaker.process_conversation(test_conversation)
        end_time = time.time()
        
        processing_time = end_time - start_time
        
        print(f"+ Processing time: {processing_time:.2f} seconds")
        
        if processing_time > 30:  # More than 30 seconds is too slow
            print("! Warning: Processing time is quite slow")
        
        return True
        
    except Exception as e:
        print(f"- Performance test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("="*50)
    print("MEDICAL NLP PIPELINE TEST SUITE")
    print("="*50)
    
    tests = [
        test_basic_functionality,
        test_entity_extraction,
        test_sentiment_analysis,
        test_soap_generation,
        test_full_pipeline,
        run_performance_test
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"- Test {test.__name__} failed with exception: {e}")
    
    print("\n" + "="*50)
    print(f"TEST RESULTS: {passed}/{total} tests passed")
    print("="*50)
    
    if passed == total:
        print("+ All tests passed! The pipeline is working correctly.")
        return 0
    else:
        print("- Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
