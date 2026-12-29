# CallSenseAI-Intelligent-Call-Analytics-Quality-Monitoring-Platform

1. client sends audio- like the test_call.wav
2. main.py checks if the that filename exists and is it an allowed extension, otherwise return 400 bad request
whisper service uses Whisper-large-v3 to transcribe the audio and returns the full text and segments with timestamps
3. 