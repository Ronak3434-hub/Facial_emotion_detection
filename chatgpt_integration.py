import cohere
import os
from dotenv import load_dotenv

# ======================================================
# LOAD ENV VARIABLES
# ======================================================
load_dotenv()

COHERE_API_KEY = os.getenv("COHERE_API_KEY")

# ======================================================
# CHECK API KEY
# ======================================================
if not COHERE_API_KEY:
    raise ValueError("❌ COHERE_API_KEY not found in .env file")

# ======================================================
# INITIALIZE COHERE CLIENT
# ======================================================
co = cohere.Client(COHERE_API_KEY)

# ======================================================
# ANALYZE USER RESPONSES
# ======================================================
def analyze_responses(responses, detected_emotion="Unknown"):
    """
    Analyze questionnaire responses and generate
    a mental health summary using Cohere AI.
    """

    try:

        # Combine all responses into one paragraph
        combined_responses = "\n".join(responses)

        # Prompt Engineering
        analysis_prompt = f"""
You are an empathetic and professional AI mental health assistant.

A user's facial emotion was detected as:
{detected_emotion}

The user answered the following mental health questions:

{combined_responses}

Your task:

1. Analyze the emotional condition of the user.
2. Identify stress, anxiety, sadness, emotional exhaustion, or positivity.
3. Provide a supportive and caring mental health summary.
4. Suggest healthy activities or coping strategies.
5. If necessary, recommend seeking professional support.
6. Keep the tone warm, supportive, and non-judgmental.

Give the response in this format:

🧠 Emotional Summary:
...

📊 Mental State Analysis:
...

💡 Suggestions:
...

❤️ Encouragement:
...
"""

        # Generate response
        response = co.chat(
            model="command-r-plus",
            message=analysis_prompt,
            temperature=0.7
        )

        return response.text.strip()

    except Exception as e:

        return f"⚠️ Error during analysis: {str(e)}"