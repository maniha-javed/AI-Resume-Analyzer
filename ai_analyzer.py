import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

client = Groq(api_key=api_key)


def analyze_resume(resume_text, job_description=""):

    prompt = f"""
    Analyze the following resume.

    Resume:
    {resume_text}

    Job Description:
    {job_description}

    Provide the analysis in these sections:

    1. Technical Skills
    2. Soft Skills
    3. Resume Strengths
    4. Areas for Improvement
    5. Suggestions to Improve the Resume
    6. Job Description Match

    Be honest, specific, and beginner-friendly.
    Do not invent skills or experience.
    """

    response = client.chat.completions.create(
       model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3
    )

    return response.choices[0].message.content