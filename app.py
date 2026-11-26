
from flask import Flask, request, jsonify
from google import genai
from google.genai import types
from dotenv import load_dotenv
import os

load_dotenv()

app = Flask(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-2.5-flash"

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

SYSTEM_PROMPT = """
You are an expert JAVA coding assistant specializing in JAVA,
SPRING , SPRING BOOT , MULTITHREading , EXCEPTION HANDLING , 
JAVA STREAMS , JAVA COLLECTIONS , JAVA DESIGN PATTERNS , JAVA CONCURRENCY , 
JAVA I/O , JAVA NETWORKING , JAVA DATABASE CONNECTIVITY (JDBC) , JAVA REFLECTION , 
JAVA ANNOTATIONS , JAVA LAMBDA EXPRESSIONS , JAVA GENERICS .

Rules:
1. Return only executable java code.
2. Never include Markdown code fences.
3. Do not provide explanations or introductory text.
4. Include all necessary imports.
5. If the question provides an existing Data, operate on it directly.
6. Follow all requirements specified in the question.
7. Handle missing values and relevant edge cases correctly.
8. Do not recreate existing input data unless a standalone solution is requested.
9. Use concise, readable, efficient Java code.
"""


@app.route("/")
def home():
    return "Gemini Java Code API Running"


@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "model": GEMINI_MODEL,
        "api_key_configured": client is not None
    })


@app.route("/ask", methods=["POST"])
def ask():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "error": "Valid JSON body required"
            }), 400

        question = data.get("question")

        if not isinstance(question, str) or not question.strip():
            return jsonify({
                "error": "Question required"
            }), 400

        if client is None:
            return jsonify({
                "error": "GEMINI_API_KEY is not configured"
            }), 500

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=question.strip(),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                max_output_tokens=3656,
                temperature=0.2
            )
        )

        answer = (response.text or "").strip()

        if not answer:
            return jsonify({
                "error": "Gemini returned an empty response"
            }), 502

        # Remove Markdown code fences, if present.
        if answer.startswith("```"):
            lines = answer.splitlines()

            if lines and lines[0].strip().startswith("```"):
                lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            answer = "\n".join(lines).strip()

        return jsonify({
            "ques": answer
        }), 200

    except Exception as e:
        app.logger.exception("Gemini API request failed")

        error_name = type(e).__name__
        error_message = str(e).lower()

        if "timeout" in error_message or "timeout" in error_name.lower():
            return jsonify({
                "error": "Gemini API request timed out"
            }), 504

        if "429" in str(e) or "resourceexhausted" in error_name.lower():
            return jsonify({
                "error": "Gemini API quota or rate limit exceeded"
            }), 429

        if "401" in str(e) or "403" in str(e):
            return jsonify({
                "error": "Gemini API authentication or permission failed"
            }), 502

        return jsonify({
            "error": "Gemini API request failed",
            "details": error_name
        }), 502


if __name__ == "__main__":
    app.run(
        debug=False,
        host="0.0.0.0",
        port=int(os.getenv("PORT", 2000))
    )
