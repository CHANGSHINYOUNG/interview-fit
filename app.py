import json
import math
import os
import re
from collections import Counter
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types


# ------------------------------------------------------------
# Interview-Fit Streamlit App
# ------------------------------------------------------------
# A complete Streamlit web app in one file.
# Main features:
# 1. Generate three interview follow-up questions from a cover letter.
# 2. Evaluate a user's answer and rewrite it into a stronger interview response.
# 3. Use Streamlit session_state so previous results stay on screen after clicks.
# ------------------------------------------------------------


# Load environment variables from a local .env file.
# Example: GEMINI_API_KEY=AIza...
load_dotenv()


DEFAULT_MODEL_NAME = "gemini-3.1-flash-lite"
DEFAULT_MODEL_LABEL = "Gemini 3.1 Flash-Lite"


def get_saved_api_key() -> str:
    """
    Safely load the API key in both deployed and local environments.

    1. Streamlit Community Cloud: st.secrets["GEMINI_API_KEY"]
    2. Local computer: GEMINI_API_KEY from the .env file
    3. If neither exists, return an empty string.
    """
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""

    return secret_key or os.getenv("GEMINI_API_KEY", "")


def setup_page() -> None:
    """Configure the Streamlit page and shared CSS."""
    st.set_page_config(
        page_title="Interview-Fit",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Add a small amount of CSS on top of Streamlit's default UI.
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1080px;
        }
        .interview-title {
            font-size: 2.2rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
        }
        .interview-subtitle {
            color: #5f6368;
            font-size: 1.02rem;
            margin-bottom: 1.5rem;
        }
        .step-box {
            border: 1px solid #e6e8eb;
            border-radius: 8px;
            padding: 1.2rem 1.2rem 0.8rem 1.2rem;
            margin-bottom: 1.2rem;
            background: #ffffff;
        }
        .score-card {
            border: 1px solid #e6e8eb;
            border-radius: 8px;
            padding: 1rem;
            background: #f8fafc;
            text-align: center;
        }
        .score-label {
            color: #5f6368;
            font-size: 0.9rem;
            margin-bottom: 0.35rem;
        }
        .score-value {
            font-size: 1.6rem;
            font-weight: 800;
            color: #2563eb;
        }
        div[data-testid="stSidebar"] {
            background: #f8fafc;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_session_state() -> None:
    """Initialize values that should remain available across button clicks."""
    default_values = {
        "generated_questions": [],
        "feedback_result": None,
        "last_cover_letter": "",
        "last_interview_type": "",
        "last_job_field": "",
    }

    for key, value in default_values.items():
        if key not in st.session_state:
            st.session_state[key] = value


def generate_demo_questions(interview_type: str, job_field: str, cover_letter: str) -> List[str]:
    """
    Create demo questions so the app can still be presented if the API quota is blocked.

    This is not a real AI call, but it reflects the selected interview type and target field
    so the full user experience can be demonstrated reliably.
    """
    short_cover_letter = cover_letter.strip().replace("\n", " ")[:80]

    return [
        (
            f"As a candidate for {job_field}, clearly separate what you personally did from what your team did "
            f"in the experience described in your cover letter. In relation to '{short_cover_letter}...', "
            "how can you prove your individual contribution?"
        ),
        (
            f"If a similar situation happened again in a {interview_type} interview context, "
            "what would you decide differently? Break your answer down using Situation, Task, Action, and Result."
        ),
        (
            f"Why is the outcome of this experience meaningful for the {job_field} field? "
            "Include measurable evidence, a comparison point, and what you learned."
        ),
    ]


def generate_demo_feedback(job_field: str, selected_question: str, user_answer: str) -> Dict[str, Any]:
    """
    Create demo feedback so the feedback screen remains available if the API quota is blocked.

    This is a rule-based sample result rather than a real LLM evaluation.
    """
    answer_length = len(user_answer.strip())
    logic_score = 4 if answer_length >= 180 else 3
    job_fit_score = 4 if job_field.strip() in user_answer else 3
    delivery_score = 4 if any(word.lower() in user_answer.lower() for word in ["result", "impact", "learned", "improved"]) else 3

    return {
        "scores": {
            "logic": logic_score,
            "job_fit": job_fit_score,
            "delivery": delivery_score,
        },
        "feedback": (
            "This is sample feedback generated in demo mode. The overall direction of the answer is clear, "
            "but it would be stronger if the first sentence stated the main point directly. Then, organize the "
            "answer into situation, action, and result. The response would also be more persuasive if it included "
            "specific evidence, numbers, or observable changes."
        ),
        "rewritten_answer": (
            f"This experience shows that I can bring structured problem-solving and execution skills to {job_field}. "
            f"In response to the question, '{selected_question}', I would explain that I first identified the root cause, "
            "set priorities, and clarified responsibilities within the team. I took ownership of my part by defining "
            "clear deadlines and success criteria. As a result, the team was able to approach the problem more systematically, "
            "and I learned how to make decisions based on evidence rather than assumptions."
        ),
    }


def get_gemini_client(api_key: str) -> genai.Client:
    """Create a Gemini client using the user's API key."""
    return genai.Client(api_key=api_key)


def extract_json_from_text(text: str) -> Dict[str, Any]:
    """
    Safely extract JSON from an AI response.

    Even when the model is asked to return JSON, extra text can occasionally appear.
    This helper finds the JSON object and parses it.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start_index = text.find("{")
        end_index = text.rfind("}")

        if start_index == -1 or end_index == -1 or start_index >= end_index:
            raise ValueError("Could not find a valid JSON object in the AI response.")

        json_text = text[start_index : end_index + 1]
        return json.loads(json_text)


def generate_interview_questions(
    api_key: str,
    model_name: str,
    interview_type: str,
    job_field: str,
    cover_letter: str,
) -> List[str]:
    """Generate three interview follow-up questions from the cover letter and target field."""
    client = get_gemini_client(api_key)

    system_prompt = (
        "You are a professional interviewer with 10 years of experience. "
        "Write three sharp and specific follow-up questions that can verify whether "
        "the candidate's cover letter experience is genuine."
    )

    user_prompt = f"""
Based on the information below, create three pressure-style follow-up interview questions
that test the STAR method: Situation, Task, Action, and Result.

[Interview Type]
{interview_type}

[Target Role or Field]
{job_field}

[Cover Letter]
{cover_letter}

[Output Rules]
- Return only valid JSON.
- Put exactly three question strings in the questions array.
- Questions must be specific and should test authenticity, individual role, impact, limitations, and lessons learned.
- Write all questions in English.

[JSON Example]
{{
  "questions": [
    "Question 1",
    "Question 2",
    "Question 3"
  ]
}}
"""

    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.7,
            response_mime_type="application/json",
        ),
    )

    content = response.text or ""
    parsed = extract_json_from_text(content)
    questions = parsed.get("questions", [])

    if not isinstance(questions, list) or len(questions) != 3:
        raise ValueError("The AI did not return exactly three questions in the expected format.")

    return [str(question).strip() for question in questions]


def evaluate_answer(
    api_key: str,
    model_name: str,
    interview_type: str,
    job_field: str,
    cover_letter: str,
    selected_question: str,
    user_answer: str,
) -> Dict[str, Any]:
    """Evaluate the user's answer and generate feedback plus a rewritten answer."""
    client = get_gemini_client(api_key)

    system_prompt = (
        "Analyze the candidate's answer and strictly evaluate its logic and role fit. "
        "Then rewrite it into a much smoother, more persuasive model answer suitable "
        "for a business and professional interview setting."
    )

    user_prompt = f"""
Evaluate the interview question and candidate answer below.

[Interview Type]
{interview_type}

[Target Role or Field]
{job_field}

[Cover Letter Reference]
{cover_letter}

[Interview Question]
{selected_question}

[Candidate Answer]
{user_answer}

[Evaluation Criteria]
1. Logic: Does the answer state the main point clearly and follow a coherent structure?
2. Role/Fit: Does the answer connect to the competencies required in the target role or field?
3. Delivery: Is the answer clear, concise, and persuasive for an interviewer?

[Output Rules]
- Return only valid JSON.
- Scores must be integers from 1 to 5.
- Write strict but helpful feedback in English.
- The rewritten_answer should be in English, start with the main point, and emphasize specific impact.

[JSON Example]
{{
  "scores": {{
    "logic": 4,
    "job_fit": 3,
    "delivery": 4
  }},
  "feedback": "Feedback text",
  "rewritten_answer": "Rewritten answer text"
}}
"""

    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.5,
            response_mime_type="application/json",
        ),
    )

    content = response.text or ""
    parsed = extract_json_from_text(content)

    required_keys = {"scores", "feedback", "rewritten_answer"}
    if not required_keys.issubset(parsed.keys()):
        raise ValueError("The AI did not return the feedback result in the expected format.")

    return parsed


def render_sidebar() -> Dict[str, Any]:
    """Render sidebar inputs and return the user's selections."""
    with st.sidebar:
        st.title("🎓 Interview-Fit")
        st.caption(
            "An AI interview preparation service that generates follow-up questions "
            "from a cover letter and evaluates answers from an interviewer's perspective."
        )

        st.divider()

        interview_type = st.selectbox(
            "Interview Type",
            ["Student organization / club / student council", "College / graduate school interview", "Internship / entry-level job interview"],
        )

        job_field = st.text_input(
            "Target Role or Field",
            placeholder="e.g., marketing planning, backend development, data analysis",
        )

        st.caption(f"Gemini model: {DEFAULT_MODEL_LABEL} is used automatically.")

        demo_mode = st.toggle(
            "Demo Mode",
            value=False,
            help="Turn this on to demonstrate the full app flow without making a real API call.",
        )

        saved_api_key = get_saved_api_key()

        if saved_api_key:
            st.success("Gemini API key is connected securely.")
            with st.expander("Temporarily test with another API key"):
                typed_api_key = st.text_input(
                    "Gemini API Key",
                    type="password",
                    placeholder="Enter a Gemini API key starting with AIza",
                    help="If left blank, the saved key will be used.",
                )
            api_key = typed_api_key or saved_api_key
        else:
            api_key = st.text_input(
                "Gemini API Key",
                type="password",
                placeholder="Enter a Gemini API key starting with AIza",
                help="You can also save GEMINI_API_KEY in a .env file or Streamlit Secrets.",
            )

        st.divider()
        st.caption("Tip: Gemini's free tier has usage limits. The API key is used only for AI calls.")

    return {
        "interview_type": interview_type,
        "job_field": job_field,
        "api_key": api_key,
        "model_name": DEFAULT_MODEL_NAME,
        "demo_mode": demo_mode,
    }


def render_question_results(questions: List[str]) -> None:
    """Display the three generated questions."""
    st.subheader("Step 2: AI-Generated Interview Questions")

    if not questions:
        st.info("No questions have been generated yet. Enter a cover letter in Step 1 and click the button.")
        return

    for index, question in enumerate(questions, start=1):
        with st.expander(f"Question {index}", expanded=True):
            st.write(question)


def render_project_overview() -> None:
    """Show a short project overview for evaluators and users."""
    with st.expander("Project Overview", expanded=False):
        st.markdown(
            """
            **Problem Framing**  
            College students and job seekers often struggle to predict follow-up questions based on their
            cover letters, and it is difficult for them to evaluate whether their answers are logical and role-relevant.

            **Role of the AI System**  
            This app combines two AI components: an LLM-based interviewer that generates follow-up questions and
            feedback, and a standalone machine learning fit predictor that uses TF-IDF keyword weighting to
            estimate resume-to-job-description alignment without relying on a generative AI API.

            **User Value**  
            Users can practice likely interview questions, improve their answers, and estimate how closely their
            resume or cover letter matches a target job description.
            """
        )


def render_score_card(label: str, score: int) -> None:
    """Display a score as a compact card."""
    stars = "★" * score + "☆" * (5 - score)
    st.markdown(
        f"""
        <div class="score-card">
            <div class="score-label">{label}</div>
            <div class="score-value">{score}/5</div>
            <div>{stars}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feedback_result(feedback_result: Dict[str, Any] | None) -> None:
    """Display the AI feedback result."""
    st.subheader("Step 4: AI Feedback Result")

    if not feedback_result:
        st.info("No feedback has been generated yet. Enter your answer in Step 3 and click the evaluation button.")
        return

    scores = feedback_result.get("scores", {})
    logic_score = int(scores.get("logic", 0))
    job_fit_score = int(scores.get("job_fit", 0))
    delivery_score = int(scores.get("delivery", 0))

    col1, col2, col3 = st.columns(3)
    with col1:
        render_score_card("Logic", logic_score)
    with col2:
        render_score_card("Role/Fit", job_fit_score)
    with col3:
        render_score_card("Delivery", delivery_score)

    st.markdown("#### Qualitative Feedback")
    st.info(str(feedback_result.get("feedback", "")).strip())

    st.markdown("#### Rewritten Model Answer")
    st.success(str(feedback_result.get("rewritten_answer", "")).strip())


def validate_question_inputs(api_key: str, job_field: str, cover_letter: str, demo_mode: bool) -> bool:
    """Validate required inputs before generating questions."""
    if not api_key and not demo_mode:
        st.error("Please enter your Gemini API key.")
        return False

    if not job_field.strip():
        st.error("Please enter the target role or field.")
        return False

    if len(cover_letter.strip()) < 50:
        st.error("Please enter a more detailed cover letter. At least 50 characters are recommended.")
        return False

    return True


def validate_feedback_inputs(api_key: str, selected_question: str, user_answer: str, demo_mode: bool) -> bool:
    """Validate required inputs before generating feedback."""
    if not api_key and not demo_mode:
        st.error("Please enter your Gemini API key.")
        return False

    if not selected_question:
        st.error("Please generate interview questions first.")
        return False

    if len(user_answer.strip()) < 20:
        st.error("Please enter a more detailed answer. At least 20 characters are recommended.")
        return False

    return True


def show_ai_error(error: Exception) -> None:
    """Show AI API errors in beginner-friendly language."""
    error_text = str(error)

    if "RESOURCE_EXHAUSTED" in error_text or "quota" in error_text.lower():
        st.error(
            "The free AI usage quota has been reached. Please wait and try again, "
            "or turn on Demo Mode in the sidebar."
        )
        with st.expander("View original error"):
            st.code(error_text)
        return

    if "API key" in error_text or "permission" in error_text.lower():
        st.error("The API key may be missing or invalid. Please check your Gemini API key.")
        with st.expander("View original error"):
            st.code(error_text)
        return

    st.error(f"An error occurred while calling the AI model: {error}")


ENGLISH_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "our", "that", "the", "their", "this", "to",
    "we", "with", "you", "your", "will", "can", "should", "must", "about", "into",
    "within", "using", "use", "used", "work", "working", "role", "team", "candidate",
}


def tokenize_text(text: str) -> List[str]:
    """Convert text into simple lowercase word tokens and remove common English stop words."""
    words = re.findall(r"[a-zA-Z][a-zA-Z+#.-]*", text.lower())
    return [word for word in words if word not in ENGLISH_STOP_WORDS and len(word) > 2]


def calculate_tfidf_keyword_coverage(jd_text: str, resume_text: str) -> Dict[str, Any]:
    """
    Calculate a resume-to-JD fit score using a simple TF-IDF keyword coverage method.

    The model identifies important keywords in the job description and checks whether those
    keywords also appear in the resume or cover letter.
    """
    jd_tokens = tokenize_text(jd_text)
    resume_tokens = tokenize_text(resume_text)

    if not jd_tokens or not resume_tokens:
        raise ValueError("Both texts need enough meaningful words for TF-IDF analysis.")

    documents = [jd_tokens, resume_tokens]
    document_count = len(documents)
    document_frequency = Counter()

    for document in documents:
        for token in set(document):
            document_frequency[token] += 1

    jd_term_frequency = Counter(jd_tokens)
    jd_total_terms = len(jd_tokens)
    resume_token_set = set(resume_tokens)

    jd_keyword_scores = []
    for token, count in jd_term_frequency.items():
        tf = count / jd_total_terms
        idf = math.log((document_count + 1) / (document_frequency[token] + 1)) + 1
        tfidf_score = tf * idf
        jd_keyword_scores.append((token, tfidf_score, token in resume_token_set))

    jd_keyword_scores.sort(key=lambda item: item[1], reverse=True)
    top_keywords = jd_keyword_scores[:20]
    matched_keywords = [keyword for keyword, _score, is_matched in top_keywords if is_matched]
    missing_keywords = [keyword for keyword, _score, is_matched in top_keywords if not is_matched]
    fit_score = round((len(matched_keywords) / len(top_keywords)) * 100, 1) if top_keywords else 0.0

    return {
        "fit_score": fit_score,
        "matched_keywords": matched_keywords[:12],
        "missing_keywords": missing_keywords[:12],
        "keyword_count": len(top_keywords),
    }


def render_llm_interviewer_tab(
    api_key: str,
    model_name: str,
    interview_type: str,
    job_field: str,
    demo_mode: bool,
) -> None:
    """Render the original Gemini-powered interview question and feedback workflow."""
    st.subheader("📝 Cover Letter Input")

    st.markdown('<div class="step-box">', unsafe_allow_html=True)
    st.subheader("Step 1: Enter Your Cover Letter")
    cover_letter = st.text_area(
        "Cover Letter",
        value=st.session_state.last_cover_letter,
        height=280,
        placeholder=(
            "Paste your cover letter, including experiences, projects, activities, achievements, and motivation.\n"
            "The more specific your writing is, the sharper the AI-generated follow-up questions will be."
        ),
        key="llm_cover_letter",
    )

    generate_button = st.button("🔥 Generate Follow-Up Questions", use_container_width=True)

    if generate_button:
        if validate_question_inputs(api_key, job_field, cover_letter, demo_mode):
            with st.spinner("The AI interviewer is reading your cover letter and generating questions..."):
                try:
                    if demo_mode:
                        questions = generate_demo_questions(interview_type, job_field, cover_letter)
                    else:
                        questions = generate_interview_questions(
                            api_key=api_key,
                            model_name=model_name,
                            interview_type=interview_type,
                            job_field=job_field,
                            cover_letter=cover_letter,
                        )
                    st.session_state.generated_questions = questions
                    st.session_state.feedback_result = None
                    st.session_state.last_cover_letter = cover_letter
                    st.session_state.last_interview_type = interview_type
                    st.session_state.last_job_field = job_field
                    if demo_mode:
                        st.warning("Generated three follow-up questions in Demo Mode.")
                    else:
                        st.success("Generated three follow-up questions.")
                except Exception as error:
                    show_ai_error(error)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="step-box">', unsafe_allow_html=True)
    render_question_results(st.session_state.generated_questions)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="step-box">', unsafe_allow_html=True)
    st.subheader("Step 3: Write Your Answer and Get Feedback")

    questions = st.session_state.generated_questions
    selected_question = ""

    if questions:
        selected_question = st.selectbox(
            "Select a Question for Feedback",
            questions,
        )
    else:
        st.selectbox(
            "Select a Question for Feedback",
            ["Please generate questions in Step 1 first."],
            disabled=True,
        )

    user_answer = st.text_area(
        "Your Answer",
        height=220,
        placeholder=(
            "Write your answer to the selected question.\n"
            "Example: To solve this problem, I first analyzed the root cause..."
        ),
    )

    feedback_button = st.button("📊 Evaluate and Rewrite My Answer", use_container_width=True)

    if feedback_button:
        if validate_feedback_inputs(api_key, selected_question, user_answer, demo_mode):
            with st.spinner("The AI interview coach is evaluating your answer and writing a stronger version..."):
                try:
                    if demo_mode:
                        feedback_result = generate_demo_feedback(job_field, selected_question, user_answer)
                    else:
                        feedback_result = evaluate_answer(
                            api_key=api_key,
                            model_name=model_name,
                            interview_type=interview_type,
                            job_field=job_field,
                            cover_letter=cover_letter,
                            selected_question=selected_question,
                            user_answer=user_answer,
                        )
                    st.session_state.feedback_result = feedback_result
                    if demo_mode:
                        st.warning("Generated the answer evaluation screen in Demo Mode.")
                    else:
                        st.success("Answer evaluation and rewrite completed.")
                except Exception as error:
                    show_ai_error(error)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="step-box">', unsafe_allow_html=True)
    render_feedback_result(st.session_state.feedback_result)
    st.markdown("</div>", unsafe_allow_html=True)


def render_fit_score_predictor_tab() -> None:
    """Render the standalone ML fit score predictor using TF-IDF keyword coverage."""
    st.subheader("📈 Resume - JD Fit Score Predictor")
    st.markdown(
        "This feature evaluates the alignment between a resume or cover letter and a target job description "
        "using a standalone Machine Learning approach: **TF-IDF keyword weighting and keyword coverage**."
    )

    col1, col2 = st.columns(2)
    with col1:
        jd_input = st.text_area(
            "Paste the Job Description (JD) here:",
            height=220,
            placeholder=(
                "Example: We are looking for a marketing specialist with experience in Figma, "
                "content strategy, campaign analysis, and cross-functional collaboration..."
            ),
        )
    with col2:
        resume_input = st.text_area(
            "Paste your Resume / Cover Letter here:",
            height=220,
            placeholder=(
                "Example: I developed content strategies, designed campaign materials in Figma, "
                "and analyzed campaign performance metrics..."
            ),
        )

    if st.button("Calculate Fit Score", use_container_width=True):
        if not jd_input.strip() or not resume_input.strip():
            st.error("Please provide both the Job Description and your Resume/Cover Letter to calculate the score.")
            return

        with st.spinner("Analyzing TF-IDF keyword weights and calculating coverage..."):
            try:
                coverage_result = calculate_tfidf_keyword_coverage(jd_input, resume_input)
                fit_score = coverage_result["fit_score"]
            except ValueError:
                st.error("The text is too short or contains only common words. Please add more specific job-related content.")
                return

        st.success(f"Analysis Complete! TF-IDF Keyword Coverage Score: **{fit_score}%**")
        st.progress(min(int(fit_score), 100))

        score_col1, score_col2, score_col3 = st.columns(3)
        with score_col1:
            render_score_card("Keyword Fit", int(round(min(fit_score / 20, 5))))
        with score_col2:
            st.metric("JD Keyword Coverage", f"{fit_score}%")
        with score_col3:
            st.metric("Model Type", "TF-IDF")

        if coverage_result["matched_keywords"]:
            st.markdown("#### Matched Important JD Keywords")
            st.write(", ".join(coverage_result["matched_keywords"]))

        if coverage_result["missing_keywords"]:
            st.markdown("#### Important JD Keywords to Consider")
            st.write(", ".join(coverage_result["missing_keywords"]))

        st.markdown("#### Interpretation")
        if fit_score >= 40:
            st.info(
                "**Great!** Your resume shows strong keyword alignment with the core requirements of this job description. "
                "For an even stronger application, add measurable achievements connected to these shared keywords."
            )
        elif fit_score >= 20:
            st.warning(
                "**Moderate fit.** Your resume has some overlap with the job description, but you should make key skills, "
                "tools, and outcomes more explicit."
            )
        else:
            st.warning(
                "**Low keyword fit.** Try incorporating more core keywords, hard skills, tools, and responsibilities from "
                "the job description, as long as they honestly match your experience."
            )


def main() -> None:
    """Main function that controls the Streamlit app flow."""
    setup_page()
    initialize_session_state()

    sidebar_values = render_sidebar()
    interview_type = sidebar_values["interview_type"]
    job_field = sidebar_values["job_field"]
    api_key = sidebar_values["api_key"]
    model_name = sidebar_values["model_name"]
    demo_mode = sidebar_values["demo_mode"]

    st.markdown('<div class="interview-title">Interview-Fit</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="interview-subtitle">Find the questions an interviewer is likely to ask from your cover letter, then improve your answers with AI feedback.</div>',
        unsafe_allow_html=True,
    )
    render_project_overview()

    tab1, tab2 = st.tabs(["🤖 AI Interviewer (LLM)", "📊 Fit Score Predictor (ML)"])

    with tab1:
        render_llm_interviewer_tab(
            api_key=api_key,
            model_name=model_name,
            interview_type=interview_type,
            job_field=job_field,
            demo_mode=demo_mode,
        )

    with tab2:
        render_fit_score_predictor_tab()


if __name__ == "__main__":
    main()
