import streamlit as st
import google.generativeai as genai
import os
import PyPDF2
from dotenv import load_dotenv
import json

# Add debugging information
st.set_page_config(page_title="Smart ATS with RAG", layout="wide")

# ====== DEBUGGING SECTION ======
st.sidebar.title("Debug Info")
st.sidebar.write("Streamlit is running!")

# ====== SETUP ====== 
try:
    # Try importing sentence_transformers and faiss
    from sentence_transformers import SentenceTransformer
    import faiss
    st.sidebar.success("✅ All libraries imported successfully")
    
    # Load environment variables
    load_dotenv()
    
    # Try multiple ways to get the API key
    api_key = None
    
    # Method 1: From .env file
    api_key = os.getenv("GOOGLE_API_KEY")
    
    # Method 2: From Streamlit secrets (if using Streamlit Cloud)
    if not api_key:
        try:
            api_key = st.secrets["GOOGLE_API_KEY"]
        except:
            pass
    
    # Method 3: Direct input in sidebar
    if not api_key:
        st.sidebar.warning("⚠️ API key not found in environment")
        api_key = st.sidebar.text_input("Enter your Google AI API Key:", type="password")
    
    if not api_key:
        st.sidebar.error("❌ GOOGLE_API_KEY not provided")
        st.error("""
        ❌ **Google AI API Key Missing!**
        
        Please set up your API key using one of these methods:
        
        1. **Create a .env file** in your project directory with:
           ```
           GOOGLE_API_KEY=your_api_key_here
           ```
        
        2. **Get your API key** from: https://makersuite.google.com/app/apikey
        
        3. **Or enter it in the sidebar** (temporary solution)
        """)
        GEMINI_AVAILABLE = False
    else:
        try:
            # Configure Gemini with the API key
            genai.configure(api_key=api_key)
            
            # Test the API key by trying to initialize a model
            test_model = genai.GenerativeModel("gemini-1.5-flash")
            
            st.sidebar.success("✅ Gemini API configured successfully")
            GEMINI_AVAILABLE = True
            
        except Exception as e:
            st.sidebar.error(f"❌ Gemini API configuration failed: {str(e)}")
            st.error(f"""
            ❌ **Gemini API Error**: {str(e)}
            
            Please check:
            1. Your API key is valid
            2. You have enabled the Gemini API in your Google Cloud project
            3. Your API key has the necessary permissions
            
            Get your API key from: https://makersuite.google.com/app/apikey
            """)
            GEMINI_AVAILABLE = False
    
    # Load embedding model with error handling
    @st.cache_resource
    def load_embedder():
        try:
            return SentenceTransformer("all-MiniLM-L6-v2")
        except Exception as e:
            st.sidebar.error(f"Error loading embedding model: {e}")
            return None
    
    embedder = load_embedder()
    
    if embedder is None:
        st.sidebar.warning("⚠️ Using simplified version without RAG")
        USE_RAG = False
    else:
        st.sidebar.success("✅ Embedding model loaded")
        USE_RAG = True
    
except ImportError as e:
    st.sidebar.error(f"Missing library: {e}")
    st.error(f"""
    ❌ **Missing Required Library**: {e}
    
    Please install with:
    ```bash
    pip install sentence-transformers faiss-cpu python-dotenv google-generativeai
    ```
    """)
    USE_RAG = False
    embedder = None
    GEMINI_AVAILABLE = False

# Knowledge base and FAISS setup (only if RAG is available)
if USE_RAG and embedder:
    try:
        knowledge_docs = [
            "For ATS optimization, include keywords exactly as in the job description.",
            "Technical resumes should mention programming languages, frameworks, and tools explicitly.",
            "Data Scientist roles often require Python, SQL, machine learning, and data visualization.",
            "Software Engineers should highlight algorithms, system design, and version control.",
            "Use action verbs like 'developed', 'implemented', 'designed', 'optimized' in resume.",
            "Include quantifiable achievements with numbers and percentages.",
            "Match your skills section with job requirements exactly.",
            "Use industry-standard terminology and acronyms from the job posting.",
            "Tailor your resume for each job application to improve ATS scores.",
            "Include soft skills mentioned in the job description."
        ]
        
        # Build FAISS index
        embeddings = embedder.encode(knowledge_docs, convert_to_numpy=True)
        dim = embeddings.shape[1]
        faiss.normalize_L2(embeddings)
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        st.sidebar.success("✅ FAISS index built successfully")
        
        def retrieve_context(query, k=3):
            try:
                q_emb = embedder.encode([query], convert_to_numpy=True)
                faiss.normalize_L2(q_emb)
                D, I = index.search(q_emb, k)
                return "\n".join([knowledge_docs[i] for i in I[0]])
            except Exception as e:
                st.sidebar.warning(f"RAG context retrieval failed: {e}")
                return ""
            
    except Exception as e:
        st.sidebar.error(f"Error setting up RAG: {e}")
        USE_RAG = False

def extract_text_from_pdf(uploaded_file):
    """Extract text from uploaded PDF file"""
    try:
        reader = PyPDF2.PdfReader(uploaded_file)
        text = ""
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        
        if not text.strip():
            st.warning("⚠️ No text could be extracted from the PDF. The file might be image-based or corrupted.")
            return None
        
        return text.strip()
    except Exception as e:
        st.error(f"Error extracting text from PDF: {e}")
        return None

def get_gemini_response(prompt):
    """Get response from Gemini API with better error handling"""
    try:
        # Use gemini-1.5-flash as it's more reliable and faster
        model = genai.GenerativeModel("gemini-1.5-flash")
        
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                candidate_count=1,
                max_output_tokens=2048,
                temperature=0.7,
            )
        )
        
        if response.text:
            return response.text
        else:
            st.error("❌ Empty response from Gemini")
            return None
            
    except Exception as e:
        error_msg = str(e).lower()
        
        if "api_key" in error_msg or "authentication" in error_msg:
            st.error("❌ **Authentication Error**: Please check your Google AI API key")
        elif "quota" in error_msg or "rate" in error_msg:
            st.error("❌ **Quota Exceeded**: You've hit the API rate limit. Please try again later.")
        elif "model" in error_msg:
            st.error("❌ **Model Error**: The Gemini model is not available. Try again later.")
        else:
            st.error(f"❌ **Gemini API Error**: {e}")
        
        return None

def parse_json_response(response_text):
    """Try to parse JSON from response, with fallback"""
    try:
        # Clean the response text
        response_text = response_text.strip()
        
        # Try to find JSON in the response
        import re
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group()
            return json.loads(json_str)
        else:
            return None
    except Exception as e:
        st.sidebar.warning(f"JSON parsing failed: {e}")
        return None

# ====== STREAMLIT UI ======
st.title("🎯 Smart ATS Resume Analyzer with RAG")

# Show status
if GEMINI_AVAILABLE:
    st.success("🚀 **Status**: Ready to analyze resumes!")
else:
    st.warning("⚠️ **Status**: Please configure your Google AI API key to use the analyzer")

st.write("Upload your resume and paste the job description to get ATS optimization suggestions!")

# Create two columns for better layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📄 Job Description")
    jd = st.text_area("Paste the Job Description here:", height=200, 
                      placeholder="Paste the complete job description here...")

with col2:
    st.subheader("📎 Resume Upload")
    uploaded_file = st.file_uploader("Upload Resume (PDF only)", type="pdf")
    
    if uploaded_file:
        st.success(f"✅ File uploaded: {uploaded_file.name}")

# Analysis section
st.subheader("🔍 Analysis")

if st.button("🚀 Analyze Resume", type="primary", disabled=not GEMINI_AVAILABLE):
    if not GEMINI_AVAILABLE:
        st.error("❌ Please configure your Google AI API key first.")
    elif not uploaded_file:
        st.error("❌ Please upload a PDF resume.")
    elif not jd.strip():
        st.error("❌ Please paste the job description.")
    else:
        with st.spinner("Analyzing your resume..."):
            try:
                # Extract text from PDF
                resume_text = extract_text_from_pdf(uploaded_file)
                
                if not resume_text:
                    st.error("❌ Could not extract text from the PDF. Please try a different file.")
                    st.stop()
                
                # Show extracted text for debugging (optional)
                with st.expander("📖 Extracted Resume Text (Click to view)"):
                    st.text_area("Extracted text:", resume_text[:2000] + "..." if len(resume_text) > 2000 else resume_text, height=200)
                
                # Get additional context from RAG if available
                extra_context = ""
                if USE_RAG:
                    try:
                        extra_context = retrieve_context(jd, k=3)
                        if extra_context:
                            st.sidebar.info("✅ Retrieved relevant context from knowledge base")
                    except Exception as e:
                        st.sidebar.warning(f"⚠️ RAG context retrieval failed: {e}")
                
                # Prepare prompt for Gemini
                prompt = f"""You are an expert ATS (Applicant Tracking System) analyzer and career consultant.

{f"Additional ATS Optimization Tips:\n{extra_context}\n" if extra_context else ""}

Please analyze the following resume against the job description and provide detailed feedback.

**Job Description:**
{jd}

**Resume Content:**
{resume_text}

Please provide your analysis in the following JSON format:
{{
    "JD Match": "85%",
    "MissingKeywords": ["keyword1", "keyword2", "keyword3"],
    "Profile Summary": "Brief summary of the candidate's profile and fit for the role",
    "Strengths": ["strength1", "strength2", "strength3"],
    "Improvements": ["specific suggestion1", "specific suggestion2", "specific suggestion3"],
    "ATS Score": "78/100"
}}

Focus on:
1. Exact keyword matches between resume and job description
2. Skills alignment and gaps
3. Quantifiable achievements and metrics
4. ATS-friendly formatting suggestions
5. Specific, actionable improvements

Make sure to provide actionable and specific recommendations."""

                # Get response from Gemini
                response = get_gemini_response(prompt)
                
                if response:
                    st.subheader("📊 Analysis Results")
                    
                    # Try to parse as JSON first
                    parsed_response = parse_json_response(response)
                    
                    if parsed_response:
                        # Display structured results
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            jd_match = parsed_response.get("JD Match", "N/A")
                            st.metric("📈 JD Match", jd_match)
                            
                        with col2:
                            ats_score = parsed_response.get("ATS Score", "N/A")
                            st.metric("🎯 ATS Score", ats_score)
                            
                        with col3:
                            missing_count = len(parsed_response.get("MissingKeywords", []))
                            st.metric("❌ Missing Keywords", missing_count)
                        
                        st.subheader("📝 Profile Summary")
                        st.info(parsed_response.get("Profile Summary", "No summary available"))
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("💪 Strengths")
                            strengths = parsed_response.get("Strengths", [])
                            if strengths:
                                for strength in strengths:
                                    st.success(f"✅ {strength}")
                            else:
                                st.info("No specific strengths identified")
                        
                        with col2:
                            st.subheader("🔧 Improvements Needed")
                            improvements = parsed_response.get("Improvements", [])
                            if improvements:
                                for improvement in improvements:
                                    st.warning(f"🔸 {improvement}")
                            else:
                                st.success("No major improvements needed!")
                        
                        st.subheader("🔑 Missing Keywords")
                        missing_keywords = parsed_response.get("MissingKeywords", [])
                        if missing_keywords:
                            st.error("**Consider adding these keywords to your resume:**")
                            keyword_text = ", ".join(missing_keywords)
                            st.text_area("Keywords to add:", keyword_text, height=100)
                        else:
                            st.success("🎉 Great! No critical keywords are missing.")
                    
                    else:
                        # Fallback: display raw response
                        st.subheader("📄 Analysis Results")
                        st.write(response)
                        st.info("💡 The response couldn't be parsed as structured data, but here's the complete analysis.")
                
                else:
                    st.error("❌ Failed to get response from Gemini API. Please check your API key and try again.")
                
            except Exception as e:
                st.error(f"⚠️ An error occurred during analysis: {str(e)}")
                st.write("Please try again or check the debug info in the sidebar.")

# Add some helpful information
with st.expander("ℹ️ How to use this tool"):
    st.write("""
    1. **Set up API Key**: Get your Google AI API key from https://makersuite.google.com/app/apikey
    2. **Paste Job Description**: Copy the complete job posting into the text area
    3. **Upload Resume**: Select a PDF file of your resume (text-based, not scanned image)
    4. **Click Analyze**: Wait for the AI to process and provide feedback
    5. **Review Results**: Check match percentage, missing keywords, and suggestions
    6. **Update Resume**: Apply the recommendations and re-analyze for better scores
    """)

with st.expander("🔧 Troubleshooting"):
    st.write("""
    **Common Issues:**
    - **"Gemini not linked"**: Check your API key is correct and has proper permissions
    - **Authentication Error**: Verify your API key from https://makersuite.google.com/app/apikey
    - **Empty Response**: Try with shorter text or check your API quota
    - **PDF Reading Issues**: Ensure your PDF contains selectable text (not just images)
    - **Missing Libraries**: Run `pip install sentence-transformers faiss-cpu python-dotenv google-generativeai PyPDF2`
    
    **API Key Setup:**
    1. Go to https://makersuite.google.com/app/apikey
    2. Create a new API key
    3. Copy the key to your .env file as: `GOOGLE_API_KEY=your_key_here`
    """)

# Footer
st.markdown("---")
st.markdown("Made with ❤️ using Streamlit and Google Gemini AI | [Get API Key](https://makersuite.google.com/app/apikey)")