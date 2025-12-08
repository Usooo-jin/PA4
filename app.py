import streamlit as st
import pandas as pd
import google.generativeai as genai
from jisho_api.word import Word
import json
import concurrent.futures

# --- Page Configuration ---
st.set_page_config(
    page_title="Japanese Translator | Nihongo Study Guide",
    page_icon="🇯🇵",
    layout="wide"
)

# --- CSS Styling (Dark mode cards) ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 1rem;
    }
    .vocab-card {
        background-color: #262730; /* Dark Grey Background */
        color: #ffffff; /* White Text */
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 10px;
        border-left: 5px solid #FF4B4B;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.3);
    }
    .vocab-card h4 {
        color: #ffffff;
        margin-top: 0;
    }
    .vocab-card p {
        color: #e0e0e0; /* Slightly off-white for body text */
    }
    .japanese-text {
        font-family: "Noto Sans JP", sans-serif;
    }
</style>
""", unsafe_allow_html=True)

# --- Helper Functions ---

def init_gemini(api_key):
    try:
        genai.configure(api_key=api_key)
        return True
    except Exception as e:
        st.error(f"Error configuring API: {e}")
        return False

def get_gemini_response(prompt, api_key):
    try:
        model = genai.GenerativeModel("models/gemini-2.5-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        st.error(f"Gemini Error: {e}")
        return None

@st.cache_data(ttl=3600)
def fetch_single_word_metadata(word_entry):
    """
    Fetch ONLY metadata (JLPT/Meaning) from Jisho. 
    Example sentences now come from Gemini to save time.
    """
    word = word_entry['word']
    
    # Format Example: Combine Japanese and English if available
    ex_jp = word_entry.get('example', 'No example provided')
    ex_en = word_entry.get('example_en', '')
    
    if ex_en:
        formatted_example = f"{ex_jp}\n{ex_en}"
    else:
        formatted_example = ex_jp

    data = {
        "Japanese": word,
        "English": "N/A", # This is the flag we check later
        "JLPT": "Unclassified", 
        "Example": formatted_example 
    }
    
    try:
        r = Word.request(word)
        
        if r and r.data:
            first_result = r.data[0]
            
            # Extract EN Definitions
            if first_result.senses:
                senses = first_result.senses[0].english_definitions
                data["English"] = ", ".join(senses[:3])
            
            # Extract JLPT Level
            jlpt_tags = [tag for tag in first_result.jlpt if 'jlpt-n' in tag]
            if jlpt_tags:
                level = jlpt_tags[0].split('-')[1].upper()
                data["JLPT"] = level
            
        return data

    except Exception:
        # If Jisho fails, we return the data with "English": "N/A"
        return data

def fetch_jisho_data_parallel(vocab_list_from_gemini):
    """
    Fetch data with a strict timeout per word.
    """
    final_results = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    total_words = len(vocab_list_from_gemini)
    completed = 0
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        future_to_word = {
            executor.submit(fetch_single_word_metadata, item): item['word'] 
            for item in vocab_list_from_gemini
        }
        
        for future in concurrent.futures.as_completed(future_to_word):
            word = future_to_word[future]
            try:
                # TIMEOUT ENFORCED (5 seconds)
                data = future.result(timeout=5)
                final_results.append(data)
            except concurrent.futures.TimeoutError:
                print(f"Skipping {word}: Timeout")
            except Exception as e:
                print(f"Skipping {word}: Error {e}")
            
            completed += 1
            progress_bar.progress(completed / total_words)
            status_text.text(f"Analyzed {completed}/{total_words} words...")

    status_text.empty()
    progress_bar.empty()
    return final_results

# --- Main App Logic ---

def main():
    st.markdown('<h1 class="main-header"> Japanese Translator | Nihongo Study Guide </h1>', unsafe_allow_html=True)
    st.markdown("Translate Japanese text and automatically extract vocabulary by JLPT level.")

    with st.sidebar:
        st.header("⚙️ Settings")
        api_key = st.text_input("Gemini API Key", type="password", help="Get your key from Google AI Studio")
        
        # Debugging Button
        if api_key and st.button("Check API Connection"):
            try:
                genai.configure(api_key=api_key)
                models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
                st.success(f"Connected! Available models: {len(models)}")
            except Exception as e:
                st.error(f"Connection failed: {e}")

        st.divider()
        st.write("### JLPT Levels")
        st.write("**N1**: Advanced")
        st.write("**N2**: Pre-Advanced")
        st.write("**N3**: Intermediate")
        st.write("**N4**: Elementary")
        st.write("**N5**: Basic")

    input_text = st.text_area("Enter Japanese Text:", height=150, placeholder="Example: 昨日は雨でしたが、今日はいい天気です。")
    
    if st.button("Translate & Analyze", type="primary"):
        if not api_key:
            st.warning("Please enter your Gemini API Key in the sidebar.")
            return
        if not input_text:
            st.warning("Please enter some text to translate.")
            return

        init_gemini(api_key)
        
        with st.spinner("Translating and analyzing..."):
            prompt = f"""
            You are an expert Japanese translator. Perform two tasks:
            1. Translate the following Japanese text into natural, fluent English.
            2. Extract a list of the most interesting or difficult vocabulary words (Kanji or compounds).
               
            CRITICAL: For EACH vocabulary word, generate a short, simple example sentence in Japanese using that word AND provide its English translation.
            
            Return the output purely in this JSON format:
            {{
               "translation": "The English translation here",
               "vocab_list": [
                  {{"word": "単語", "example": "この単語の意味は何ですか？", "example_en": "What is the meaning of this word?"}}
               ]
            }}
            
            Do not include markdown formatting like ```json, just the raw JSON string.
            
            Text to process:
            {input_text}
            """
            
            response_text = get_gemini_response(prompt, api_key)
            
            if response_text:
                try:
                    cleaned_response = response_text.replace("```json", "").replace("```", "").strip()
                    data = json.loads(cleaned_response)
                    
                    translation = data.get("translation", "")
                    vocab_list_raw = data.get("vocab_list", [])
                    
                    st.subheader("📝 Translation")
                    st.success(translation)
                    
                    if vocab_list_raw:
                        st.subheader("📚 Vocabulary Analysis")
                        vocab_list_data = fetch_jisho_data_parallel(vocab_list_raw)
                        
                        vocab_list_data = [item for item in vocab_list_data if item['English'] != "N/A"]
                        
                        if vocab_list_data:
                            df = pd.DataFrame(vocab_list_data)

                            available_levels = sorted(df['JLPT'].unique())
                            
                            col1, col2 = st.columns([3, 1])
                            with col1:
                                selected_levels = st.multiselect(
                                    "Filter by JLPT Level:", 
                                    options=available_levels,
                                    default=available_levels
                                )
                            
                            if selected_levels:
                                filtered_df = df[df['JLPT'].isin(selected_levels)]
                            else:
                                filtered_df = df

                            if not filtered_df.empty:
                                st.data_editor(
                                    filtered_df,
                                    column_config={
                                        "Japanese": st.column_config.TextColumn("Word", width="small"),
                                        "English": st.column_config.TextColumn("Meaning", width="medium"),
                                        "JLPT": st.column_config.TextColumn("JLPT", width="small"),
                                        "Example": st.column_config.TextColumn("Example Usage", width="large"),
                                    },
                                    hide_index=True,
                                    use_container_width=True
                                )
                                
                                with st.expander("View as Cards"):
                                    for _, row in filtered_df.iterrows():
                                        example_html = row['Example'].replace('\n', '<br>')
                                        
                                        st.markdown(f"""
                                        <div class="vocab-card">
                                            <h4>{row['Japanese']} <span style="font-size:0.7em; background:#FF4B4B; padding:2px 6px; border-radius:4px;">{row['JLPT']}</span></h4>
                                            <p style="margin-bottom:5px;"><b>Meaning:</b> {row['English']}</p>
                                            <p><b>Example:</b><br>{example_html}</p>
                                        </div>
                                        """, unsafe_allow_html=True)
                            else:
                                st.info("No vocabulary matches the selected filters.")
                        else:
                            st.warning("No valid vocabulary definitions found (or Jisho is unreachable).")
                    else:
                        st.info("No interesting vocabulary found to analyze.")

                except json.JSONDecodeError:
                    st.error("Failed to parse Gemini response.")
                    st.text("Raw Output: " + response_text)

if __name__ == "__main__":
    main()
